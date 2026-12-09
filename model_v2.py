"""CIR V2: Geometry-Preserving Dual-Space Composed Image Retrieval on Frozen Vision Towers.

Modular architecture grounded in TIP26-COMBINER (SAA + UPC + L_klp), ConText-CIR (patch-level
cross-attention + symmetric gallery encoding + explicit reference hard negative), and our
empirical findings on frozen CLIP-ViT-H-14 + frozen DINOv3-ViT-L/16:

  1. SymVisualEncoder:   Extracts U=12 multi-grain prototypes from offline cached CLIP
                         `global` (1024) + `cpatch` (256x1024) + `cvalue` (256x1024), with
                         optional norm-bounded DINOv3 residual (`BoundedDinoAdapter`).
  2. TextPrototypeEncoder: Encodes captions with a fine-tuned CLIP text tower (including
                         `text_projection`) into U=12 aligned text prototypes.
  3. SymmetricComposer:  Composes query prototypes via token-level CrossAttention + ComposeSAA
                         + RemainGate, and symmetrically encodes gallery images via the same
                         ComposeSAA + RemainGate head (zero ViT backprop, millisecond retrieval).
  4. Dual-Space L_klp:   Distills target-target relational topology from multi-prototype CLIP
                         targets blended with frozen DINOv3 target affinity (zero eval cost).
  5. StaticHubScorer & L_phi: Adds exact O(K) static cross-covariance orthogonal complement
                         P_perp preservation scoring + displacement direction alignment.

Four clean ablation variants controlled by `--variant`:
  * v2_base       Frozen CLIP-H multi-grain symmetric prototypes + CLIP L_klp.
  * v2_dual_kl    + Dual-space (CLIP + DINOv3) soft relational teacher L_klp.
  * v2_dino_proto + Norm-bounded DINOv3 prototype residual adapter (alpha <= 0.15).
  * v2_ours       + Static Hub P_perp preservation scorer + displacement alignment L_phi.
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from spec import CLIP_DIM, LOCAL_MODES


VARIANT_CONFIG = {
    "v2_base": dict(dual_kl=False, dino_proto=False, hub_phi=False),
    "v2_dual_kl": dict(dual_kl=True, dino_proto=False, hub_phi=False),
    "v2_dino_proto": dict(dual_kl=True, dino_proto=True, hub_phi=False),
    "v2_ours": dict(dual_kl=True, dino_proto=True, hub_phi=True),
}


def orthogonal_complement_cosine(ref_hub, cand_hub, eps=1e-6):
    """Exact O(K) cosine in the (hard or continuous-spectrum HSA) orthogonal complement P_perp.

    Args:
      ref_hub:  dict with `white` [B, 1024], `z` [B, K], `norm_sq` [B], optional `weights` [K]
      cand_hub: dict with `white` [M, 1024], `z` [M, K], `norm_sq` [M], optional `weights` [K]
    Returns:
      Pairwise cosine matrix [B, M] in [-1, 1].
    """
    full_dot = ref_hub["white"].float() @ cand_hub["white"].float().t()
    weights = ref_hub.get("weights")
    if weights is None:
        weights = cand_hub.get("weights")
    if weights is not None:
        w = weights.to(device=full_dot.device, dtype=torch.float32).clamp(0.0, 1.0).unsqueeze(0)
        shared_dot = (ref_hub["z"].float() * w) @ cand_hub["z"].float().t()
        ref_perp_sq = (ref_hub["norm_sq"].float() - (ref_hub["z"].float().square() * w).sum(dim=-1)).clamp_min(eps)
        cand_perp_sq = (cand_hub["norm_sq"].float() - (cand_hub["z"].float().square() * w).sum(dim=-1)).clamp_min(eps)
    else:
        shared_dot = ref_hub["z"].float() @ cand_hub["z"].float().t()
        ref_perp_sq = (ref_hub["norm_sq"].float() - ref_hub["z"].float().square().sum(dim=-1)).clamp_min(eps)
        cand_perp_sq = (cand_hub["norm_sq"].float() - cand_hub["z"].float().square().sum(dim=-1)).clamp_min(eps)
    perp_dot = full_dot - shared_dot
    denom = ref_perp_sq.sqrt().unsqueeze(1) * cand_perp_sq.sqrt().unsqueeze(0)
    return (perp_dot / denom).clamp(-1.0, 1.0)


def orthogonal_complement_diag(ref_hub, cand_hub, eps=1e-6):
    """Exact O(K) elementwise P_perp cosine for aligned pairs [B] (e.g. ref vs ref)."""
    full_dot = (ref_hub["white"].float() * cand_hub["white"].float()).sum(dim=-1)
    shared_dot = (ref_hub["z"].float() * cand_hub["z"].float()).sum(dim=-1)
    perp_dot = full_dot - shared_dot

    ref_perp_sq = (ref_hub["norm_sq"].float() - ref_hub["z"].float().square().sum(dim=-1)).clamp_min(eps)
    cand_perp_sq = (cand_hub["norm_sq"].float() - cand_hub["z"].float().square().sum(dim=-1)).clamp_min(eps)
    return (perp_dot / (ref_perp_sq.sqrt() * cand_perp_sq.sqrt())).clamp(-1.0, 1.0)


class SAA(nn.Module):
    """Semantic Attribute Attention pooling adapted from TIP26-COMBINER with LN, dropout & mask."""

    def __init__(self, dim, num_tokens, dropout=0.3):
        super().__init__()
        hidden = dim // 2
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_tokens, bias=False)

    def forward(self, x, valid_mask=None):
        # x: [B, L, D]; valid_mask: optional bool [B, L] where True marks real tokens.
        h = self.drop(torch.tanh(self.fc1(self.norm(x))))
        logits = self.fc2(h).transpose(1, 2)  # [B, M, L]
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        weights = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        return torch.bmm(weights, x)


class BoundedDinoAdapter(nn.Module):
    """Geometry-preserving DINOv3 residual adapter strictly bounded by alpha_max * tanh(...).

    Zero-initialised output projection guarantees exact equivalence to CLIP-only at step 0, and
    the hard alpha_max bound prevents the catastrophic hypersphere drift seen in ShadowGate.
    """

    def __init__(self, dim, num_proto, dropout=0.3, alpha_max=0.15):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.dino_saa = SAA(dim, num_proto, dropout=dropout)
        self.norm_c = nn.LayerNorm(dim)
        self.norm_d = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.alpha_logit = nn.Parameter(torch.tensor(-1.0))

    @property
    def alpha(self):
        return self.alpha_max * torch.sigmoid(self.alpha_logit)

    def forward(self, clip_proto, dino_cls, dino_modes):
        # dino_cls: [B, D] (unit); dino_modes: [B, LOCAL_MODES, D] (unit-normalised for matched scale)
        modes_unit = F.normalize(dino_modes.float(), dim=-1).to(clip_proto.dtype)
        cls_unit = F.normalize(dino_cls.float(), dim=-1).to(clip_proto.dtype)
        dino_seq = torch.cat([cls_unit.unsqueeze(1), modes_unit], dim=1)
        dino_proto = self.dino_saa(dino_seq)
        joint = torch.cat([self.norm_c(clip_proto), self.norm_d(dino_proto)], dim=-1)
        delta = torch.tanh(self.mlp(joint))
        return clip_proto + self.alpha * delta


class SymVisualEncoder(nn.Module):
    """Shared visual prototype encoder consuming cached CLIP global + cpatch + cvalue (+ DINOv3)."""

    def __init__(self, dim=CLIP_DIM, p_glob=4, q_patch=4, q_val=4, dropout=0.5,
                 patch_drop=0.4, feat_noise=0.02, use_dino_proto=False, dino_alpha_max=0.15):
        super().__init__()
        self.dim = dim
        self.p_glob = p_glob
        self.q_patch = q_patch
        self.q_val = q_val
        self.num_proto = p_glob + q_patch + q_val
        self.patch_drop = float(patch_drop)
        self.feat_noise = float(feat_noise)

        # Distinct learned views of global CLS (avoids COMBINER's degenerate 1-token softmax copy).
        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, p_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        self.patch_norm = nn.LayerNorm(dim)
        self.patch_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.patch_proj[-1].weight)
        nn.init.zeros_(self.patch_proj[-1].bias)
        self.patch_saa = SAA(dim, q_patch, dropout=dropout)

        self.val_norm = nn.LayerNorm(dim)
        self.val_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.val_proj[-1].weight)
        nn.init.zeros_(self.val_proj[-1].bias)
        self.val_saa = SAA(dim, q_val, dropout=dropout)

        self.dino_adapter = (
            BoundedDinoAdapter(dim, self.num_proto, dropout=dropout, alpha_max=dino_alpha_max)
            if use_dino_proto else None
        )

    def _jitter(self, x):
        if self.training and self.feat_noise > 0.0:
            noise = torch.randn_like(x) * self.feat_noise
            return F.normalize((x.float() + noise.float()), dim=-1).to(x.dtype)
        return x

    def _patch_keep_mask(self, b, n_tok, device):
        if not self.training or self.patch_drop <= 0.0:
            return None
        keep = torch.rand(b, n_tok, device=device) >= self.patch_drop
        # Guarantee every image keeps at least one patch token.
        empty = ~keep.any(dim=-1)
        if empty.any():
            keep[empty, 0] = True
        return keep

    def forward(self, clip_global, clip_patch, clip_value, dino_cls=None, dino_modes=None):
        b, n_tok, _ = clip_patch.shape
        clip_global = self._jitter(clip_global)
        clip_patch = self._jitter(clip_patch)
        clip_value = self._jitter(clip_value)
        keep_mask = self._patch_keep_mask(b, n_tok, clip_patch.device)

        g_delta = self.glob_views(self.glob_norm(clip_global)).view(b, self.p_glob, self.dim)
        f_glob = F.normalize(clip_global.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        p_in = F.normalize(clip_patch + 0.25 * torch.tanh(self.patch_proj(self.patch_norm(clip_patch))), dim=-1)
        f_patch = F.normalize(self.patch_saa(p_in, valid_mask=keep_mask), dim=-1)

        v_in = F.normalize(clip_value + 0.25 * torch.tanh(self.val_proj(self.val_norm(clip_value))), dim=-1)
        f_val = F.normalize(self.val_saa(v_in, valid_mask=keep_mask), dim=-1)

        f_vis = torch.cat([f_glob, f_patch, f_val], dim=1)  # [B, U, D], all unit-scaled
        if self.dino_adapter is not None:
            if dino_cls is None or dino_modes is None:
                raise ValueError("dino_proto is enabled, so dino_cls and dino_modes must be provided.")
            f_vis = F.normalize(
                self.dino_adapter(f_vis, self._jitter(dino_cls), self._jitter(dino_modes)), dim=-1
            )
        return f_vis


class TextPrototypeEncoder(nn.Module):
    """Encodes fine-tuned CLIP text EOS + word tokens into U aligned text prototypes."""

    def __init__(self, dim=CLIP_DIM, p_glob=4, q_word=8, dropout=0.3):
        super().__init__()
        self.dim = dim
        self.p_glob = p_glob
        self.q_word = q_word
        self.num_proto = p_glob + q_word

        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, p_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        self.word_norm = nn.LayerNorm(dim)
        self.word_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.word_proj[-1].weight)
        nn.init.zeros_(self.word_proj[-1].bias)
        self.word_saa = SAA(dim, q_word, dropout=dropout)

    def forward(self, text_eos, text_words, text_mask):
        b = text_eos.shape[0]
        g_delta = self.glob_views(self.glob_norm(text_eos)).view(b, self.p_glob, self.dim)
        f_glob = F.normalize(text_eos.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        w_in = F.normalize(text_words + 0.25 * torch.tanh(self.word_proj(self.word_norm(text_words))), dim=-1)
        f_word = F.normalize(self.word_saa(w_in, valid_mask=text_mask), dim=-1)
        return torch.cat([f_glob, f_word], dim=1)  # [B, U, D], all unit-scaled


class SymmetricComposer(nn.Module):
    """Symmetric query/gallery prototype composer (COMBINER UPC + ConText-CIR cross-attention)."""

    def __init__(self, dim=CLIP_DIM, num_proto=12, num_heads=8, dropout=0.3):
        super().__init__()
        self.dim = dim
        self.num_proto = num_proto

        # Token-level cross-attention lets reference visual prototypes read every edit word.
        # Zero-init out_proj avoids LayerNorm's sqrt(D) scale shock at step 0.
        self.xattn_q_norm = nn.LayerNorm(dim)
        self.xattn_kv_norm = nn.LayerNorm(dim)
        self.xattn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.xattn.out_proj.weight)
        nn.init.zeros_(self.xattn.out_proj.bias)
        self.xattn_drop = nn.Dropout(dropout)

        # Shared two-layer prototype composition network (used by both query and gallery).
        self.compose_saa1 = SAA(dim, num_proto * 2, dropout=dropout)
        self.compose_drop = nn.Dropout(dropout)
        self.compose_saa2 = SAA(dim, num_proto, dropout=dropout)

        self.remain_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )

        # Learnable global residual anchor keeps gallery firmly anchored on CLIP hypersphere.
        self.skip_logit = nn.Parameter(torch.tensor(0.0))  # maps to 1.3 in [0.6, 2.0]

    @property
    def skip_weight(self):
        return 0.6 + 1.4 * torch.sigmoid(self.skip_logit)

    def _compose_saa(self, pair_tokens):
        h = torch.tanh(self.compose_saa1(pair_tokens))
        return self.compose_saa2(self.compose_drop(h))

    def compose_query(self, f_ref, ref_global, f_mod, text_words, text_mask):
        q_in = self.xattn_q_norm(f_ref)
        kv_in = self.xattn_kv_norm(text_words)
        ctx, _ = self.xattn(q_in, kv_in, kv_in, key_padding_mask=~text_mask, need_weights=False)
        f_ref_ctx = F.normalize(f_ref + self.xattn_drop(ctx), dim=-1)

        cup = self._compose_saa(torch.cat([f_ref_ctx, f_mod], dim=1))
        w_r = self.remain_gate(torch.cat([cup, f_ref_ctx], dim=-1))
        w_m = self.remain_gate(torch.cat([cup, f_mod], dim=-1))
        fused_proto = w_r * f_ref_ctx + w_m * f_mod
        vec = F.normalize(fused_proto.mean(dim=1) + self.skip_weight * ref_global, dim=-1)
        return vec, fused_proto

    def encode_gallery(self, f_tgt, tgt_global):
        cup = self._compose_saa(torch.cat([f_tgt, f_tgt], dim=1))
        w_t = self.remain_gate(torch.cat([cup, f_tgt], dim=-1))
        tgt_proto = w_t * f_tgt
        vec = F.normalize(tgt_proto.mean(dim=1) + self.skip_weight * tgt_global, dim=-1)
        return vec, tgt_proto


class StaticHubScorer(nn.Module):
    """Query-gated preservation bonus in the static CLIP<->DINOv3 orthogonal complement P_perp."""

    def __init__(self, dim=CLIP_DIM, gamma_max=0.15, dropout=0.2):
        super().__init__()
        self.gamma_max = float(gamma_max)
        self.gate = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.5)  # starts gently around 0.18 * gamma_max

    def gamma(self, text_eos):
        return self.gamma_max * torch.sigmoid(self.gate(text_eos))  # [B, 1]


class CIRModelV2(nn.Module):
    """Full CIR V2 model with clean per-variant module construction (DDP-safe)."""

    def __init__(self, clip_tower, variant="v2_base", dropout=0.5,
                 patch_drop=0.4, feat_noise=0.02, label_smoothing=0.05,
                 kl_temp=0.1, kl_weight=1.0, dino_kl_weight=0.35,
                 dino_alpha_max=0.15, hub_gamma_max=0.15, phi_weight=0.2, phi_temp=10.0):
        super().__init__()
        if variant not in VARIANT_CONFIG:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_CONFIG)}.")
        self.variant = variant
        self.flags = dict(VARIANT_CONFIG[variant])
        self.label_smoothing = float(label_smoothing)
        self.kl_temp = float(kl_temp)
        self.kl_weight = float(kl_weight)
        self.dino_kl_weight = float(dino_kl_weight) if self.flags["dual_kl"] else 0.0
        self.phi_weight = float(phi_weight) if self.flags["hub_phi"] else 0.0
        self.phi_temp = float(phi_temp)

        self.clip = clip_tower
        # Fine-tune full CLIP text tower (including text_projection); vision tower is never loaded.
        self.clip.set_text_trainable(True)

        self.visual = SymVisualEncoder(
            dim=CLIP_DIM, p_glob=4, q_patch=4, q_val=4, dropout=dropout,
            patch_drop=patch_drop, feat_noise=feat_noise,
            use_dino_proto=self.flags["dino_proto"], dino_alpha_max=dino_alpha_max,
        )
        self.text_enc = TextPrototypeEncoder(dim=CLIP_DIM, p_glob=4, q_word=8, dropout=dropout)
        self.composer = SymmetricComposer(dim=CLIP_DIM, num_proto=12, num_heads=8, dropout=dropout)

        # Learnable InfoNCE logit scale initialised to 10.0 (matches TIP26-COMBINER).
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        self.hub_scorer = (
            StaticHubScorer(dim=CLIP_DIM, gamma_max=hub_gamma_max, dropout=dropout)
            if self.flags["hub_phi"] else None
        )

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(1.0, 50.0)

    def parameter_groups(self, text_lr, head_lr, weight_decay):
        """Split CLIP text parameters (low LR) from composition head parameters (base LR)."""
        text_params = [p for p in self.clip.text_parameters if p.requires_grad]
        text_ids = {id(p) for p in text_params}
        head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in text_ids]
        return [
            {"params": text_params, "lr": text_lr, "weight_decay": weight_decay, "name": "clip_text"},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
        ]

    def encode_gallery_batch(self, clip_global, clip_patch, clip_value,
                             dino_cls=None, dino_modes=None):
        """Compute static gallery embeddings [B, D] and prototypes [B, U, D]."""
        f_vis = self.visual(clip_global, clip_patch, clip_value, dino_cls, dino_modes)
        return self.composer.encode_gallery(f_vis, clip_global)

    def encode_query_batch(self, captions, ref_global, ref_patch, ref_value,
                           ref_dino_cls=None, ref_dino_modes=None):
        """Compute composed query embeddings [B, D], plus optional P_perp gate gamma [B, 1]."""
        device = ref_global.device
        text_words, text_mask, text_eos = self.clip.encode_text(captions, device)
        f_ref = self.visual(ref_global, ref_patch, ref_value, ref_dino_cls, ref_dino_modes)
        f_mod = self.text_enc(text_eos, text_words, text_mask)
        q_vec, _ = self.composer.compose_query(f_ref, ref_global, f_mod, text_words, text_mask)
        gamma = self.hub_scorer.gamma(text_eos) if self.hub_scorer is not None else None
        return q_vec, gamma

    def score_queries(self, q_vec, gal_vec, gamma=None, ref_hub=None, gal_hub=None):
        """Compute [B, M] retrieval scores combining composed cosine and optional P_perp term."""
        sim = q_vec.float() @ gal_vec.float().t()
        if self.hub_scorer is not None:
            if gamma is None or ref_hub is None or gal_hub is None:
                raise ValueError("v2_ours requires gamma, ref_hub, and gal_hub for scoring.")
            sim = sim + gamma.float() * orthogonal_complement_cosine(ref_hub, gal_hub)
        return sim

    def _soft_kl_loss(self, q_vec, v_tgt, tgt_proto, tgt_dino_cls):
        """Target-to-query soft relational KL distillation (CLIP or Dual-Space CLIP+DINOv3)."""
        proto_flat = F.normalize(F.normalize(tgt_proto.float(), dim=-1).flatten(1), dim=-1)
        sim_clip_tt = proto_flat @ proto_flat.t()
        if self.flags["dual_kl"]:
            if tgt_dino_cls is None:
                raise ValueError("dual_kl requires tgt_dino_cls.")
            d_unit = F.normalize(tgt_dino_cls.float(), dim=-1)
            sim_dino_tt = d_unit @ d_unit.t()
            sim_teacher = (1.0 - self.dino_kl_weight) * sim_clip_tt + self.dino_kl_weight * sim_dino_tt
        else:
            sim_teacher = sim_clip_tt

        sim_qt = q_vec.float() @ v_tgt.float().t()
        log_p_qt = F.log_softmax(sim_qt / self.kl_temp, dim=-1)
        p_tt = F.softmax(sim_teacher.detach() / self.kl_temp, dim=-1)
        return F.kl_div(log_p_qt, p_tt, reduction="batchmean")

    def forward(self, batch):
        """Training forward pass returning total loss and scalar diagnostic metrics."""
        device = batch["ref_global"].device
        b = batch["ref_global"].shape[0]
        text_words, text_mask, text_eos = self.clip.encode_text(batch["captions"], device)

        f_ref = self.visual(
            batch["ref_global"], batch["ref_patch"], batch["ref_value"],
            batch.get("ref_dino_cls"), batch.get("ref_dino_modes"),
        )
        f_tgt = self.visual(
            batch["tgt_global"], batch["tgt_patch"], batch["tgt_value"],
            batch.get("tgt_dino_cls"), batch.get("tgt_dino_modes"),
        )
        f_mod = self.text_enc(text_eos, text_words, text_mask)

        q_vec, _ = self.composer.compose_query(f_ref, batch["ref_global"], f_mod, text_words, text_mask)
        v_tgt, tgt_proto = self.composer.encode_gallery(f_tgt, batch["tgt_global"])
        # Symmetric reference encoding acts as explicit hard negative (ConText-CIR) & phi anchor.
        v_ref, _ = self.composer.encode_gallery(f_ref, batch["ref_global"])

        sim_qt = q_vec.float() @ v_tgt.float().t()                  # [B, B]
        sim_qr = (q_vec.float() * v_ref.float()).sum(dim=-1, keepdim=True)  # [B, 1]

        gamma_mean = 0.0
        if self.hub_scorer is not None:
            gamma = self.hub_scorer.gamma(text_eos).float()         # [B, 1]
            gamma_mean = float(gamma.detach().mean().item())
            s_perp_qt = orthogonal_complement_cosine(batch["ref_hub"], batch["tgt_hub"])
            s_perp_qr = orthogonal_complement_diag(batch["ref_hub"], batch["ref_hub"]).unsqueeze(1)
            sim_qt = sim_qt + gamma * s_perp_qt
            sim_qr = sim_qr + gamma * s_perp_qr

        logits = torch.cat([sim_qt, sim_qr], dim=1) * self.scale.float()
        labels = torch.arange(b, device=device)
        loss_nce = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)

        loss_kl = self._soft_kl_loss(q_vec, v_tgt, tgt_proto, batch.get("tgt_dino_cls"))
        total = loss_nce + self.kl_weight * loss_kl

        loss_phi_val = 0.0
        if self.flags["hub_phi"] and self.phi_weight > 0.0:
            dq = F.normalize(q_vec.float() - v_ref.float(), dim=-1)             # [B, D]
            dv = F.normalize(v_tgt.float().unsqueeze(0) - v_ref.float().unsqueeze(1), dim=-1)  # [B, B, D]
            phi_logits = torch.einsum("bd,bjd->bj", dq, dv) * self.phi_temp
            loss_phi = F.cross_entropy(phi_logits, labels)
            total = total + self.phi_weight * loss_phi
            loss_phi_val = float(loss_phi.detach().item())

        with torch.no_grad():
            gal_clip_cos = float((v_tgt.float() * batch["tgt_global"].float()).sum(dim=-1).mean().item())
            alpha_val = float(self.visual.dino_adapter.alpha.item()) if self.visual.dino_adapter else 0.0

        metrics = {
            "total": float(total.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "kl": float(loss_kl.detach().item()),
            "phi": loss_phi_val,
            "scale": float(self.scale.detach().item()),
            "gal_cos": gal_clip_cos,
            "dino_alpha": alpha_val,
            "hub_gamma": gamma_mean,
        }
        return total, metrics

    def export_state(self):
        """Return trainable weights as CPU tensors for compact checkpoints."""
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        return OrderedDict(
            (name, tensor.detach().cpu())
            for name, tensor in self.state_dict().items()
            if name in trainable
        )

    def load_exported_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys in V2 checkpoint: {unexpected[:5]}")
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(f"Missing trainable keys in V2 checkpoint: {missing_trainable[:5]}")
