"""Pre-Collapse Factorized Transport & Bidirectional Gibbs CIR (Pure Two-Module Single-Backbone).

Unifies Composed Image Retrieval on a single CLIP-ViT-H/14 hypersphere (ZERO DINOv3, ZERO Pillar 2,
ZERO COMBINER SAA/UPC, ZERO Add-and-Erase) into two tightly coupled geometric modules:

  1. Pre-Collapse Multi-Carrier Factorized Transport (IncoherentVisualFrame + IncoherentTextFrame
     + FactorizedFrameComposer):
     * Visual U-Frame F_V in S^{(d-1) x U}: partitioned multi-carrier readout over pre-collapse
       [CLS; cpatch; cvalue] via geometry-preserving multi-head carrier routing (values stay
       strictly unscrambled CLIP carriers at step 0), constrained by Welch-margin incoherence
       potential L_frame(F).
     * Text U-Frame E_T in S^{(d-1) x U}: matched multi-carrier readout over [EOS; word tokens].
     * Query composition: word-level cross-attention -> edit-conditioned 256-patch spatial
       re-grounding -> full-rank slotwise transport gate + query-adaptive reference anchor ->
       single query vector q in S^{d-1}.
     * Gallery indexing: lightweight slot reliability gate + global residual anchor -> single
       offline gallery vector v_j in S^{d-1}.

  2. Local-Manifold Symmetric Bidirectional Gibbs Energy & Exact Dual-Partition Scoring:
     * Training: on spherical Voronoi visual-neighborhood batches (hc=8), jointly minimizes
       symmetric bidirectional [targets | refs] Gibbs contrastive energy L_Bi-Gibbs and target-frame
       Frobenius local metric isometry KL L_iso.
     * Inference: evaluates the exact zero-free-parameter MAP log-posterior of the same symmetric
       Gibbs distribution at tau = tau_train, beta = 0.50:
           s*(q, v_j) = q^T v_j - (1 / (2 * tau_train)) * log E_{q'}[exp(tau_train * q'^T v_j)].

Also exposes `--variant opfc_plain` (global [CLS]+[EOS] gated residual MLP) inside the exact same
codebase for 100%-parity 2x2 factorial ablations.
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v21 import PlainGlobalComposer, masked_smooth_ce, slot_decorrelation_loss
from spec import CLIP_DIM, CLIP_TOKENS


VARIANT_CONFIG_OPFC = {
    "opfc": dict(
        dino_comp=False,
        dual_kl=False,
        pperp=False,
        zca_ssl=False,
        add_erase=False,
        twin_anneal=False,
        edit_subspace=False,
        plain_composer=False,
        opfc=True,
    ),
    "opfc_plain": dict(
        dino_comp=False,
        dual_kl=False,
        pperp=False,
        zca_ssl=False,
        add_erase=False,
        twin_anneal=False,
        edit_subspace=False,
        plain_composer=True,
        opfc=True,
    ),
}


class MultiHeadCarrierRouting(nn.Module):
    """Geometry-preserving multi-head attention readout over unscrambled CLIP token carriers.

    Orthonormal frame queries attend to token keys (optionally enhanced with spatial positions)
    and aggregate raw CLIP carrier values without value projection scrambling or post-softmax
    weight destruction, guaranteeing step-0 convex-combination geometry on S^{d-1}.
    """

    def __init__(self, dim=CLIP_DIM, num_slots=4, num_heads=8, max_pos=0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = int(dim)
        self.num_slots = int(num_slots)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        q_init = torch.empty(self.num_slots, self.dim)
        nn.init.orthogonal_(q_init)
        self.frame_queries = nn.Parameter(q_init.unsqueeze(0))  # [1, M, D]
        self.pos_emb = (
            nn.Parameter(torch.zeros(1, int(max_pos), self.dim))
            if int(max_pos) > 0 else None
        )
        self.q_norm = nn.LayerNorm(self.dim)
        self.k_norm = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, x, valid_mask=None):
        b, n_tok, _ = x.shape
        x_key = x if self.pos_emb is None else (x + self.pos_emb[:, :n_tok, :].to(x.dtype))
        q = self.q_proj(self.q_norm(self.frame_queries.to(x.dtype))).expand(b, -1, -1)
        k = self.k_proj(self.k_norm(x_key))

        qh = q.view(b, self.num_slots, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, dh]
        kh = k.view(b, n_tok, self.num_heads, self.head_dim).transpose(1, 2)           # [B, H, L, dh]
        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask[:, None, None, :], -1e4)
        attn = torch.softmax(logits, dim=-1).mean(dim=1).to(x.dtype)  # [B, M, L]
        return F.normalize(torch.bmm(attn, x), dim=-1)


class IncoherentVisualFrame(nn.Module):
    """Partitioned multi-carrier visual U-frame over pre-collapse [CLS; cpatch; cvalue]."""

    def __init__(self, dim=CLIP_DIM, num_frames=12, num_heads=8, dropout=0.45,
                 patch_drop=0.20, feat_noise=0.0):
        super().__init__()
        if num_frames < 3:
            raise ValueError(f"num_frames must be >= 3, got {num_frames}.")
        self.dim = int(dim)
        self.num_frames = int(num_frames)
        self.p_glob = self.num_frames // 3
        self.q_patch = self.num_frames // 3
        self.q_val = self.num_frames - self.p_glob - self.q_patch
        self.patch_drop = float(patch_drop)
        self.feat_noise = float(feat_noise)

        # Global carrier views (zero-init residual preserves step-0 CLIP hypersphere).
        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, self.p_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        # Post-FFN patch carrier adapter + geometry-preserving multi-head router.
        self.patch_norm = nn.LayerNorm(dim)
        self.patch_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.patch_proj[-1].weight)
        nn.init.zeros_(self.patch_proj[-1].bias)
        self.patch_router = MultiHeadCarrierRouting(
            dim=dim, num_slots=self.q_patch, num_heads=num_heads, max_pos=CLIP_TOKENS,
        )

        # Pre-FFN attention-value carrier adapter + geometry-preserving multi-head router.
        self.val_norm = nn.LayerNorm(dim)
        self.val_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.val_proj[-1].weight)
        nn.init.zeros_(self.val_proj[-1].bias)
        self.val_router = MultiHeadCarrierRouting(
            dim=dim, num_slots=self.q_val, num_heads=num_heads, max_pos=CLIP_TOKENS,
        )

        # Learnable carrier blend for query-side 256-token spatial re-grounding.
        self.val_mix_logit = nn.Parameter(torch.tensor(0.0))

    def _jitter(self, x):
        if self.training and self.feat_noise > 0.0:
            scale = self.feat_noise / math.sqrt(x.shape[-1])
            return F.normalize(x.float() + torch.randn_like(x).float() * scale, dim=-1).to(x.dtype)
        return x

    def _patch_keep_mask(self, b, n_tok, device):
        if not self.training or self.patch_drop <= 0.0:
            return torch.ones(b, n_tok, dtype=torch.bool, device=device)
        keep = torch.rand(b, n_tok, device=device) >= self.patch_drop
        empty = ~keep.any(dim=-1)
        if empty.any():
            keep[empty, 0] = True
        return keep

    def forward(self, clip_global, clip_patch, clip_value, return_spatial=False):
        b, n_tok, _ = clip_patch.shape
        g = self._jitter(clip_global)
        p = self._jitter(clip_patch)
        v = self._jitter(clip_value)
        keep_mask = self._patch_keep_mask(b, n_tok, p.device)
        route_mask = keep_mask if (self.training and self.patch_drop > 0.0) else None

        g_delta = self.glob_views(self.glob_norm(g)).view(b, self.p_glob, self.dim)
        f_glob = F.normalize(g.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        p_in = F.normalize(p + 0.25 * torch.tanh(self.patch_proj(self.patch_norm(p))), dim=-1)
        f_patch = self.patch_router(p_in, valid_mask=route_mask)

        v_in = F.normalize(v + 0.25 * torch.tanh(self.val_proj(self.val_norm(v))), dim=-1)
        f_val = self.val_router(v_in, valid_mask=route_mask)

        f_vis = torch.cat([f_glob, f_patch, f_val], dim=1)  # [B, U, D]
        if not return_spatial:
            return f_vis, g

        mix = torch.sigmoid(self.val_mix_logit).to(p.dtype)
        spatial_256 = F.normalize((1.0 - mix) * p_in + mix * v_in, dim=-1)
        return f_vis, g, spatial_256, keep_mask


class IncoherentTextFrame(nn.Module):
    """Matched multi-carrier text U-frame over [EOS; word tokens]."""

    def __init__(self, dim=CLIP_DIM, num_frames=12, num_heads=8, dropout=0.45):
        super().__init__()
        if num_frames < 3:
            raise ValueError(f"num_frames must be >= 3, got {num_frames}.")
        self.dim = int(dim)
        self.num_frames = int(num_frames)
        self.p_glob = self.num_frames // 3
        self.q_word = self.num_frames - self.p_glob

        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, self.p_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        self.word_norm = nn.LayerNorm(dim)
        self.word_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.word_proj[-1].weight)
        nn.init.zeros_(self.word_proj[-1].bias)
        self.word_router = MultiHeadCarrierRouting(
            dim=dim, num_slots=self.q_word, num_heads=num_heads, max_pos=0,
        )

    def forward(self, text_eos, text_words, text_mask):
        b = text_eos.shape[0]
        t_delta = self.glob_views(self.glob_norm(text_eos)).view(b, self.p_glob, self.dim)
        e_glob = F.normalize(text_eos.unsqueeze(1) + 0.25 * torch.tanh(t_delta), dim=-1)

        w_in = F.normalize(text_words + 0.25 * torch.tanh(self.word_proj(self.word_norm(text_words))), dim=-1)
        e_word = self.word_router(w_in, valid_mask=text_mask)
        return torch.cat([e_glob, e_word], dim=1)  # [B, U, D]


class FactorizedFrameComposer(nn.Module):
    """Word-level edit -> 256-patch spatial re-grounding -> full-rank slotwise transport.

    Eliminates COMBINER's SAA/UPC, RemainGate, and Add-and-Erase stack while maintaining
    full O(1) carrier gradient flow on both gallery and query from step 0.
    """

    def __init__(self, dim=CLIP_DIM, num_heads=8, dropout=0.45):
        super().__init__()
        self.dim = int(dim)

        # Gallery side: per-slot reliability gate + safe global residual anchor (init 1.20).
        self.gal_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),
        )
        self.skip_gal_logit = nn.Parameter(torch.tensor(math.log(2.5)))  # maps to 1.20 in [0.2, 1.6]

        # Query Step 1: Visual U-frame cross-attends to modification text word tokens.
        self.txt_q_norm = nn.LayerNorm(dim)
        self.txt_kv_norm = nn.LayerNorm(dim)
        self.txt_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.txt_attn.out_proj.weight)
        nn.init.zeros_(self.txt_attn.out_proj.bias)
        self.txt_drop = nn.Dropout(dropout)

        # Query Step 2: Edit-conditioned U-frame re-grounds over all 256 fused spatial tokens.
        self.sp_q_norm = nn.LayerNorm(dim)
        self.sp_kv_norm = nn.LayerNorm(dim)
        self.sp_pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))
        self.sp_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.sp_attn.out_proj.weight)
        nn.init.zeros_(self.sp_attn.out_proj.bias)
        self.sp_drop = nn.Dropout(dropout)

        # Query Step 3: Direct slotwise visual-text transport gate (full O(1) flow from step 0).
        self.transport_gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 2),
            nn.Sigmoid(),
        )

        # Query Step 4: Query-adaptive reference global anchor skip in [0.0, 0.80] (init 0.40).
        self.q_skip_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.q_skip_gate[-1].weight)
        nn.init.zeros_(self.q_skip_gate[-1].bias)

    @property
    def skip_gal(self):
        return 0.2 + 1.4 * torch.sigmoid(self.skip_gal_logit)

    def encode_gallery(self, f_tgt, tgt_global):
        g_exp = tgt_global.unsqueeze(1).expand_as(f_tgt)
        w_t = self.gal_gate(torch.cat([f_tgt, g_exp], dim=-1))  # [B, U, 1] in (0, 1)
        tgt_slots = w_t * f_tgt
        pooled = F.normalize(tgt_slots.mean(dim=1).float(), dim=-1, eps=1e-6).to(tgt_global.dtype)
        v_gal = F.normalize(pooled + self.skip_gal.to(tgt_global.dtype) * tgt_global, dim=-1)
        return v_gal, tgt_slots

    def compose_query(self, f_ref, ref_global, spatial_256, patch_mask,
                      f_mod, text_words, text_mask, text_eos):
        # 1. Word-level cross-attention updates reference U-frame with edit semantics.
        ctx_t, _ = self.txt_attn(
            self.txt_q_norm(f_ref),
            self.txt_kv_norm(text_words),
            self.txt_kv_norm(text_words),
            key_padding_mask=~text_mask,
            need_weights=False,
        )
        f_edit = F.normalize(f_ref + self.txt_drop(ctx_t), dim=-1)

        # 2. Edit-conditioned 256-patch spatial re-grounding anchors unedited visual regions.
        q_sp = self.sp_q_norm(f_edit + f_mod)
        kv_sp = self.sp_kv_norm(
            spatial_256 + self.sp_pos_emb[:, :spatial_256.shape[1], :].to(spatial_256.dtype)
        )
        ctx_s, _ = self.sp_attn(q_sp, kv_sp, kv_sp, key_padding_mask=~patch_mask, need_weights=False)
        f_hat = F.normalize(f_edit + self.sp_drop(ctx_s), dim=-1)

        # 3. Direct slotwise frame transport + query-adaptive reference global anchor.
        t_in = torch.cat([f_hat, f_mod, f_hat * f_mod], dim=-1)
        w_rm = self.transport_gate(t_in)  # [B, U, 2]
        h_slots = w_rm[..., 0:1] * f_hat + w_rm[..., 1:2] * f_mod  # [B, U, D]
        h_bar = F.normalize(h_slots.mean(dim=1).float(), dim=-1, eps=1e-6)

        q_skip = 0.80 * torch.sigmoid(
            self.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)).float()
        )
        q_vec = F.normalize(h_bar + q_skip * ref_global.float(), dim=-1, eps=1e-6).to(ref_global.dtype)
        return q_vec, h_slots, q_skip


class OPFCModel(nn.Module):
    """Pure two-module single-backbone CIR model (DDP-safe, zero unused parameters)."""

    def __init__(self, clip_tower, variant="opfc", dropout=0.45, patch_drop=0.20,
                 feat_noise=0.0, label_smoothing=0.05, kl_temp=0.1, kl_weight=1.0,
                 online_vision=False, unfreeze_vision_layers=16, unfreeze_text_layers=0,
                 grad_checkpoint=False, clip_dropout=0.0, slot_ortho_weight=0.05,
                 slot_ortho_margin=0.30, one_way_nce=False, num_frames=12):
        super().__init__()
        if variant not in VARIANT_CONFIG_OPFC:
            raise ValueError(f"Unknown OPFC variant {variant!r}; choose from {sorted(VARIANT_CONFIG_OPFC)}.")
        cfg = VARIANT_CONFIG_OPFC[variant]
        self.variant = variant
        self.plain_composer = bool(cfg["plain_composer"])
        self.online_vision = bool(online_vision)
        self.unfreeze_vision_layers = int(unfreeze_vision_layers) if self.online_vision else 0
        self.unfreeze_text_layers = int(unfreeze_text_layers)
        self.clip_dropout = float(clip_dropout)
        self.label_smoothing = float(label_smoothing)
        self.kl_temp = float(kl_temp)
        self.kl_weight = float(kl_weight)
        self.slot_ortho_weight = 0.0 if self.plain_composer else float(slot_ortho_weight)
        self.slot_ortho_margin = float(slot_ortho_margin)
        self.one_way_nce = bool(one_way_nce)
        self.num_frames = int(num_frames)
        self.edit_alpha = 0.0
        self.twin_anneal_k = 0.0
        self.edit_rank = 0

        self.flags = {
            "dual_kl": False,
            "dino_proto": False,
            "dino_comp": False,
            "dino_space": False,
            "hub_phi": False,
            "pperp": False,
            "zca_ssl": False,
            "edit_subspace": False,
            "add_erase": False,
            "twin_anneal": False,
            "plain_composer": self.plain_composer,
            "one_way_nce": self.one_way_nce,
            "opfc": True,
        }

        self.clip = clip_tower
        if hasattr(self.clip, "set_text_top_k_trainable"):
            self.clip.set_text_top_k_trainable(
                self.unfreeze_text_layers, attn_dropout=self.clip_dropout,
            )
        else:
            self.clip.set_text_trainable(True)
        if self.online_vision:
            self.clip.set_vision_top_k_trainable(
                self.unfreeze_vision_layers,
                grad_checkpoint=bool(grad_checkpoint),
                attn_dropout=self.clip_dropout,
            )

        if self.plain_composer:
            self.composer = PlainGlobalComposer(dim=CLIP_DIM, dropout=dropout, feat_noise=feat_noise)
        else:
            self.visual = IncoherentVisualFrame(
                dim=CLIP_DIM, num_frames=self.num_frames, num_heads=8,
                dropout=dropout, patch_drop=patch_drop, feat_noise=feat_noise,
            )
            self.text_enc = IncoherentTextFrame(
                dim=CLIP_DIM, num_frames=self.num_frames, num_heads=8, dropout=dropout,
            )
            self.composer = FactorizedFrameComposer(dim=CLIP_DIM, num_heads=8, dropout=dropout)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(8.0, 18.0)

    def parameter_groups(self, text_lr, head_lr, weight_decay, vision_lr=1e-5, llrd=1.0):
        """Uniform text LR + vision top-to-bottom LLRD + head + zero-wd temperature."""
        text_named = (
            self.clip.text_trainable_named_parameters()
            if hasattr(self.clip, "text_trainable_named_parameters")
            else [(f"txt_{i}", p) for i, p in enumerate(self.clip.text_parameters) if p.requires_grad]
        )
        vision_named = (
            self.clip.vision_trainable_named_parameters()
            if (self.online_vision and hasattr(self.clip, "vision_trainable_named_parameters"))
            else [(f"vis_{i}", p) for i, p in enumerate(self.clip.vision_trainable_parameters) if p.requires_grad]
            if self.online_vision else []
        )
        backbone_ids = {id(p) for _, p in text_named} | {id(p) for _, p in vision_named}
        scale_ids = {id(self.logit_scale)}
        head_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in backbone_ids and id(p) not in scale_ids
        ]

        def _append_tower_groups(groups, named_params, base_lr, total_layers, prefix):
            if not named_params:
                return
            decay = float(llrd)
            if decay >= 0.9999 or total_layers <= 0:
                groups.append({
                    "params": [p for _, p in named_params],
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                    "name": prefix,
                })
                return
            buckets = OrderedDict()
            for name, param in named_params:
                depth = 0
                marker = "encoder.layers."
                if marker in name:
                    idx_str = name.split(marker, 1)[1].split(".", 1)[0]
                    if idx_str.isdigit():
                        depth = max(0, total_layers - 1 - int(idx_str))
                elif "embeddings" in name or "pre_layrnorm" in name:
                    depth = total_layers
                buckets.setdefault(depth, []).append(param)
            for depth, params in sorted(buckets.items()):
                grp_name = prefix if depth == 0 else f"{prefix}_d{depth}"
                groups.append({
                    "params": params,
                    "lr": base_lr * (decay ** depth),
                    "weight_decay": weight_decay,
                    "name": grp_name,
                })

        groups = []
        _append_tower_groups(groups, text_named, text_lr, 0, "clip_text")
        _append_tower_groups(
            groups, vision_named, vision_lr, int(getattr(self.clip, "vision_num_layers", 0)), "clip_vision",
        )
        groups.extend([
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
            {"params": [self.logit_scale], "lr": head_lr, "weight_decay": 0.0, "name": "logit_scale"},
        ])
        return groups

    def encode_gallery_batch(self, clip_global=None, clip_patch=None, clip_value=None,
                             dino_cls=None, dino_modes=None, pixel_values=None):
        if pixel_values is not None:
            clip_global, clip_patch, clip_value = self.clip.encode_images_online(pixel_values)
        if self.plain_composer:
            return self.composer.encode_gallery(clip_global)
        f_vis, g = self.visual(clip_global, clip_patch, clip_value, return_spatial=False)
        return self.composer.encode_gallery(f_vis, g)

    def encode_query_batch(self, captions, ref_global=None, ref_patch=None, ref_value=None,
                           ref_dino_cls=None, ref_dino_modes=None, ref_clip_modes=None,
                           ref_pixel=None, return_edit_dir=None, edit_rank=None):
        if ref_pixel is not None:
            device = ref_pixel.device
            ref_global, ref_patch, ref_value = self.clip.encode_images_online(ref_pixel)
        else:
            device = ref_global.device
        text_words, text_mask, text_eos = self.clip.encode_text(captions, device)
        if self.plain_composer:
            q_c, _, _ = self.composer.compose_query(ref_global, text_eos)
            return q_c, None
        f_ref, g, spatial_256, patch_mask = self.visual(
            ref_global, ref_patch, ref_value, return_spatial=True,
        )
        f_mod = self.text_enc(text_eos, text_words, text_mask)
        q_c, _, _ = self.composer.compose_query(
            f_ref, g, spatial_256, patch_mask, f_mod, text_words, text_mask, text_eos,
        )
        return q_c, None

    def score_queries(self, q_vec, gal_vec, aux=None, ref_hub=None, gal_hub=None,
                      ref_rows=None, gal_rows=None, gal_dino=None,
                      twin_anneal_k=None, qb_bias=None, qb_beta=0.0,
                      ref_zca=None, gal_zca=None, edit_alpha=None, disable_ssl_score=False):
        """Pure single-vector retrieval with exact bidirectional Gibbs dual-partition potential."""
        sim = q_vec.float() @ gal_vec.float().t()
        if qb_bias is not None and float(qb_beta) > 0.0:
            sim = sim - float(qb_beta) * qb_bias.float().to(sim.device).unsqueeze(0)
        return sim

    def _bi_gibbs_nce(self, q_vec, v_tgt, v_ref, labels, dup_t, valid_q2t, valid_t2q, scale):
        sim_qt = q_vec.float() @ v_tgt.float().t()
        if self.one_way_nce:
            return masked_smooth_ce(sim_qt * scale, labels, ~dup_t, self.label_smoothing), sim_qt
        sim_qr = q_vec.float() @ v_ref.float().t()
        loss_q2t = masked_smooth_ce(
            torch.cat([sim_qt, sim_qr], dim=1) * scale, labels, valid_q2t, self.label_smoothing,
        )
        loss_t2q = masked_smooth_ce(
            sim_qt.t() * scale, labels, valid_t2q, self.label_smoothing,
        )
        return 0.5 * (loss_q2t + loss_t2q), sim_qt

    def _frame_isometry_loss(self, q_vec, v_tgt, tgt_frame):
        """Local target-frame Frobenius isometry KL: preserves fine-grained neighborhood topology."""
        proto_flat = F.normalize(F.normalize(tgt_frame.float(), dim=-1).flatten(1), dim=-1)
        sim_tt = proto_flat @ proto_flat.t()
        sim_qt = q_vec.float() @ v_tgt.float().t()
        log_p_qt = F.log_softmax(sim_qt / self.kl_temp, dim=-1)
        p_tt = F.softmax(sim_tt.detach() / self.kl_temp, dim=-1)
        return F.kl_div(log_p_qt, p_tt, reduction="batchmean")

    def forward(self, batch):
        if "ref_pixel" in batch:
            device = batch["ref_pixel"].device
            b = batch["ref_pixel"].shape[0]
            all_g, all_p, all_v = self.clip.encode_images_online(
                torch.cat([batch["ref_pixel"], batch["tgt_pixel"]], dim=0)
            )
            ref_global, tgt_global = all_g.chunk(2, dim=0)
            ref_patch, tgt_patch = all_p.chunk(2, dim=0)
            ref_value, tgt_value = all_v.chunk(2, dim=0)
        else:
            device = batch["ref_global"].device
            b = batch["ref_global"].shape[0]
            ref_global, ref_patch, ref_value = batch["ref_global"], batch["ref_patch"], batch["ref_value"]
            tgt_global, tgt_patch, tgt_value = batch["tgt_global"], batch["tgt_patch"], batch["tgt_value"]

        labels = torch.arange(b, device=device)
        eye = torch.eye(b, dtype=torch.bool, device=device)
        tgt_rows = batch["tgt_row"]
        ref_rows = batch["ref_row"]
        dup_t = (tgt_rows.unsqueeze(1) == tgt_rows.unsqueeze(0)) & (~eye)
        dup_r = (tgt_rows.unsqueeze(1) == ref_rows.unsqueeze(0))
        valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
        valid_t2q = ~dup_t.t()

        text_words, text_mask, text_eos = self.clip.encode_text(batch["captions"], device)

        if self.plain_composer:
            v_ref, _ = self.composer.encode_gallery(ref_global)
            v_tgt, tgt_frame = self.composer.encode_gallery(tgt_global)
            q_c, q_frame, q_skip = self.composer.compose_query(ref_global, text_eos)
        else:
            f_ref, r_g, r_sp256, r_pmask = self.visual(
                ref_global, ref_patch, ref_value, return_spatial=True,
            )
            f_tgt, t_g = self.visual(
                tgt_global, tgt_patch, tgt_value, return_spatial=False,
            )
            f_mod = self.text_enc(text_eos, text_words, text_mask)
            v_ref, _ = self.composer.encode_gallery(f_ref, r_g)
            v_tgt, tgt_frame = self.composer.encode_gallery(f_tgt, t_g)
            q_c, q_frame, q_skip = self.composer.compose_query(
                f_ref, r_g, r_sp256, r_pmask, f_mod, text_words, text_mask, text_eos,
            )

        scale = self.scale.float()
        loss_nce, _ = self._bi_gibbs_nce(
            q_c, v_tgt, v_ref, labels, dup_t, valid_q2t, valid_t2q, scale,
        )
        loss_kl = (
            self._frame_isometry_loss(q_c, v_tgt, tgt_frame)
            if self.kl_weight > 0.0 else torch.zeros((), device=device)
        )

        if self.slot_ortho_weight > 0.0 and not self.plain_composer:
            l_oq, rank_q = slot_decorrelation_loss(q_frame, margin=self.slot_ortho_margin)
            l_ot, _ = slot_decorrelation_loss(tgt_frame, margin=self.slot_ortho_margin)
            loss_ortho = 0.5 * (l_oq + l_ot)
        else:
            loss_ortho = torch.zeros((), device=device)
            rank_q = 1.0

        total = loss_nce + self.kl_weight * loss_kl + self.slot_ortho_weight * loss_ortho

        with torch.no_grad():
            gal_clip_cos = float((v_tgt.float() * tgt_global.detach().float()).sum(dim=-1).mean().item())

        metrics = {
            "total": float(total.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "kl": float(loss_kl.detach().item()),
            "mrc": 0.0,
            "ortho": float(loss_ortho.detach().item()),
            "slot_rank": rank_q,
            "phi": 0.0,
            "scale": float(self.scale.detach().item()),
            "gal_cos": gal_clip_cos,
            "dino_alpha": 0.0,
            "hub_gamma": 0.0,
            "q_skip": float(q_skip.detach().mean().item()),
            "gal_skip": float(self.composer.skip_gal.detach().item()),
        }
        return total, metrics

    def export_state(self):
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        return OrderedDict(
            (name, tensor.detach().cpu())
            for name, tensor in self.state_dict().items()
            if name in trainable
        )

    def load_exported_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys in OPFC checkpoint: {unexpected[:5]}")
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(f"Missing trainable keys in OPFC checkpoint: {missing_trainable[:5]}")
