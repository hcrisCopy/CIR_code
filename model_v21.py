"""CIR V2.1: Full-256-Patch Text-Guided Cross-Attention + Complement DINOv3 + Bug-Fixed P_perp.

Directly addresses the four method-design flaws exposed by V2.0 and forensic failure-slice analysis:
  1. Eliminates blind 256 -> 4 pre-pooling before reading text: retains all 257 tokens
     ([CLS, 256 fused (cpatch + cvalue)]) and runs direct token-level Cross-Attention +
     Geometry-Preserving Set-Transformer Attention Pooling (GeoPMA).
  2. Unchains the Query representation from V2.0's `+1.3 * ref_global` anchor via a dynamic
     per-query gate (w_r(q), w_t(q)) plus an explicit reference hard-negative repulsion margin
     (`ref_margin = 0.05`) to break the 62.6% reference-sticky failure mode on comparative edits.
  3. Fixes `logit_scale` strangulation: initialises scale at 18.0 with 10x LR and ZERO weight decay.
  4. Replaces text-blind DINOv3 pooling and fixes the `hub_gamma` suicide bug:
       * `ComplementDinoReader` uses CLIP-value spatial modes (`umode_c`) to detect edit modes and
         reads preserved visual details from the exact spatial complement in `umode_d` (+ `dino_cls`).
       * `StaticHubScorer` adds exact O(K) `P_perp` strictly to candidate targets (`sim_qt`) and
         NEVER to the self-reference hard-negative column (`sim_qr`).

Clean ablation variants (`VARIANT_CONFIG_V21`):
  * v21_base       Full 256-Patch CrossAttn + GeoPMA + Unchained Query + Symmetric [NULL] Gallery
                   + Ref Margin + Sharp logit_scale + CLIP L_klp (100% frozen CLIP-ViT-H vision).
  * v21_dino_comp  + Text-Complement DINOv3 Preservation Reader (`umode_c -> umode_d` + `dino_cls`).
  * v21_dual_kl    + Dual-Space (CLIP multi-slot + DINOv3) Soft Relational Distillation L_klp.
  * v21_ours       + Bug-Fixed Static Hub P_perp preservation scorer.
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import StaticHubScorer, orthogonal_complement_cosine
from spec import CLIP_DIM, CLIP_TOKENS


VARIANT_CONFIG_V21 = {
    "v21_base": dict(dino_comp=False, dual_kl=False, pperp=False),
    "v21_dino_comp": dict(dino_comp=True, dual_kl=False, pperp=False),
    "v21_dual_kl": dict(dino_comp=True, dual_kl=True, pperp=False),
    "v21_ours": dict(dino_comp=True, dual_kl=True, pperp=True),
}


class DualGrainTokenBuilder(nn.Module):
    """Build full 257-token visual sequences [CLS, 256 fused(cpatch + cvalue)] without pre-pooling."""

    def __init__(self, dim=CLIP_DIM, patch_drop=0.4, feat_noise=0.1, dropout=0.4):
        super().__init__()
        self.dim = dim
        self.patch_drop = float(patch_drop)
        self.feat_noise = float(feat_noise)

        self.val_mix_logit = nn.Parameter(torch.tensor(0.0))  # 0.5 equal blend at step 0
        self.fuse_norm = nn.LayerNorm(dim * 2)
        self.fuse_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.fuse_mlp[-1].weight)
        nn.init.zeros_(self.fuse_mlp[-1].bias)
        self.pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))

    def _jitter(self, x):
        if self.training and self.feat_noise > 0.0:
            # Scale by 1/sqrt(D) so `feat_noise` equals the expected L2 spherical perturbation norm.
            scale = self.feat_noise / math.sqrt(x.shape[-1])
            noise = torch.randn_like(x) * scale
            return F.normalize(x.float() + noise.float(), dim=-1).to(x.dtype)
        return x

    def _keep_mask(self, b, n_tok, device):
        keep = torch.ones(b, n_tok, dtype=torch.bool, device=device)
        if self.training and self.patch_drop > 0.0:
            keep = torch.rand(b, n_tok, device=device) >= self.patch_drop
            empty = ~keep.any(dim=-1)
            if empty.any():
                keep[empty, 0] = True
        return keep

    def forward(self, clip_global, clip_patch, clip_value):
        b, n_tok, _ = clip_patch.shape
        g = self._jitter(clip_global)
        p = self._jitter(clip_patch)
        v = self._jitter(clip_value)

        mix = torch.sigmoid(self.val_mix_logit).to(p.dtype)
        base = (1.0 - mix) * p + mix * v
        delta = 0.25 * torch.tanh(self.fuse_mlp(self.fuse_norm(torch.cat([p, v], dim=-1))))
        patches = F.normalize(base + delta, dim=-1) + self.pos_emb.to(p.dtype)

        tokens = torch.cat([g.unsqueeze(1), patches], dim=1)  # [B, 257, D]
        patch_keep = self._keep_mask(b, n_tok, p.device)
        cls_keep = torch.ones(b, 1, dtype=torch.bool, device=p.device)
        vis_mask = torch.cat([cls_keep, patch_keep], dim=1)   # [B, 257]
        return tokens, vis_mask, g


class GeoPMA(nn.Module):
    """Geometry-preserving multi-head attention pooling (no random V/O scrambling at step 0)."""

    def __init__(self, dim=CLIP_DIM, num_seeds=4, num_heads=8, dropout=0.4):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.dim = dim
        self.num_seeds = num_seeds
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.seeds = nn.Parameter(torch.randn(1, num_seeds, dim) * 0.02)
        self.cond_norm = nn.LayerNorm(dim)
        self.cond_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, num_seeds * dim),
        )
        nn.init.zeros_(self.cond_proj[-1].weight)
        nn.init.zeros_(self.cond_proj[-1].bias)

        self.ln_q = nn.LayerNorm(dim)
        self.ln_k = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.out_norm = nn.LayerNorm(dim)
        self.out_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)

    def forward(self, tokens, vis_mask, cond_vec):
        # tokens: [B, L, D]; vis_mask: bool [B, L]; cond_vec: [B, D]
        b, L, d = tokens.shape
        cond = self.cond_proj(self.cond_norm(cond_vec)).view(b, self.num_seeds, d)
        q_in = self.seeds.expand(b, -1, -1) + 0.25 * torch.tanh(cond)

        q = self.q_proj(self.ln_q(q_in)).view(b, self.num_seeds, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(self.ln_k(tokens)).view(b, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = tokens.view(b, L, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~vis_mask[:, None, None, :], -1e4)
        attn = self.attn_drop(torch.softmax(logits, dim=-1)).to(tokens.dtype)
        pooled = torch.matmul(attn, v).transpose(1, 2).reshape(b, self.num_seeds, d)

        delta = 0.25 * torch.tanh(self.out_mlp(self.out_norm(pooled)))
        slots = F.normalize(pooled + delta, dim=-1)  # [B, M, D]
        return slots


class PatchCrossAttnComposer(nn.Module):
    """Symmetric 257-patch Cross-Attention + GeoPMA composer with unchained query gate."""

    def __init__(self, dim=CLIP_DIM, num_heads=8, num_seeds=4, dropout=0.4):
        super().__init__()
        self.dim = dim
        self.null_text = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.ln_vis = nn.LayerNorm(dim)
        self.ln_txt = nn.LayerNorm(dim)
        self.xattn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.xattn.out_proj.weight)
        nn.init.zeros_(self.xattn.out_proj.bias)
        self.xattn_drop = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        self.ffn_drop = nn.Dropout(dropout)

        self.pma = GeoPMA(dim=dim, num_seeds=num_seeds, num_heads=num_heads, dropout=dropout)

        # Unchained dynamic query gate: predicts (w_ref, w_txt) in (0, 1)^2 per query.
        self.query_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 2),
        )
        nn.init.zeros_(self.query_gate[-1].weight)
        nn.init.zeros_(self.query_gate[-1].bias)  # starts symmetrically at w_r=0.5, w_t=0.5

        self.q_pool_logit = nn.Parameter(torch.tensor(0.0))   # maps to ~0.8 in [0.1, 1.5]
        self.g_pool_logit = nn.Parameter(torch.tensor(-2.0))  # gentle step-0 gallery residual (~0.27 in [0.1, 1.5])
        self.skip_gal_logit = nn.Parameter(torch.tensor(0.0))  # maps to 1.2 in [0.6, 1.8]

    @property
    def q_pool_scale(self):
        return 0.1 + 1.4 * torch.sigmoid(self.q_pool_logit)

    @property
    def g_pool_scale(self):
        return 0.1 + 1.4 * torch.sigmoid(self.g_pool_logit)

    @property
    def skip_gal(self):
        return 0.6 + 1.2 * torch.sigmoid(self.skip_gal_logit)

    def _interact(self, vis_tokens, txt_tokens, txt_mask):
        ctx, _ = self.xattn(
            self.ln_vis(vis_tokens),
            self.ln_txt(txt_tokens),
            self.ln_txt(txt_tokens),
            key_padding_mask=(~txt_mask if txt_mask is not None else None),
            need_weights=False,
        )
        h = vis_tokens + self.xattn_drop(ctx)
        h = h + self.ffn_drop(self.ffn(self.ln_ffn(h)))
        return h

    def compose_query(self, vis_tokens, vis_mask, ref_global, text_words, text_mask, text_eos):
        h = self._interact(vis_tokens, text_words, text_mask)
        slots = self.pma(h, vis_mask, text_eos)
        pooled = F.normalize(slots.mean(dim=1), dim=-1)

        gates = torch.sigmoid(self.query_gate(torch.cat([ref_global, text_eos], dim=-1)))
        w_r, w_t = gates[:, 0:1], gates[:, 1:2]
        q_vec = F.normalize(self.q_pool_scale * pooled + w_r * ref_global + w_t * text_eos, dim=-1)
        return q_vec, slots, w_r, w_t

    def encode_gallery(self, vis_tokens, vis_mask, tgt_global):
        b = vis_tokens.shape[0]
        null_seq = self.null_text.expand(b, -1, -1).to(vis_tokens.dtype)
        null_vec = null_seq.squeeze(1)
        h = self._interact(vis_tokens, null_seq, txt_mask=None)
        slots = self.pma(h, vis_mask, null_vec)
        pooled = F.normalize(slots.mean(dim=1), dim=-1)
        v_vec = F.normalize(self.g_pool_scale * pooled + self.skip_gal * tgt_global, dim=-1)
        return v_vec, slots


class ComplementDinoReader(nn.Module):
    """Text-complement DINOv3 visual preservation reader using spatially aligned (umode_c, umode_d).

    `umode_c` (CLIP value space) and `umode_d` (DINOv3 space) share the exact same top-12 spatial
    eigenvectors E. On the query side, CLIP text-to-umode_c similarity locates edit-targeted modes;
    the spatial complement weights softmax(-a_k / tau) then read preserved details from `umode_d`
    and inject them through a zero-initialised, norm-bounded residual (alpha <= alpha_max).
    """

    def __init__(self, dim=CLIP_DIM, dropout=0.4, alpha_max=0.15, feat_noise=0.1):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.feat_noise = float(feat_noise)
        self.tau_logit = nn.Parameter(torch.tensor(0.0))      # maps to ~0.27 in [0.05, 0.5]
        self.cls_mix_logit = nn.Parameter(torch.tensor(0.0))  # maps to 0.5 in [0.0, 1.0]
        self.alpha_logit = nn.Parameter(torch.tensor(-1.0))

        self.norm_c = nn.LayerNorm(dim)
        self.norm_d = nn.LayerNorm(dim)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    @property
    def alpha(self):
        return self.alpha_max * torch.sigmoid(self.alpha_logit)

    @property
    def tau_keep(self):
        return 0.05 + 0.45 * torch.sigmoid(self.tau_logit)

    def _jitter(self, x):
        unit = F.normalize(x.float(), dim=-1)
        if self.training and self.feat_noise > 0.0:
            scale = self.feat_noise / math.sqrt(x.shape[-1])
            return F.normalize(unit + torch.randn_like(unit) * scale, dim=-1)
        return unit

    def _apply_residual(self, base_vec, dino_vec):
        joint = torch.cat([
            self.norm_c(base_vec),
            self.norm_d(dino_vec.to(base_vec.dtype)),
        ], dim=-1)
        delta = torch.tanh(self.proj(joint))
        return F.normalize(base_vec + self.alpha * delta, dim=-1)

    def forward_query(self, q_pre, umode_c, umode_d, dino_cls, text_words, text_mask):
        # Compute spatial energy prior from raw DINOv3 mode norms before unit-normalising.
        log_e = umode_d.float().norm(dim=-1).clamp_min(1e-6).log()  # [B, 12]
        u_c = self._jitter(umode_c)        # [B, 12, D]
        u_d = self._jitter(umode_d)        # [B, 12, D]
        d_cls = self._jitter(dino_cls)     # [B, D]
        w_t = F.normalize(text_words.float(), dim=-1)  # [B, T, D]

        # Exclude BOS (0) and EOS (last valid token) when measuring word-mode alignment.
        b = u_c.shape[0]
        valid = text_mask.clone()
        valid[:, 0] = False
        eos_pos = text_mask.sum(dim=-1) - 1
        valid[torch.arange(b, device=u_c.device), eos_pos] = False
        empty = ~valid.any(dim=-1)
        if empty.any():
            valid[empty] = text_mask[empty]

        # Use unsigned |cos| so both positive and negative poles of spatial eigenvectors e_k
        # (k >= 1) are recognised as edit-targeted and suppressed in the preserved complement.
        sim_abs = torch.einsum("bkd,btd->bkt", u_c, w_t).abs()
        sim_abs = sim_abs.masked_fill(~valid.unsqueeze(1), -1.0)
        edit_aff = sim_abs.max(dim=-1).values                                           # [B, 12]
        keep_w = torch.softmax(log_e - edit_aff / self.tau_keep.float(), dim=-1)        # [B, 12]

        cls_mix = torch.sigmoid(self.cls_mix_logit).float()
        d_keep = F.normalize(torch.einsum("bk,bkd->bd", keep_w, u_d) + cls_mix * d_cls, dim=-1)
        return self._apply_residual(q_pre, d_keep)

    def forward_gallery(self, v_pre, umode_d, dino_cls):
        log_e = umode_d.float().norm(dim=-1).clamp_min(1e-6).log()  # [B, 12]
        gal_w = torch.softmax(log_e, dim=-1)                        # [B, 12]
        u_d = self._jitter(umode_d)
        d_cls = self._jitter(dino_cls)
        cls_mix = torch.sigmoid(self.cls_mix_logit).float()
        d_gal = F.normalize(torch.einsum("bk,bkd->bd", gal_w, u_d) + cls_mix * d_cls, dim=-1)
        return self._apply_residual(v_pre, d_gal)


class CIRModelV21(nn.Module):
    """Full CIR V2.1 model (DDP-safe, zero unused parameters, clean per-variant instantiation)."""

    def __init__(self, clip_tower, variant="v21_base", dropout=0.5,
                 patch_drop=0.4, feat_noise=0.1, label_smoothing=0.05,
                 kl_temp=0.1, kl_weight=1.0, dino_kl_weight=0.35,
                 dino_alpha_max=0.15, hub_gamma_max=0.15, ref_margin=0.05):
        super().__init__()
        if variant not in VARIANT_CONFIG_V21:
            raise ValueError(f"Unknown V2.1 variant {variant!r}; choose from {sorted(VARIANT_CONFIG_V21)}.")
        self.variant = variant
        raw_flags = VARIANT_CONFIG_V21[variant]
        # Expose unified flag interface expected by train_v2.py and eval_v2.py.
        self.flags = {
            "dual_kl": raw_flags["dual_kl"],
            "dino_proto": raw_flags["dino_comp"],   # triggers umode_d loading
            "dino_comp": raw_flags["dino_comp"],    # triggers umode_c + umode_d loading
            "hub_phi": raw_flags["pperp"],          # triggers static hub loading
            "pperp": raw_flags["pperp"],
        }
        self.label_smoothing = float(label_smoothing)
        self.kl_temp = float(kl_temp)
        self.kl_weight = float(kl_weight)
        self.dino_kl_weight = float(dino_kl_weight) if raw_flags["dual_kl"] else 0.0
        self.ref_margin = float(ref_margin)

        self.clip = clip_tower
        self.clip.set_text_trainable(True)

        self.tokens = DualGrainTokenBuilder(
            dim=CLIP_DIM, patch_drop=patch_drop, feat_noise=feat_noise, dropout=dropout,
        )
        self.composer = PatchCrossAttnComposer(
            dim=CLIP_DIM, num_heads=8, num_seeds=4, dropout=dropout,
        )
        self.dino_reader = (
            ComplementDinoReader(
                dim=CLIP_DIM, dropout=dropout, alpha_max=dino_alpha_max, feat_noise=feat_noise,
            )
            if raw_flags["dino_comp"] else None
        )
        self.hub_scorer = (
            StaticHubScorer(dim=CLIP_DIM, gamma_max=hub_gamma_max, dropout=dropout)
            if raw_flags["pperp"] else None
        )

        # Sharp CLIP retrieval temperature (init=18.0, dedicated 10x LR & weight_decay=0.0).
        self.logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(5.0, 40.0)

    def parameter_groups(self, text_lr, head_lr, weight_decay):
        """Three clean param groups: CLIP text (low LR), logit_scale (10x LR, wd=0), head."""
        text_params = [p for p in self.clip.text_parameters if p.requires_grad]
        text_ids = {id(p) for p in text_params}
        scale_id = id(self.logit_scale)
        head_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in text_ids and id(p) != scale_id
        ]
        return [
            {"params": text_params, "lr": text_lr, "weight_decay": weight_decay, "name": "clip_text"},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
            {"params": [self.logit_scale], "lr": head_lr * 10.0, "weight_decay": 0.0, "name": "logit_scale"},
        ]

    def encode_gallery_batch(self, clip_global, clip_patch, clip_value,
                             dino_cls=None, dino_modes=None, clip_modes=None):
        vis_tok, vis_mask, g = self.tokens(clip_global, clip_patch, clip_value)
        v_vec, slots = self.composer.encode_gallery(vis_tok, vis_mask, g)
        if self.dino_reader is not None:
            if dino_cls is None or dino_modes is None:
                raise ValueError("dino_comp requires dino_cls and dino_modes for gallery encoding.")
            v_vec = self.dino_reader.forward_gallery(v_vec, dino_modes, dino_cls)
        return v_vec, slots

    def encode_query_batch(self, captions, ref_global, ref_patch, ref_value,
                           ref_dino_cls=None, ref_dino_modes=None, ref_clip_modes=None):
        device = ref_global.device
        text_words, text_mask, text_eos = self.clip.encode_text(captions, device)
        vis_tok, vis_mask, g = self.tokens(ref_global, ref_patch, ref_value)
        q_vec, _, _, _ = self.composer.compose_query(
            vis_tok, vis_mask, g, text_words, text_mask, text_eos,
        )
        if self.dino_reader is not None:
            if ref_clip_modes is None or ref_dino_modes is None or ref_dino_cls is None:
                raise ValueError("dino_comp requires ref_clip_modes, ref_dino_modes, and ref_dino_cls.")
            q_vec = self.dino_reader.forward_query(
                q_vec, ref_clip_modes, ref_dino_modes, ref_dino_cls, text_words, text_mask,
            )
        gamma = self.hub_scorer.gamma(text_eos) if self.hub_scorer is not None else None
        return q_vec, gamma

    def score_queries(self, q_vec, gal_vec, gamma=None, ref_hub=None, gal_hub=None,
                      ref_rows=None, gal_rows=None):
        """Compute [B, M] retrieval scores with optional bug-fixed P_perp (zeroed on self-ref)."""
        sim = q_vec.float() @ gal_vec.float().t()
        if self.hub_scorer is not None:
            if gamma is None or ref_hub is None or gal_hub is None:
                raise ValueError("v21_ours requires gamma, ref_hub, and gal_hub for scoring.")
            p_perp = orthogonal_complement_cosine(ref_hub, gal_hub)
            if ref_rows is not None and gal_rows is not None:
                r_t = torch.as_tensor(ref_rows, device=sim.device).unsqueeze(1)
                g_t = torch.as_tensor(gal_rows, device=sim.device).unsqueeze(0)
                p_perp = p_perp.masked_fill(r_t == g_t, 0.0)
            sim = sim + gamma.float() * p_perp
        return sim

    def _soft_kl_loss(self, q_vec, v_tgt, tgt_slots, tgt_dino_cls):
        """Multi-slot target-to-query soft relational distillation (CLIP or Dual-Space)."""
        slot_flat = F.normalize(F.normalize(tgt_slots.float(), dim=-1).flatten(1), dim=-1)
        sim_clip_tt = slot_flat @ slot_flat.t()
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
        """Training forward pass returning total loss and diagnostic scalars."""
        device = batch["ref_global"].device
        b = batch["ref_global"].shape[0]
        text_words, text_mask, text_eos = self.clip.encode_text(batch["captions"], device)

        r_tok, r_mask, r_g = self.tokens(batch["ref_global"], batch["ref_patch"], batch["ref_value"])
        t_tok, t_mask, t_g = self.tokens(batch["tgt_global"], batch["tgt_patch"], batch["tgt_value"])

        q_vec, _, w_r, w_t = self.composer.compose_query(r_tok, r_mask, r_g, text_words, text_mask, text_eos)
        v_tgt, tgt_slots = self.composer.encode_gallery(t_tok, t_mask, t_g)
        v_ref, _ = self.composer.encode_gallery(r_tok, r_mask, r_g)

        if self.dino_reader is not None:
            q_vec = self.dino_reader.forward_query(
                q_vec, batch["ref_clip_modes"], batch["ref_dino_modes"], batch["ref_dino_cls"],
                text_words, text_mask,
            )
            v_tgt = self.dino_reader.forward_gallery(v_tgt, batch["tgt_dino_modes"], batch["tgt_dino_cls"])
            v_ref = self.dino_reader.forward_gallery(v_ref, batch["ref_dino_modes"], batch["ref_dino_cls"])

        sim_qt = q_vec.float() @ v_tgt.float().t()  # [B, B]
        # Reference explicit hard negative with mild repulsion margin (NEVER add P_perp here!).
        sim_qr = (q_vec.float() * v_ref.float()).sum(dim=-1, keepdim=True) + self.ref_margin

        gamma_mean = 0.0
        if self.hub_scorer is not None:
            gamma = self.hub_scorer.gamma(text_eos).float()  # [B, 1]
            gamma_mean = float(gamma.detach().mean().item())
            s_perp_qt = orthogonal_complement_cosine(batch["ref_hub"], batch["tgt_hub"])
            sim_qt = sim_qt + gamma * s_perp_qt

        # Mask off-diagonal duplicate targets in InfoNCE (critical under visual-neighborhood
        # hard-batch sampling, where multiple queries sharing the same target image cluster together).
        tgt_rows = batch["tgt_row"]
        eye = torch.eye(b, dtype=torch.bool, device=device)
        dup_tgt = (tgt_rows.unsqueeze(1) == tgt_rows.unsqueeze(0)) & (~eye)
        valid_col = torch.cat([~dup_tgt, torch.ones((b, 1), dtype=torch.bool, device=device)], dim=1)

        logits = torch.cat([sim_qt, sim_qr], dim=1) * self.scale.float()
        logits = logits.masked_fill(~valid_col, float("-inf"))
        log_probs = F.log_softmax(logits, dim=-1)
        labels = torch.arange(b, device=device)
        nll = -log_probs[labels, labels]
        if self.label_smoothing > 0.0:
            smooth = -(log_probs.masked_fill(~valid_col, 0.0)).sum(dim=-1) / valid_col.float().sum(dim=-1)
            loss_nce = ((1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth).mean()
        else:
            loss_nce = nll.mean()
        loss_kl = self._soft_kl_loss(q_vec, v_tgt, tgt_slots, batch.get("tgt_dino_cls"))
        total = loss_nce + self.kl_weight * loss_kl

        with torch.no_grad():
            gal_clip_cos = float((v_tgt.float() * batch["tgt_global"].float()).sum(dim=-1).mean().item())
            alpha_val = float(self.dino_reader.alpha.item()) if self.dino_reader else 0.0

        metrics = {
            "total": float(total.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "kl": float(loss_kl.detach().item()),
            "phi": 0.0,
            "scale": float(self.scale.detach().item()),
            "gal_cos": gal_clip_cos,
            "dino_alpha": alpha_val,
            "hub_gamma": gamma_mean,
            "w_ref": float(w_r.detach().mean().item()),
            "w_txt": float(w_t.detach().mean().item()),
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
            raise ValueError(f"Unexpected keys in V2.1 checkpoint: {unexpected[:5]}")
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(f"Missing trainable keys in V2.1 checkpoint: {missing_trainable[:5]}")
