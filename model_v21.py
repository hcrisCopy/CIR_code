"""CIR V2.1 (V2.0-Anchored): Text-Guided 256-Patch Residual + Bidirectional InfoNCE + Decoupled Dual-Space DINOv3.

Grounded directly in TIP26-COMBINER (SymVisualEncoder + RemainGate + L_klp), ConText-CIR
(symmetric bidirectional InfoNCE over [targets | references] + calm tau=1/0.07), and our
empirical probes on frozen CLIP-ViT-H-14 + frozen 336px DINOv3-ViT-L/16:

  1. Space 1 — Geometry-Pure CLIP Semantic-Edit Space:
     * Preserves V2.0's proven 12-prototype symmetric architecture (69.11 FIQ, zero overfitting)
       so Gallery adapts cleanly (`gal_cos ~ 0.85`).
     * Adds a zero-initialised `TextGuidedPatchReader` on the Query side: the 12 text-conditioned
       prototypes attend directly over all 256 fused `(cpatch + cvalue)` spatial tokens without
       destroying step-0 geometry.
     * Decouples Query residual `q_skip(q) in [0.4, 1.2]` from Gallery `skip_gal in [0.6, 1.8]`
       to break reference-stickiness on comparative edits while preventing reference collapse.
     * Trained with ConText-CIR's bidirectional InfoNCE (`q -> [targets | refs]` + `t -> q`)
       with duplicate-target masking and calm temperature (`init=14.0`, clamp `[8.0, 20.0]`).

  2. Space 2 — Decoupled DINOv3 Visual-Preservation Space (ZERO drift to CLIP hypersphere):
     * `ComplementDinoSpaceHead` operates natively inside the 336px DINOv3-ViT-L/16 manifold:
       uses unsigned `|cos(umode_c, text_words)|` + mode energy prior to read text-complement
       preserved DINOv3 features (`d_keep`), predicts the target DINOv3 state `q_d` conditioned
       on CLIP text, and matches static gallery vectors `v_d` with its own auxiliary InfoNCE loss.
     * `StaticHubScorer` adds exact O(K) static orthogonal complement `P_perp(r, j)` strictly to
       candidate targets (NEVER to self-reference), proven +0.60 R@10 zero-training.
     * Factorized retrieval score:
         S(q, j) = q_c^T v_{c,j} + beta(q) * (q_d^T v_{d,j}) + gamma(q) * P_perp(r, j)

Clean ablation variants (`VARIANT_CONFIG_V21`):
  * v21_base       Pure frozen CLIP-H: V2.0 backbone + TextGuidedPatchReader + Decoupled q_skip
                   + Bidirectional [targets|refs] InfoNCE + calm scale=14 + CLIP L_klp.
  * v21_dino_comp  + Decoupled DINOv3 Preservation Space (`ComplementDinoSpaceHead`, beta <= 0.25).
  * v21_dual_kl    + Dual-Space (CLIP + DINOv3) Soft Relational Distillation L_klp.
  * v21_ours       + Bug-Fixed Static Hub P_perp preservation scorer (candidate targets only).
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import (
    SAA,
    StaticHubScorer,
    TextPrototypeEncoder,
    orthogonal_complement_cosine,
)
from spec import CLIP_DIM, CLIP_TOKENS


VARIANT_CONFIG_V21 = {
    # Legacy V2.1 variants (kept for checkpoint backward compatibility)
    "v21_base": dict(dino_comp=False, dual_kl=False, pperp=False, add_erase=False, twin_anneal=False),
    "v21_dino_comp": dict(dino_comp=True, dual_kl=False, pperp=False, add_erase=False, twin_anneal=False),
    "v21_dual_kl": dict(dino_comp=True, dual_kl=True, pperp=False, add_erase=False, twin_anneal=False),
    "v21_ours": dict(dino_comp=True, dual_kl=True, pperp=True, add_erase=False, twin_anneal=False),
    # Clean V2.2 variants: drops noisy Space-2 MLP head (autopsy -0.28) and keeps pure
    # Space 1 (CLIP Local Edit) + Space 2 (O(K) Orthogonal Complement P_perp) + Dual-Space KL.
    "v22_base": dict(dino_comp=False, dual_kl=False, pperp=False, add_erase=False, twin_anneal=False),
    "v22_pperp": dict(dino_comp=False, dual_kl=False, pperp=True, add_erase=False, twin_anneal=False),
    "v22_dual_kl": dict(dino_comp=False, dual_kl=True, pperp=False, add_erase=False, twin_anneal=False),
    "v22_ours": dict(dino_comp=False, dual_kl=True, pperp=True, add_erase=False, twin_anneal=False),
    # V3.0 Symmetric Dual-Space Purification variants (SDP-CIR, legacy backward compat):
    "v3_base": dict(dino_comp=False, dual_kl=False, pperp=False, zca_ssl=False, add_erase=True, twin_anneal=False, edit_subspace=False),
    "v3_anneal": dict(dino_comp=False, dual_kl=True, pperp=True, zca_ssl=False, add_erase=False, twin_anneal=True, edit_subspace=False),
    "v3_ours": dict(dino_comp=False, dual_kl=True, pperp=True, zca_ssl=False, add_erase=True, twin_anneal=True, edit_subspace=False),
    # V4.1 Proximity-Partitioned Dual-Space CIR (PPDS-CIR, exact Partition of Unity (1-pi) + pi == 1):
    #   * v4_base: Pure CLIP-H Add-and-Erase composer (NO frozen SSL anywhere).
    #   * v4_kl:   Ablation only — adds training-time dual_kl feature coupling.
    #   * v4_ours: Strict dual-space decoupling (NO dual_kl): pure CLIP-H Space 1 + detached
    #              single-vector train-ZCA SSL preservation gate with chordal-distance weight (1 - pi)
    #              + proximity-anchored instruction-subspace B(T) displacement verification (pi * S_E).
    "v4_base": dict(dino_comp=False, dual_kl=False, pperp=False, zca_ssl=False, add_erase=True, twin_anneal=False, edit_subspace=False, plain_composer=False),
    "v4_kl": dict(dino_comp=False, dual_kl=True, pperp=False, zca_ssl=False, add_erase=True, twin_anneal=False, edit_subspace=False, plain_composer=False),
    "v4_ours": dict(dino_comp=False, dual_kl=False, pperp=False, zca_ssl=True, add_erase=True, twin_anneal=True, edit_subspace=True, plain_composer=False),
    # DAE module ablation variants (COMBINER-style component isolation):
    #   * v4_plain:       Plain CLIP-ViT-H/14 + global [CLS]+[EOS] gated residual MLP combiner
    #                     (no DAE-Composer, no WVER, no SPUV; pair with --one-way-nce --kl-weight 0).
    #   * v4_no_dae_comp: Keeps DAE-Relations + WVER + SPUV, replaces DAE-Composer (256-Patch 12-Slot
    #                     Add-and-Erase) with plain global [CLS]+[EOS] gated residual MLP combiner.
    "v4_plain": dict(dino_comp=False, dual_kl=False, pperp=False, zca_ssl=False, add_erase=False, twin_anneal=False, edit_subspace=False, plain_composer=True),
    "v4_no_dae_comp": dict(dino_comp=False, dual_kl=False, pperp=False, zca_ssl=True, add_erase=False, twin_anneal=True, edit_subspace=True, plain_composer=True),
}


@torch.no_grad()
def compute_instruction_edit_direction(q_c, v_ref, text_words, text_mask, text_eos, max_rank=8):
    """Project composed displacement (q_c - v_ref) onto instruction subspace B(T) -> unit vector d_T.

    Because P_{B(T)} = B B^T is an orthogonal projection (P^T = P = P^2), candidate displacement
    alignment inside B(T) simplifies identically to an O(1) dot product:
        <normalize(P_T(q - r)), P_T(v_j - r)> == d_T^T v_j - d_T^T v_r,
    guaranteeing exact zero score on unedited twins (v_j == v_r) and zero [N_q, N_g, r] memory overhead.
    """
    bsz, _, dim = text_words.shape
    w_cpu = text_words.detach().float().cpu()
    m_cpu = text_mask.detach().bool().cpu()
    e_cpu = text_eos.detach().float().cpu()
    dq_cpu = (F.normalize(q_c.detach().float(), dim=-1) - F.normalize(v_ref.detach().float(), dim=-1)).cpu()
    d_out = torch.zeros((bsz, dim), dtype=torch.float32)
    eps = 1e-6
    for i in range(bsz):
        valid_len = int(m_cpu[i].sum().item())
        if valid_len > 2:
            toks = torch.cat([w_cpu[i, 1:valid_len - 1], e_cpu[i:i + 1]], dim=0)
        else:
            toks = e_cpu[i:i + 1]
        u, s, _ = torch.linalg.svd(toks.t(), full_matrices=False)
        keep = int((s > 1e-4 * s[0]).sum().item())
        r = max(1, min(int(max_rank), keep))
        basis = u[:, :r]  # [D, r]
        proj = basis @ (basis.t() @ dq_cpu[i])
        d_out[i] = proj / proj.norm().clamp_min(eps)
    return d_out.to(q_c.device)


def slot_decorrelation_loss(protos, margin=0.30):
    """Margin-based off-diagonal slot cosine regularizer + Shannon effective rank diagnostic."""
    with torch.amp.autocast("cuda", enabled=False):
        u = F.normalize(protos.float(), dim=-1, eps=1e-6)  # [B, U, D]
        gram = torch.bmm(u, u.transpose(1, 2))             # [B, U, U]
        k = u.shape[1]
        eye = torch.eye(k, dtype=torch.bool, device=u.device).unsqueeze(0)
        off = gram.masked_select(~eye).abs()
        loss = F.relu(off - float(margin)).pow(2).mean()
        with torch.no_grad():
            g_sub = gram[: min(32, gram.shape[0])].float()
            evals = torch.linalg.eigvalsh(g_sub).clamp_min(1e-12)
            p = evals / evals.sum(dim=-1, keepdim=True)
            eff_rank = float((-(p * p.log()).sum(dim=-1)).exp().mean().item())
    return loss, eff_rank


def masked_smooth_ce(logits, labels, valid_mask, label_smoothing=0.05):
    """Cross-entropy with exact masking of invalid columns (excluded from both softmax & smoothing)."""
    masked = logits.masked_fill(~valid_mask, float("-inf"))
    log_probs = F.log_softmax(masked, dim=-1)
    nll = -log_probs[torch.arange(logits.shape[0], device=logits.device), labels]
    if label_smoothing > 0.0:
        valid_count = valid_mask.float().sum(dim=-1).clamp_min(1.0)
        smooth = -(log_probs.masked_fill(~valid_mask, 0.0)).sum(dim=-1) / valid_count
        return ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()
    return nll.mean()


class DualGrainVisualEncoder(nn.Module):
    """V2.0-anchored multi-grain prototype encoder that also returns all 256 fused spatial tokens."""

    def __init__(self, dim=CLIP_DIM, p_glob=4, q_patch=4, q_val=4, dropout=0.5,
                 patch_drop=0.4, feat_noise=0.25):
        super().__init__()
        self.dim = dim
        self.p_glob = p_glob
        self.q_patch = q_patch
        self.q_val = q_val
        self.num_proto = p_glob + q_patch + q_val
        self.patch_drop = float(patch_drop)
        self.feat_noise = float(feat_noise)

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

        self.val_mix_logit = nn.Parameter(torch.tensor(0.0))  # 0.5 cpatch + 0.5 cvalue for 256-grid

    def _jitter(self, x):
        if self.training and self.feat_noise > 0.0:
            # Dimension-invariant spherical Gaussian perturbation: expected L2 norm == feat_noise.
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
        saa_mask = keep_mask if (self.training and self.patch_drop > 0.0) else None

        g_delta = self.glob_views(self.glob_norm(g)).view(b, self.p_glob, self.dim)
        f_glob = F.normalize(g.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        p_in = F.normalize(p + 0.25 * torch.tanh(self.patch_proj(self.patch_norm(p))), dim=-1)
        f_patch = F.normalize(self.patch_saa(p_in, valid_mask=saa_mask), dim=-1)

        v_in = F.normalize(v + 0.25 * torch.tanh(self.val_proj(self.val_norm(v))), dim=-1)
        f_val = F.normalize(self.val_saa(v_in, valid_mask=saa_mask), dim=-1)

        f_vis = torch.cat([f_glob, f_patch, f_val], dim=1)  # [B, 12, D]
        if not return_spatial:
            return f_vis, g

        mix = torch.sigmoid(self.val_mix_logit).to(p.dtype)
        spatial_256 = F.normalize((1.0 - mix) * p_in + mix * v_in, dim=-1)
        return f_vis, g, spatial_256, keep_mask


class TextGuidedPatchReader(nn.Module):
    """Zero-initialised 256-patch Cross-Attention residual driven by text-conditioned prototypes."""

    def __init__(self, dim=CLIP_DIM, num_heads=8, dropout=0.4):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, f_ref_ctx, f_mod, spatial_256, patch_mask):
        # Queries (12 prototypes combining reference context + edit text) attend to all 256 patches.
        q = self.ln_q(f_ref_ctx + f_mod)
        kv = self.ln_kv(spatial_256 + self.pos_emb.to(spatial_256.dtype))
        ctx, _ = self.attn(q, kv, kv, key_padding_mask=~patch_mask, need_weights=False)
        return F.normalize(f_ref_ctx + self.drop(ctx), dim=-1)


class SymmetricComposerV21(nn.Module):
    """V2.0 SymmetricComposer + TextGuidedPatchReader + decoupled safe Query/Gallery skips."""

    def __init__(self, dim=CLIP_DIM, num_proto=12, num_heads=8, dropout=0.5,
                 tangent_edit=False, free_skips=False, add_erase=False,
                 norm_proto_pool=False):
        super().__init__()
        self.dim = dim
        self.num_proto = num_proto
        self.tangent_edit = bool(tangent_edit)
        self.free_skips = bool(free_skips)
        self.add_erase = bool(add_erase)
        self.norm_proto_pool = bool(norm_proto_pool)

        self.xattn_q_norm = nn.LayerNorm(dim)
        self.xattn_kv_norm = nn.LayerNorm(dim)
        self.xattn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.xattn.out_proj.weight)
        nn.init.zeros_(self.xattn.out_proj.bias)
        self.xattn_drop = nn.Dropout(dropout)

        self.patch_reader = TextGuidedPatchReader(dim=dim, num_heads=num_heads, dropout=dropout)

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

        # V3.0 Pillar 1: Zero-initialized signed Add-and-Erase gates (exact V2.2 geometry at step 0).
        if self.add_erase:
            self.sign_mod_gate = nn.Sequential(
                nn.LayerNorm(dim * 3),
                nn.Linear(dim * 3, dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim // 2, 1),
            )
            self.erase_ref_gate = nn.Sequential(
                nn.LayerNorm(dim * 3),
                nn.Linear(dim * 3, dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim // 2, 1),
            )
            nn.init.zeros_(self.sign_mod_gate[-1].weight)
            nn.init.zeros_(self.sign_mod_gate[-1].bias)
            nn.init.zeros_(self.erase_ref_gate[-1].weight)
            nn.init.zeros_(self.erase_ref_gate[-1].bias)
        else:
            self.sign_mod_gate = None
            self.erase_ref_gate = None

        # Gallery skip starts at 1.20 for step-0 geometry; free_skips widens range to [0.2, 1.6]
        # so fine-grained local patches can speak loudly on CIRR subsets without altering step 0.
        init_gal_logit = math.log(2.5) if self.free_skips else 0.0
        self.skip_gal_logit = nn.Parameter(torch.tensor(init_gal_logit))
        # Query skip is decoupled and per-query adaptive (free_skips: [0.0, 0.80] init 0.40;
        # legacy: [0.15, 0.85] init 0.50).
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
        if self.free_skips:
            return 0.2 + 1.4 * torch.sigmoid(self.skip_gal_logit)
        return 0.6 + 1.2 * torch.sigmoid(self.skip_gal_logit)

    def _compose_saa(self, pair_tokens):
        h = torch.tanh(self.compose_saa1(pair_tokens))
        return self.compose_saa2(self.compose_drop(h))

    def compose_query(self, f_ref, ref_global, spatial_256, patch_mask,
                      f_mod, text_words, text_mask, text_eos):
        q_in = self.xattn_q_norm(f_ref)
        kv_in = self.xattn_kv_norm(text_words)
        ctx, _ = self.xattn(q_in, kv_in, kv_in, key_padding_mask=~text_mask, need_weights=False)
        f_ref_ctx = F.normalize(f_ref + self.xattn_drop(ctx), dim=-1)

        # Text-guided 256-patch spatial refinement (zero-init residual -> step-0 exact V2.0).
        f_ref_ctx = self.patch_reader(f_ref_ctx, f_mod, spatial_256, patch_mask)

        cup = self._compose_saa(torch.cat([f_ref_ctx, f_mod], dim=1))
        w_r = self.remain_gate(torch.cat([cup, f_ref_ctx], dim=-1))
        w_m = self.remain_gate(torch.cat([cup, f_mod], dim=-1))
        if self.add_erase:
            teos_exp = text_eos.unsqueeze(1).expand_as(f_mod)
            delta_m = torch.tanh(self.sign_mod_gate(torch.cat([cup, f_mod, teos_exp], dim=-1)))
            e_r = torch.tanh(self.erase_ref_gate(torch.cat([cup, f_ref_ctx, teos_exp], dim=-1)))
            f_mod_u = F.normalize(f_mod.float(), dim=-1, eps=1e-6).to(f_ref_ctx.dtype)
            proj = (f_ref_ctx * f_mod_u).sum(dim=-1, keepdim=True) * f_mod_u
            fused_proto = w_r * f_ref_ctx - e_r * proj + (w_m + delta_m) * f_mod
        else:
            fused_proto = w_r * f_ref_ctx + w_m * f_mod

        if self.tangent_edit:
            # Geodesic rotation on S^{d-1}: project edit vector orthogonally onto tangent space T_{r}S^{d-1},
            # then rotate by query-adaptive angle theta in [0.15, 1.35] rad (init ~0.75 rad -> cos~0.73).
            r_u = F.normalize(ref_global.float(), dim=-1)
            e_f = fused_proto.mean(dim=1).float()
            tangent = e_f - (e_f * r_u).sum(dim=-1, keepdim=True) * r_u
            tangent_dir = F.normalize(tangent, dim=-1, eps=1e-6)
            theta = 0.15 + 1.20 * torch.sigmoid(
                self.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)).float()
            )
            vec = F.normalize(torch.cos(theta) * r_u + torch.sin(theta) * tangent_dir, dim=-1).to(ref_global.dtype)
            return vec, fused_proto, torch.cos(theta)

        if self.free_skips:
            q_skip = 0.80 * torch.sigmoid(self.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)))
        else:
            q_skip = 0.15 + 0.70 * torch.sigmoid(self.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)))
        pooled = fused_proto.mean(dim=1)
        if self.norm_proto_pool:
            pooled = F.normalize(pooled.float(), dim=-1, eps=1e-6).to(ref_global.dtype)
        vec = F.normalize(pooled + q_skip * ref_global, dim=-1)
        return vec, fused_proto, q_skip

    def encode_gallery(self, f_tgt, tgt_global):
        cup = self._compose_saa(torch.cat([f_tgt, f_tgt], dim=1))
        w_t = self.remain_gate(torch.cat([cup, f_tgt], dim=-1))
        tgt_proto = w_t * f_tgt
        pooled = tgt_proto.mean(dim=1)
        if self.norm_proto_pool:
            pooled = F.normalize(pooled.float(), dim=-1, eps=1e-6).to(tgt_global.dtype)
        vec = F.normalize(pooled + self.skip_gal * tgt_global, dim=-1)
        return vec, tgt_proto


class PlainGlobalComposer(nn.Module):
    """Standard global [CLS]+[EOS] gated residual MLP combiner (Baldrati-style CLIP CIR baseline).

    Used strictly for DAE-Composer ablations (`v4_plain`, `v4_no_dae_comp`): removes all 256-patch
    cross-attention, 12-slot multi-grain prototypes, and signed Add-and-Erase gates while keeping
    identical fine-tuned CLIP-ViT-H/14 vision/text towers and step-0 geometry stability.
    """

    def __init__(self, dim=CLIP_DIM, dropout=0.5, feat_noise=0.0):
        super().__init__()
        self.dim = dim
        self.feat_noise = float(feat_noise)
        self.ref_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 2),
        )
        # Zero-init residual and gate logits so step-0 starts cleanly at normalized 0.5*(r + t).
        nn.init.zeros_(self.fuse_mlp[-1].weight)
        nn.init.zeros_(self.fuse_mlp[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.register_buffer("_skip_gal_const", torch.tensor(1.0), persistent=False)

    @property
    def skip_gal(self):
        return self._skip_gal_const

    def _jitter(self, x):
        if self.training and self.feat_noise > 0.0:
            scale = self.feat_noise / math.sqrt(x.shape[-1])
            return F.normalize(x.float() + torch.randn_like(x).float() * scale, dim=-1).to(x.dtype)
        return x

    def compose_query(self, ref_global, text_eos):
        r = self._jitter(ref_global)
        h = torch.cat([self.ref_proj(r), self.txt_proj(text_eos)], dim=-1)
        w = torch.softmax(self.gate(h).float(), dim=-1).to(r.dtype)
        delta = self.fuse_mlp(h)
        vec = F.normalize(w[:, 0:1] * r + w[:, 1:2] * text_eos + delta, dim=-1)
        return vec, vec.unsqueeze(1), w[:, 0:1]

    def encode_gallery(self, tgt_global):
        t = self._jitter(tgt_global)
        vec = F.normalize(t.float(), dim=-1).to(t.dtype)
        return vec, vec.unsqueeze(1)


class ComplementDinoSpaceHead(nn.Module):
    """Decoupled DINOv3-ViT-L/16 preservation & cross-modal prediction space (zero CLIP drift).

    Lives natively in the 336px DINOv3 hypersphere:
      * Query: reads text-complement preserved DINOv3 modes via unsigned |cos(umode_c, text_words)|
        weighted by raw spatial mode energy log||u_d||, then applies a zero-init cross-modal edit
        residual conditioned on (d_cls, d_keep, text_eos) -> q_d [B, D].
      * Gallery: static DINOv3 target embedding v_d [B, D] combining d_cls and energy-weighted
        umode_d (text-independent, computed once offline).
      * Adaptive fusion weight beta(q) in [0, beta_max] predicted from text_eos.
    """

    def __init__(self, dim=CLIP_DIM, dropout=0.5, beta_max=0.25, feat_noise=0.25):
        super().__init__()
        self.beta_max = float(beta_max)
        self.feat_noise = float(feat_noise)
        self.tau_logit = nn.Parameter(torch.tensor(0.0))      # ~0.27 in [0.05, 0.50]

        self.q_mlp = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.q_mlp[-1].weight)
        nn.init.zeros_(self.q_mlp[-1].bias)

        self.g_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.g_mlp[-1].weight)
        nn.init.zeros_(self.g_mlp[-1].bias)

        self.beta_gate = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.beta_gate[-1].weight)
        nn.init.constant_(self.beta_gate[-1].bias, -0.5)  # starts gently around 0.38 * beta_max (~0.095)

        self.dino_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def tau_keep(self):
        return 0.05 + 0.45 * torch.sigmoid(self.tau_logit)

    @property
    def scale(self):
        return self.dino_scale.exp().clamp(6.0, 22.0)

    def beta(self, text_eos):
        return self.beta_max * torch.sigmoid(self.beta_gate(text_eos))  # [B, 1]

    def _jitter(self, x):
        unit = F.normalize(x.float(), dim=-1)
        if self.training and self.feat_noise > 0.0:
            scale = self.feat_noise / math.sqrt(x.shape[-1])
            return F.normalize(unit + torch.randn_like(unit) * scale, dim=-1)
        return unit

    def encode_query(self, umode_c, umode_d, dino_cls, text_words, text_mask, text_eos):
        log_e = umode_d.float().norm(dim=-1).clamp_min(1e-6).log()
        u_c = self._jitter(umode_c)
        u_d = self._jitter(umode_d)
        d_cls = self._jitter(dino_cls)
        w_t = F.normalize(text_words.float(), dim=-1)

        b = u_c.shape[0]
        valid = text_mask.clone()
        valid[:, 0] = False
        eos_pos = text_mask.sum(dim=-1) - 1
        valid[torch.arange(b, device=u_c.device), eos_pos] = False
        empty = ~valid.any(dim=-1)
        if empty.any():
            valid[empty] = text_mask[empty]

        sim_abs = torch.einsum("bkd,btd->bkt", u_c, w_t).abs()
        sim_abs = sim_abs.masked_fill(~valid.unsqueeze(1), -1.0)
        edit_aff = sim_abs.max(dim=-1).values
        keep_w = torch.softmax(log_e - edit_aff / self.tau_keep.float(), dim=-1)

        d_keep = F.normalize(torch.einsum("bk,bkd->bd", keep_w, u_d), dim=-1)
        joint = torch.cat([d_cls, d_keep, text_eos.float()], dim=-1).to(text_eos.dtype)
        delta = self.q_mlp(joint).float()
        q_d = F.normalize(d_cls + 0.5 * d_keep + delta, dim=-1)
        return q_d

    def encode_gallery(self, umode_d, dino_cls):
        log_e = umode_d.float().norm(dim=-1).clamp_min(1e-6).log()
        gal_w = torch.softmax(log_e, dim=-1)
        u_d = self._jitter(umode_d)
        d_cls = self._jitter(dino_cls)
        d_mode = F.normalize(torch.einsum("bk,bkd->bd", gal_w, u_d), dim=-1)
        joint = torch.cat([d_cls, d_mode], dim=-1).to(dino_cls.dtype)
        delta = 0.5 * self.g_mlp(joint).float()
        return F.normalize(d_cls + 0.5 * d_mode + delta, dim=-1)


class CIRModelV21(nn.Module):
    """Full V2.0-anchored Decoupled Dual-Space CIR V2.1 model (DDP-safe, zero unused params)."""

    def __init__(self, clip_tower, variant="v22_ours", dropout=0.5,
                 patch_drop=0.4, feat_noise=0.25, label_smoothing=0.05,
                 kl_temp=0.1, kl_weight=1.0, dino_kl_weight=0.35,
                 dino_alpha_max=0.12, hub_gamma_max=0.20, ref_margin=0.0,
                 dino_aux_weight=0.3, online_vision=False,
                 unfreeze_vision_layers=0, unfreeze_text_layers=0,
                 grad_checkpoint=False, clip_dropout=0.0,
                 tangent_edit=False, mrc_weight=0.0, free_skips=False,
                 gate_topk=0, add_erase=None, twin_anneal_k=None,
                 slot_ortho_weight=0.0, slot_ortho_margin=0.30,
                 norm_proto_pool=False, edit_alpha=None, edit_rank=8,
                 one_way_nce=False):
        super().__init__()
        if variant not in VARIANT_CONFIG_V21:
            raise ValueError(f"Unknown V2.1/V2.2/V3/V4 variant {variant!r}; choose from {sorted(VARIANT_CONFIG_V21)}.")
        self.variant = variant
        self.online_vision = bool(online_vision)
        self.unfreeze_vision_layers = int(unfreeze_vision_layers) if self.online_vision else 0
        self.unfreeze_text_layers = int(unfreeze_text_layers)
        self.clip_dropout = float(clip_dropout)
        self.tangent_edit = bool(tangent_edit)
        self.mrc_weight = float(mrc_weight)
        self.free_skips = bool(free_skips)
        self.gate_topk = int(gate_topk)
        self.one_way_nce = bool(one_way_nce)
        raw_flags = VARIANT_CONFIG_V21[variant]
        self.plain_composer = bool(raw_flags.get("plain_composer", False))
        self.add_erase = False if self.plain_composer else (
            raw_flags.get("add_erase", False) if add_erase is None else bool(add_erase)
        )
        self.norm_proto_pool = bool(norm_proto_pool)
        if twin_anneal_k is None:
            if raw_flags.get("zca_ssl", False):
                self.twin_anneal_k = 1.0  # Exact Partition of Unity: (1 - pi) + pi == 1
            elif raw_flags.get("twin_anneal", False):
                self.twin_anneal_k = 4.0  # Legacy V3.1 power annealing
            else:
                self.twin_anneal_k = 0.0
        else:
            self.twin_anneal_k = float(twin_anneal_k)
        if edit_alpha is None:
            self.edit_alpha = 0.25 if raw_flags.get("edit_subspace", False) else 0.0
        else:
            self.edit_alpha = float(edit_alpha)
        self.edit_rank = int(edit_rank)
        self.slot_ortho_weight = 0.0 if self.plain_composer else float(slot_ortho_weight)
        self.slot_ortho_margin = float(slot_ortho_margin)
        use_zca = bool(raw_flags.get("zca_ssl", False))
        use_pperp = bool(raw_flags.get("pperp", False))
        use_edit_sub = bool(raw_flags.get("edit_subspace", False)) or (self.edit_alpha > 0.0)
        self.flags = {
            "dual_kl": raw_flags["dual_kl"],
            "dino_proto": raw_flags["dino_comp"],
            "dino_comp": raw_flags["dino_comp"],
            "dino_space": raw_flags["dino_comp"],
            "hub_phi": use_pperp,
            "pperp": use_pperp,
            "zca_ssl": use_zca,
            "edit_subspace": use_edit_sub,
            "add_erase": self.add_erase,
            "twin_anneal": self.twin_anneal_k > 0.0,
            "plain_composer": self.plain_composer,
            "one_way_nce": self.one_way_nce,
        }
        self.label_smoothing = float(label_smoothing)
        self.kl_temp = float(kl_temp)
        self.kl_weight = float(kl_weight)
        self.dino_kl_weight = float(dino_kl_weight) if raw_flags["dual_kl"] else 0.0
        self.dino_aux_weight = float(dino_aux_weight) if raw_flags["dino_comp"] else 0.0
        self.ref_margin = float(ref_margin)

        self.clip = clip_tower
        if hasattr(self.clip, "set_text_top_k_trainable"):
            self.clip.set_text_top_k_trainable(
                self.unfreeze_text_layers, attn_dropout=self.clip_dropout,
            )
        else:
            self.clip.set_text_trainable(True)
        if self.online_vision:
            try:
                self.clip.set_vision_top_k_trainable(
                    self.unfreeze_vision_layers,
                    grad_checkpoint=bool(grad_checkpoint),
                    attn_dropout=self.clip_dropout,
                )
            except TypeError:
                self.clip.set_vision_top_k_trainable(
                    self.unfreeze_vision_layers, grad_checkpoint=bool(grad_checkpoint),
                )

        if self.plain_composer:
            self.visual = None
            self.text_enc = None
            self.composer = PlainGlobalComposer(dim=CLIP_DIM, dropout=dropout, feat_noise=feat_noise)
        else:
            self.visual = DualGrainVisualEncoder(
                dim=CLIP_DIM, p_glob=4, q_patch=4, q_val=4, dropout=dropout,
                patch_drop=patch_drop, feat_noise=feat_noise,
            )
            self.text_enc = TextPrototypeEncoder(dim=CLIP_DIM, p_glob=4, q_word=8, dropout=dropout)
            self.composer = SymmetricComposerV21(
                dim=CLIP_DIM, num_proto=12, num_heads=8, dropout=dropout,
                tangent_edit=self.tangent_edit, free_skips=self.free_skips,
                add_erase=self.add_erase, norm_proto_pool=self.norm_proto_pool,
            )

        # Offline DINOv3 caches have no online crop augmentation, so always keep spherical jitter
        # (>= 0.30) and strong dropout (>= 0.5) on Space 2 to prevent Ep 3-4 memorization.
        dino_noise = max(0.30, float(feat_noise))
        dino_drop = max(0.50, float(dropout))
        self.dino_head = (
            ComplementDinoSpaceHead(
                dim=CLIP_DIM, dropout=dino_drop, beta_max=dino_alpha_max, feat_noise=dino_noise,
            )
            if raw_flags["dino_comp"] else None
        )
        self.hub_scorer = (
            StaticHubScorer(dim=CLIP_DIM, gamma_max=hub_gamma_max, dropout=dropout)
            if (use_pperp or use_zca) else None
        )

        # Calm retrieval temperature matching ConText-CIR (1/0.07 ~= 14.3) and Run 1 (72.18),
        # clamped in [8.0, 18.0] so logits stay expressive without softmax saturation.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(8.0, 18.0)

    def parameter_groups(self, text_lr, head_lr, weight_decay, vision_lr=1e-5, llrd=1.0):
        """Clean param groups: unified LLRD on CLIP text & vision, head, and scales (wd=0)."""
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
        scale_params = [self.logit_scale]
        if self.dino_head is not None:
            scale_params.append(self.dino_head.dino_scale)
        scale_ids = {id(p) for p in scale_params}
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
        # Keep text tower at uniform text_lr (applying 0.90**23 LLRD across 24 text layers
        # shrinks bottom text LR by 11x and underfits by -1.65 pp); apply LLRD to vision only.
        _append_tower_groups(groups, text_named, text_lr, 0, "clip_text")
        _append_tower_groups(
            groups, vision_named, vision_lr, int(getattr(self.clip, "vision_num_layers", 0)), "clip_vision",
        )
        groups.extend([
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
            {"params": scale_params, "lr": head_lr, "weight_decay": 0.0, "name": "logit_scale"},
        ])
        return groups

    def encode_gallery_batch(self, clip_global=None, clip_patch=None, clip_value=None,
                             dino_cls=None, dino_modes=None, pixel_values=None):
        if pixel_values is not None:
            clip_global, clip_patch, clip_value = self.clip.encode_images_online(pixel_values)
        if self.plain_composer:
            v_c, slots = self.composer.encode_gallery(clip_global)
        else:
            f_vis, g = self.visual(clip_global, clip_patch, clip_value, return_spatial=False)
            v_c, slots = self.composer.encode_gallery(f_vis, g)
        if self.dino_head is not None:
            if dino_cls is None or dino_modes is None:
                raise ValueError("dino_comp requires dino_cls and dino_modes for gallery encoding.")
            v_d = self.dino_head.encode_gallery(dino_modes, dino_cls)
            return (v_c, v_d), slots
        return v_c, slots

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
        else:
            f_ref, g, spatial_256, patch_mask = self.visual(
                ref_global, ref_patch, ref_value, return_spatial=True,
            )
            f_mod = self.text_enc(text_eos, text_words, text_mask)
            q_c, _, _ = self.composer.compose_query(
                f_ref, g, spatial_256, patch_mask, f_mod, text_words, text_mask, text_eos,
            )

        aux = {}
        if self.dino_head is not None:
            if ref_clip_modes is None or ref_dino_modes is None or ref_dino_cls is None:
                raise ValueError("dino_comp requires ref_clip_modes, ref_dino_modes, and ref_dino_cls.")
            aux["q_d"] = self.dino_head.encode_query(
                ref_clip_modes, ref_dino_modes, ref_dino_cls, text_words, text_mask, text_eos,
            )
            aux["beta"] = self.dino_head.beta(text_eos)
        need_edit = (
            bool(self.flags.get("edit_subspace", False))
            if return_edit_dir is None else bool(return_edit_dir)
        )
        need_vref = bool(self.hub_scorer is not None or need_edit)
        if need_vref:
            if self.plain_composer:
                v_ref, _ = self.composer.encode_gallery(ref_global)
            else:
                v_ref, _ = self.composer.encode_gallery(f_ref, g)
            aux["v_ref"] = F.normalize(v_ref, dim=-1)
        if self.hub_scorer is not None:
            gate_in = text_eos.detach() if self.flags.get("zca_ssl", False) else text_eos
            aux["gamma"] = self.hub_scorer.gamma(gate_in)
        if need_edit:
            r_eff = self.edit_rank if edit_rank is None else int(edit_rank)
            aux["edit_dir"] = compute_instruction_edit_direction(
                q_c, aux["v_ref"], text_words, text_mask, text_eos, max_rank=r_eff,
            )
        return q_c, (aux if aux else None)

    def score_queries(self, q_vec, gal_vec, aux=None, ref_hub=None, gal_hub=None,
                      ref_rows=None, gal_rows=None, gal_dino=None,
                      twin_anneal_k=None, qb_bias=None, qb_beta=0.0,
                      ref_zca=None, gal_zca=None, edit_alpha=None, disable_ssl_score=False):
        """PPDS-CIR / Dual-Space score: C + gamma*(1 - pi^k)*S_P^{ZCA} + alpha_E*pi*S_E^{B(T)}."""
        sim = q_vec.float() @ gal_vec.float().t()
        if qb_bias is not None and float(qb_beta) > 0.0:
            sim = sim - float(qb_beta) * qb_bias.float().to(sim.device).unsqueeze(0)

        self_mask = None
        if ref_rows is not None and gal_rows is not None:
            r_t = torch.as_tensor(ref_rows, device=sim.device).unsqueeze(1)
            g_t = torch.as_tensor(gal_rows, device=sim.device).unsqueeze(0)
            self_mask = (r_t == g_t)

        if self.dino_head is not None:
            if aux is None or "q_d" not in aux or "beta" not in aux or gal_dino is None:
                raise ValueError("dino_comp requires aux['q_d'], aux['beta'], and gal_dino for scoring.")
            s_dino = aux["q_d"].float() @ gal_dino.float().t()
            if self_mask is not None:
                s_dino = s_dino.masked_fill(self_mask, 0.0)
            sim = sim + aux["beta"].float() * s_dino

        k_eff = self.twin_anneal_k if twin_anneal_k is None else float(twin_anneal_k)
        ea_eff = self.edit_alpha if edit_alpha is None else float(edit_alpha)
        need_prox = ((self.hub_scorer is not None and not disable_ssl_score and k_eff > 0.0) or (ea_eff > 0.0))
        prox = None
        if need_prox:
            if aux is None or "v_ref" not in aux:
                raise ValueError("Proximity partitioning requires aux['v_ref'] from encode_query_batch.")
            prox = (aux["v_ref"].float() @ gal_vec.float().t()).clamp(0.0, 1.0)

        if self.hub_scorer is not None and not disable_ssl_score:
            if self.flags.get("zca_ssl", False):
                if aux is None or "gamma" not in aux or ref_zca is None or gal_zca is None:
                    raise ValueError("zca_ssl scoring requires aux['gamma'], ref_zca, and gal_zca.")
                s_p = ref_zca.float() @ gal_zca.float().t()
            else:
                if aux is None or "gamma" not in aux or ref_hub is None or gal_hub is None:
                    raise ValueError("pperp scoring requires aux['gamma'], ref_hub, and gal_hub.")
                s_p = orthogonal_complement_cosine(ref_hub, gal_hub)
            if k_eff > 0.0:
                s_p = (1.0 - prox.pow(k_eff)) * s_p
            if self_mask is not None:
                s_p = s_p.masked_fill(self_mask, 0.0)
            sim = sim + aux["gamma"].float() * s_p

        if ea_eff > 0.0:
            if aux is None or "edit_dir" not in aux or "v_ref" not in aux:
                raise ValueError("Instruction-subspace edit verification requires aux['edit_dir'] and aux['v_ref'].")
            d_t = aux["edit_dir"].float()
            s_e = (d_t @ gal_vec.float().t()) - (d_t * aux["v_ref"].float()).sum(dim=-1, keepdim=True)
            if self_mask is not None:
                s_e = s_e.masked_fill(self_mask, 0.0)
            sim = sim + ea_eff * prox * s_e
        return sim

    def _soft_kl_loss(self, q_vec, v_tgt, tgt_proto, tgt_dino_cls):
        """Target-to-query soft relational distillation (CLIP multi-prototype or Dual-Space)."""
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
        """Training forward pass with bidirectional [targets|refs] InfoNCE + decoupled Space-2."""
        if "ref_pixel" in batch:
            device = batch["ref_pixel"].device
            b = batch["ref_pixel"].shape[0]
            # Single concatenated ViT-H forward pass maximizes GPU throughput & is DDP-checkpoint safe.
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
        # Exclude any reference column that happens to equal row i's true target (false negative).
        dup_r = (tgt_rows.unsqueeze(1) == ref_rows.unsqueeze(0))
        valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
        valid_t2q = ~dup_t.t()

        text_words, text_mask, text_eos = self.clip.encode_text(batch["captions"], device)

        if self.plain_composer:
            q_c, fused_proto, q_skip = self.composer.compose_query(ref_global, text_eos)
            v_tgt, tgt_proto = self.composer.encode_gallery(tgt_global)
            v_ref, _ = self.composer.encode_gallery(ref_global)
        else:
            f_ref, r_g, r_sp256, r_pmask = self.visual(
                ref_global, ref_patch, ref_value, return_spatial=True,
            )
            f_tgt, t_g = self.visual(
                tgt_global, tgt_patch, tgt_value, return_spatial=False,
            )
            f_mod = self.text_enc(text_eos, text_words, text_mask)

            q_c, fused_proto, q_skip = self.composer.compose_query(
                f_ref, r_g, r_sp256, r_pmask, f_mod, text_words, text_mask, text_eos,
            )
            v_tgt, tgt_proto = self.composer.encode_gallery(f_tgt, t_g)
            v_ref, _ = self.composer.encode_gallery(f_ref, r_g)

        sim_clip_qt = q_c.float() @ v_tgt.float().t()  # [B, B]
        sim_clip_qr = q_c.float() @ v_ref.float().t()  # [B, B] — all B batch refs as hard negatives
        if self.ref_margin != 0.0:
            sim_clip_qr = sim_clip_qr + torch.diag(torch.full((b,), self.ref_margin, device=device))

        # Space 1 (CLIP): bidirectional [targets | refs] InfoNCE (or standard one-way q->t for ablation).
        scale = self.scale.float()
        if self.one_way_nce:
            loss_nce = masked_smooth_ce(
                sim_clip_qt * scale, labels, ~dup_t, self.label_smoothing,
            )
        else:
            loss_q2t = masked_smooth_ce(
                torch.cat([sim_clip_qt, sim_clip_qr], dim=1) * scale,
                labels, valid_q2t, self.label_smoothing,
            )
            loss_t2q = masked_smooth_ce(
                sim_clip_qt.t() * scale, labels, valid_t2q, self.label_smoothing,
            )
            loss_nce = 0.5 * (loss_q2t + loss_t2q)
        if self.kl_weight > 0.0:
            loss_kl = self._soft_kl_loss(q_c, v_tgt, tgt_proto, batch.get("tgt_dino_cls"))
        else:
            loss_kl = torch.zeros((), device=device)

        # Space 2 (DINOv3): decoupled bidirectional [targets | refs] InfoNCE with strong offline reg.
        beta_mean, loss_dino_val = 0.0, 0.0
        loss_dino = torch.zeros((), device=device)
        s_dino_qt = None
        beta = None
        if self.dino_head is not None:
            q_d = self.dino_head.encode_query(
                batch["ref_clip_modes"], batch["ref_dino_modes"], batch["ref_dino_cls"],
                text_words, text_mask, text_eos,
            )
            v_dt = self.dino_head.encode_gallery(batch["tgt_dino_modes"], batch["tgt_dino_cls"])
            v_dr = self.dino_head.encode_gallery(batch["ref_dino_modes"], batch["ref_dino_cls"])
            beta = self.dino_head.beta(text_eos).float()  # [B, 1]
            beta_mean = float(beta.detach().mean().item())

            s_dino_qt = q_d.float() @ v_dt.float().t()
            s_dino_qr = q_d.float() @ v_dr.float().t()
            d_scale = self.dino_head.scale.float()
            loss_dino_q2t = masked_smooth_ce(
                torch.cat([s_dino_qt, s_dino_qr], dim=1) * d_scale,
                labels, valid_q2t, self.label_smoothing,
            )
            loss_dino_t2q = masked_smooth_ce(
                s_dino_qt.t() * d_scale, labels, valid_t2q, self.label_smoothing,
            )
            loss_dino = 0.5 * (loss_dino_q2t + loss_dino_t2q)
            loss_dino_val = float(loss_dino.detach().item())

        # Stop-gradient decoupled gate loss: trains ONLY beta_gate & gamma_gate on candidate
        # targets without leaking gradients back into CLIP or DINOv3 encoders.
        gamma_mean = 0.0
        loss_gate = torch.zeros((), device=device)
        if self.dino_head is not None or self.hub_scorer is not None:
            fused_qt = sim_clip_qt.detach()
            if s_dino_qt is not None:
                fused_qt = fused_qt + beta * s_dino_qt.detach()
            if self.hub_scorer is not None:
                if self.flags.get("zca_ssl", False):
                    # Strict gradient isolation from CLIP text tower (text_eos.detach()).
                    gamma = self.hub_scorer.gamma(text_eos.detach()).float()  # [B, 1]
                    gamma_mean = float(gamma.detach().mean().item())
                    # Keep un-annealed, off-diagonal unmasked ZCA-SSL inside training loss_gate
                    # (matching V3.1's unmasked s_perp_qt) so in-batch unedited twins where
                    # ref_i == tgt_j (5.7% of CIRR top-8 vs 1.7% of FIQ) act as an automatic
                    # cross-domain brake preventing gamma saturation on CIRR.
                    s_p_qt = batch["ref_dino_zca"].float() @ batch["tgt_dino_zca"].float().t()
                    diag_same = (ref_rows == tgt_rows)
                    if diag_same.any():
                        s_p_qt = s_p_qt.masked_fill(torch.diag(diag_same), 0.0)
                    fused_qt = fused_qt + gamma * s_p_qt
                else:
                    gamma = self.hub_scorer.gamma(text_eos).float()  # [B, 1]
                    gamma_mean = float(gamma.detach().mean().item())
                    # Legacy V2.2/V3.1 W_perp path (preserved for exact checkpoint reproducibility).
                    s_perp_qt = orthogonal_complement_cosine(batch["ref_hub"], batch["tgt_hub"])
                    fused_qt = fused_qt + gamma * s_perp_qt
            if self.gate_topk > 0 and b > 1:
                # Hard-Boundary Gate Calibration: train gates strictly on each query's positive
                # target plus its top-K hardest CLIP confusers so easy random negatives never
                # over-saturate gamma on open-domain scenes (CIRR) while preserving FIQ gains.
                neg_clip = sim_clip_qt.detach().masked_fill(eye | dup_t, float("-inf"))
                k_sel = min(self.gate_topk, b - 1)
                top_idx = torch.topk(neg_clip, k_sel, dim=-1).indices
                sel = torch.cat([labels.unsqueeze(1), top_idx], dim=1)
                valid_sel = torch.cat([
                    torch.ones((b, 1), dtype=torch.bool, device=device),
                    torch.isfinite(neg_clip.gather(1, top_idx)),
                ], dim=1)
                loss_gate = masked_smooth_ce(
                    fused_qt.gather(1, sel) * scale.detach(),
                    torch.zeros(b, dtype=torch.long, device=device),
                    valid_sel,
                    self.label_smoothing,
                )
            else:
                if self.one_way_nce:
                    loss_gate = masked_smooth_ce(
                        fused_qt * scale.detach(), labels, ~dup_t, self.label_smoothing,
                    )
                else:
                    # Never add s_dino or P_perp to reference columns.
                    loss_gate = masked_smooth_ce(
                        torch.cat([fused_qt, sim_clip_qr.detach()], dim=1) * scale.detach(),
                        labels, valid_q2t, self.label_smoothing,
                    )

        # Pretrained Matching Relation Constraint (SPARC-inspired, zero extra ViT forward):
        # preserves pretrained 32B-CLIP pairwise visual topology across all 2B images in the batch
        # so unfrozen top-K ViT blocks cannot distort the manifold to memorize small CIR datasets.
        loss_mrc = torch.zeros((), device=device)
        if self.mrc_weight > 0.0:
            ref_a = batch.get("ref_anchor", ref_global.detach())
            tgt_a = batch.get("tgt_anchor", tgt_global.detach())
            v_all = torch.cat([v_ref.float(), v_tgt.float()], dim=0)
            a_all = F.normalize(torch.cat([ref_a.float(), tgt_a.float()], dim=0), dim=-1)
            rows_all = torch.cat([ref_rows, tgt_rows], dim=0)
            same_img = rows_all.unsqueeze(1) == rows_all.unsqueeze(0)
            valid_rows = (~same_img).any(dim=-1)
            if valid_rows.any():
                sim_on = ((v_all @ v_all.t()) / self.kl_temp).masked_fill(same_img, float("-inf"))
                sim_an = ((a_all @ a_all.t()) / self.kl_temp).masked_fill(same_img, float("-inf"))
                valid_elem = ~same_img[valid_rows]
                log_p = F.log_softmax(sim_on[valid_rows], dim=-1).masked_fill(~valid_elem, 0.0)
                p_an = F.softmax(sim_an[valid_rows].detach(), dim=-1).masked_fill(~valid_elem, 0.0)
                log_an = p_an.clamp_min(1e-12).log()
                loss_mrc = (p_an * (log_an - log_p)).masked_fill(~valid_elem, 0.0).sum(dim=-1).mean()

        # V3.0 Pillar 1: 12-slot prototype decorrelation loss + online effective rank monitor.
        if fused_proto.shape[1] > 1:
            l_oq, rank_q = slot_decorrelation_loss(fused_proto, margin=self.slot_ortho_margin)
            if self.slot_ortho_weight > 0.0:
                l_ot, _ = slot_decorrelation_loss(tgt_proto, margin=self.slot_ortho_margin)
                loss_ortho = 0.5 * (l_oq + l_ot)
            else:
                loss_ortho = torch.zeros((), device=device)
        else:
            rank_q = 1.0
            loss_ortho = torch.zeros((), device=device)

        total = (
            loss_nce
            + self.kl_weight * loss_kl
            + self.dino_aux_weight * loss_dino
            + 0.5 * loss_gate
            + self.mrc_weight * loss_mrc
            + self.slot_ortho_weight * loss_ortho
        )

        with torch.no_grad():
            gal_clip_cos = float((v_tgt.float() * tgt_global.detach().float()).sum(dim=-1).mean().item())

        metrics = {
            "total": float(total.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "kl": float(loss_kl.detach().item()),
            "mrc": float(loss_mrc.detach().item()),
            "ortho": float(loss_ortho.detach().item()),
            "slot_rank": rank_q,
            "phi": loss_dino_val,
            "scale": float(self.scale.detach().item()),
            "gal_cos": gal_clip_cos,
            "dino_alpha": beta_mean,
            "hub_gamma": gamma_mean,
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
            raise ValueError(f"Unexpected keys in V2.1 checkpoint: {unexpected[:5]}")
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(f"Missing trainable keys in V2.1 checkpoint: {missing_trainable[:5]}")
