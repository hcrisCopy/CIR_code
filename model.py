"""Single-Tower Pre-Pooling Local Basis & Bidirectional Gibbs CIR Model.

Unifies Composed Image Retrieval on a single CLIP-ViT-H/14 backbone (zero external visual
models, zero reranking, static single-vector offline gallery) with two tightly coupled
mechanisms targeting local-neighborhood conditional ambiguity:

  1. Pre-Pooling Local Basis Transport (`local_basis=True`):
     * PrePoolingBasisEncoder extracts U=12 unit-sphere local bases from pre-pooling
       [global; cpatch; cvalue] tokens; regularized by slot decorrelation potential L_dec.
     * TextBasisEncoder maps edit EOS + per-word tokens to U=12 aligned text bases.
     * ConditionalBasisComposer performs word-level cross-attention, 256-patch spatial
       re-grounding, symmetric basis aggregation with unit-sphere pooled normalization,
       and decoupled adaptive query/gallery residual anchors (no Add-and-Erase gates).

  2. Local-Neighborhood Symmetric Gibbs Energy (`bi_gibbs=True`):
     * Symmetric bidirectional [targets | refs] Gibbs contrastive energy L_BiGibbs on
       spherical Voronoi visual-neighborhood batches + target-basis local relational KL L_rel.
     * Paired with Step-Metric Local-Neighborhood Minimax in `train.py` and exact
       zero-free-parameter dual log-partition scoring (beta=0.5, tau=tau_train) in `eval.py`.

Four clean 2x2 ablation variants (`VARIANTS`):
  * plain      : Global [CLS]+[EOS] MLP + one-way random-batch InfoNCE (baseline).
  * local_only : + Innovation 1 (Pre-Pooling Local Basis Transport).
  * gibbs_only : + Innovation 2 (Local-Neighborhood Bidirectional Gibbs Framework).
  * ours       : Innovation 1 + Innovation 2 (full method).
"""

from collections import OrderedDict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from spec import CLIP_DIM, CLIP_TOKENS


VARIANTS = {
    "plain": dict(local_basis=False, bi_gibbs=False),
    "local_only": dict(local_basis=True, bi_gibbs=False),
    "gibbs_only": dict(local_basis=False, bi_gibbs=True),
    "ours": dict(local_basis=True, bi_gibbs=True),
}


def slot_decorrelation_loss(bases, margin=0.30):
    """Off-diagonal Gram-matrix repulsion potential + Shannon effective rank monitor."""
    with torch.amp.autocast("cuda", enabled=False):
        u = F.normalize(bases.float(), dim=-1, eps=1e-6)  # [B, U, D]
        gram = torch.bmm(u, u.transpose(1, 2))            # [B, U, U]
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
    """Cross-entropy excluding invalid duplicate columns from both softmax and smoothing."""
    masked = logits.masked_fill(~valid_mask, float("-inf"))
    log_probs = F.log_softmax(masked, dim=-1)
    nll = -log_probs[torch.arange(logits.shape[0], device=logits.device), labels]
    if label_smoothing > 0.0:
        valid_count = valid_mask.float().sum(dim=-1).clamp_min(1.0)
        smooth = -(log_probs.masked_fill(~valid_mask, 0.0)).sum(dim=-1) / valid_count
        return ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()
    return nll.mean()


class BasisAttentionPool(nn.Module):
    """Multi-basis attentive pooling over token sequences with LayerNorm, dropout, and masking."""

    def __init__(self, dim, num_bases, dropout=0.45):
        super().__init__()
        hidden = dim // 2
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_bases, bias=False)

    def forward(self, x, valid_mask=None):
        h = self.drop(torch.tanh(self.fc1(self.norm(x))))
        logits = self.fc2(h).transpose(1, 2)  # [B, M, L]
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        weights = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        return torch.bmm(weights, x)


class PrePoolingBasisEncoder(nn.Module):
    """Extracts U=12 multi-grain visual bases from pre-pooling [global; cpatch; cvalue]."""

    def __init__(self, dim=CLIP_DIM, n_glob=4, n_patch=4, n_val=4,
                 dropout=0.45, patch_drop=0.20):
        super().__init__()
        self.dim = dim
        self.n_glob = n_glob
        self.n_patch = n_patch
        self.n_val = n_val
        self.num_bases = n_glob + n_patch + n_val
        self.patch_drop = float(patch_drop)

        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, n_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        self.patch_norm = nn.LayerNorm(dim)
        self.patch_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.patch_proj[-1].weight)
        nn.init.zeros_(self.patch_proj[-1].bias)
        self.patch_pool = BasisAttentionPool(dim, n_patch, dropout=dropout)

        self.val_norm = nn.LayerNorm(dim)
        self.val_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.val_proj[-1].weight)
        nn.init.zeros_(self.val_proj[-1].bias)
        self.val_pool = BasisAttentionPool(dim, n_val, dropout=dropout)

        self.val_mix_logit = nn.Parameter(torch.tensor(0.0))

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
        keep_mask = self._patch_keep_mask(b, n_tok, clip_patch.device)
        pool_mask = keep_mask if (self.training and self.patch_drop > 0.0) else None

        g_delta = self.glob_views(self.glob_norm(clip_global)).view(b, self.n_glob, self.dim)
        f_glob = F.normalize(clip_global.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        p_in = F.normalize(
            clip_patch + 0.25 * torch.tanh(self.patch_proj(self.patch_norm(clip_patch))), dim=-1
        )
        f_patch = F.normalize(self.patch_pool(p_in, valid_mask=pool_mask), dim=-1)

        v_in = F.normalize(
            clip_value + 0.25 * torch.tanh(self.val_proj(self.val_norm(clip_value))), dim=-1
        )
        f_val = F.normalize(self.val_pool(v_in, valid_mask=pool_mask), dim=-1)

        f_vis = torch.cat([f_glob, f_patch, f_val], dim=1)  # [B, 12, D]
        if not return_spatial:
            return f_vis, clip_global

        mix = torch.sigmoid(self.val_mix_logit).to(p_in.dtype)
        spatial_256 = F.normalize((1.0 - mix) * p_in + mix * v_in, dim=-1)
        return f_vis, clip_global, spatial_256, keep_mask


class TextBasisEncoder(nn.Module):
    """Encodes CLIP text EOS + word tokens into U=12 aligned text bases."""

    def __init__(self, dim=CLIP_DIM, n_glob=4, n_word=8, dropout=0.45):
        super().__init__()
        self.dim = dim
        self.n_glob = n_glob
        self.n_word = n_word
        self.num_bases = n_glob + n_word

        self.glob_norm = nn.LayerNorm(dim)
        self.glob_views = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, n_glob * dim),
        )
        nn.init.zeros_(self.glob_views[-1].weight)
        nn.init.zeros_(self.glob_views[-1].bias)

        self.word_norm = nn.LayerNorm(dim)
        self.word_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.word_proj[-1].weight)
        nn.init.zeros_(self.word_proj[-1].bias)
        self.word_pool = BasisAttentionPool(dim, n_word, dropout=dropout)

    def forward(self, text_eos, text_words, text_mask):
        b = text_eos.shape[0]
        g_delta = self.glob_views(self.glob_norm(text_eos)).view(b, self.n_glob, self.dim)
        f_glob = F.normalize(text_eos.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

        w_in = F.normalize(
            text_words + 0.25 * torch.tanh(self.word_proj(self.word_norm(text_words))), dim=-1
        )
        f_word = F.normalize(self.word_pool(w_in, valid_mask=text_mask), dim=-1)
        return torch.cat([f_glob, f_word], dim=1)


class SpatialPatchRegrounder(nn.Module):
    """Zero-initialized 256-patch Cross-Attention driven by edit-conditioned bases."""

    def __init__(self, dim=CLIP_DIM, num_heads=8, dropout=0.45):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, f_ref_ctx, f_mod, spatial_256, patch_mask):
        q = self.ln_q(f_ref_ctx + f_mod)
        kv = self.ln_kv(spatial_256 + self.pos_emb.to(spatial_256.dtype))
        ctx, _ = self.attn(q, kv, kv, key_padding_mask=~patch_mask, need_weights=False)
        return F.normalize(f_ref_ctx + self.drop(ctx), dim=-1)


class ConditionalBasisComposer(nn.Module):
    """Word-conditioned local basis composer with symmetric single-vector gallery encoding."""

    def __init__(self, dim=CLIP_DIM, num_bases=12, num_heads=8, dropout=0.45):
        super().__init__()
        self.dim = dim
        self.num_bases = num_bases

        self.word_q_norm = nn.LayerNorm(dim)
        self.word_kv_norm = nn.LayerNorm(dim)
        self.word_xattn = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        nn.init.zeros_(self.word_xattn.out_proj.weight)
        nn.init.zeros_(self.word_xattn.out_proj.bias)
        self.word_drop = nn.Dropout(dropout)

        self.spatial_reground = SpatialPatchRegrounder(dim=dim, num_heads=num_heads, dropout=dropout)

        self.agg_pool1 = BasisAttentionPool(dim, num_bases * 2, dropout=dropout)
        self.agg_drop = nn.Dropout(dropout)
        self.agg_pool2 = BasisAttentionPool(dim, num_bases, dropout=dropout)

        self.basis_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )

        # Decoupled spherical anchors: gallery starts at 1.20 in [0.2, 1.6], query in [0.0, 0.8].
        self.skip_gal_logit = nn.Parameter(torch.tensor(math.log(2.5)))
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

    def _interact(self, pair_tokens):
        h = torch.tanh(self.agg_pool1(pair_tokens))
        return self.agg_pool2(self.agg_drop(h))

    def compose_query(self, f_ref, ref_global, spatial_256, patch_mask,
                      f_mod, text_words, text_mask, text_eos):
        q_in = self.word_q_norm(f_ref)
        kv_in = self.word_kv_norm(text_words)
        ctx, _ = self.word_xattn(q_in, kv_in, kv_in, key_padding_mask=~text_mask, need_weights=False)
        f_ref_ctx = F.normalize(f_ref + self.word_drop(ctx), dim=-1)

        f_ref_ctx = self.spatial_reground(f_ref_ctx, f_mod, spatial_256, patch_mask)

        joint = self._interact(torch.cat([f_ref_ctx, f_mod], dim=1))
        w_r = self.basis_gate(torch.cat([joint, f_ref_ctx], dim=-1))
        w_m = self.basis_gate(torch.cat([joint, f_mod], dim=-1))
        fused_bases = w_r * f_ref_ctx + w_m * f_mod

        q_skip = 0.80 * torch.sigmoid(self.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)))
        pooled = F.normalize(fused_bases.mean(dim=1).float(), dim=-1, eps=1e-6).to(ref_global.dtype)
        vec = F.normalize(pooled + q_skip * ref_global, dim=-1)
        return vec, fused_bases, q_skip

    def encode_gallery(self, f_tgt, tgt_global):
        joint = self._interact(torch.cat([f_tgt, f_tgt], dim=1))
        w_t = self.basis_gate(torch.cat([joint, f_tgt], dim=-1))
        tgt_bases = w_t * f_tgt
        pooled = F.normalize(tgt_bases.mean(dim=1).float(), dim=-1, eps=1e-6).to(tgt_global.dtype)
        vec = F.normalize(pooled + self.skip_gal * tgt_global, dim=-1)
        return vec, tgt_bases


class PlainGlobalComposer(nn.Module):
    """Standard global [CLS]+[EOS] gated residual MLP combiner for baseline/ablation parity."""

    def __init__(self, dim=CLIP_DIM, dropout=0.45):
        super().__init__()
        self.dim = dim
        self.ref_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout)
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
        nn.init.zeros_(self.fuse_mlp[-1].weight)
        nn.init.zeros_(self.fuse_mlp[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def compose_query(self, ref_global, text_eos):
        h = torch.cat([self.ref_proj(ref_global), self.txt_proj(text_eos)], dim=-1)
        w = torch.softmax(self.gate(h).float(), dim=-1).to(ref_global.dtype)
        delta = self.fuse_mlp(h)
        vec = F.normalize(w[:, 0:1] * ref_global + w[:, 1:2] * text_eos + delta, dim=-1)
        return vec, vec.unsqueeze(1), w[:, 0:1]

    def encode_gallery(self, tgt_global):
        vec = F.normalize(tgt_global.float(), dim=-1).to(tgt_global.dtype)
        return vec, vec.unsqueeze(1)


class CIRModel(nn.Module):
    """Clean single-tower CIR model supporting 2x2 ablation across Innovation 1 and Innovation 2."""

    def __init__(
        self,
        clip_tower,
        variant="ours",
        unfreeze_vision_layers=16,
        grad_checkpoint=False,
        dropout=0.45,
        patch_drop=0.20,
        label_smoothing=0.05,
        rel_weight=1.0,
        rel_temp=0.1,
        decorr_weight=0.05,
        decorr_margin=0.30,
        use_ref_neg=None,
        use_reverse_contrast=None,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}.")
        self.variant = variant
        cfg = VARIANTS[variant]
        self.local_basis = bool(cfg["local_basis"])
        self.bi_gibbs = bool(cfg["bi_gibbs"])
        self.use_ref_neg = self.bi_gibbs if use_ref_neg is None else (self.bi_gibbs and bool(use_ref_neg))
        self.use_reverse_contrast = (
            self.bi_gibbs
            if use_reverse_contrast is None
            else (self.bi_gibbs and bool(use_reverse_contrast))
        )

        self.label_smoothing = float(label_smoothing)
        self.rel_weight = float(rel_weight) if self.bi_gibbs else 0.0
        self.rel_temp = float(rel_temp)
        self.decorr_weight = float(decorr_weight) if self.local_basis else 0.0
        self.decorr_margin = float(decorr_margin)

        self.clip = clip_tower
        self.clip.set_text_trainable(True)
        self.clip.set_vision_top_k_trainable(
            int(unfreeze_vision_layers), grad_checkpoint=bool(grad_checkpoint)
        )

        if self.local_basis:
            self.visual = PrePoolingBasisEncoder(
                dim=CLIP_DIM, n_glob=4, n_patch=4, n_val=4,
                dropout=dropout, patch_drop=patch_drop,
            )
            self.text_enc = TextBasisEncoder(dim=CLIP_DIM, n_glob=4, n_word=8, dropout=dropout)
            self.composer = ConditionalBasisComposer(
                dim=CLIP_DIM, num_bases=12, num_heads=8, dropout=dropout
            )
        else:
            self.visual = None
            self.text_enc = None
            self.composer = PlainGlobalComposer(dim=CLIP_DIM, dropout=dropout)

        # Calm temperature initialized at 14.0 and bounded in [8.0, 18.0].
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(8.0, 18.0)

    def parameter_groups(self, text_lr, vision_lr, head_lr, weight_decay, llrd=0.90):
        """Split text tower (uniform LR), vision tower (top-down LLRD), head, and scale."""
        text_named = self.clip.text_trainable_named_parameters()
        vision_named = self.clip.vision_trainable_named_parameters()
        backbone_ids = {id(p) for _, p in text_named} | {id(p) for _, p in vision_named}
        scale_ids = {id(self.logit_scale)}
        head_params = [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in backbone_ids and id(p) not in scale_ids
        ]

        groups = []
        if text_named:
            groups.append({
                "params": [p for _, p in text_named],
                "lr": text_lr,
                "weight_decay": weight_decay,
                "name": "clip_text",
            })

        total_vis = int(self.clip.vision_num_layers)
        decay = float(llrd)
        if vision_named:
            if decay >= 0.9999 or total_vis <= 0:
                groups.append({
                    "params": [p for _, p in vision_named],
                    "lr": vision_lr,
                    "weight_decay": weight_decay,
                    "name": "clip_vision",
                })
            else:
                buckets = OrderedDict()
                for name, param in vision_named:
                    depth = 0
                    marker = "encoder.layers."
                    if marker in name:
                        idx_str = name.split(marker, 1)[1].split(".", 1)[0]
                        if idx_str.isdigit():
                            depth = max(0, total_vis - 1 - int(idx_str))
                    elif "embeddings" in name or "pre_layrnorm" in name:
                        depth = total_vis
                    buckets.setdefault(depth, []).append(param)
                for depth, params in sorted(buckets.items()):
                    grp_name = "clip_vision" if depth == 0 else f"clip_vision_d{depth}"
                    groups.append({
                        "params": params,
                        "lr": vision_lr * (decay ** depth),
                        "weight_decay": weight_decay,
                        "name": grp_name,
                    })

        groups.extend([
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
            {"params": [self.logit_scale], "lr": head_lr, "weight_decay": 0.0, "name": "logit_scale"},
        ])
        return groups

    def encode_gallery_batch(self, pixel_values):
        clip_global, clip_patch, clip_value = self.clip.encode_images_online(
            pixel_values, need_tokens=self.local_basis
        )
        if not self.local_basis:
            vec, _ = self.composer.encode_gallery(clip_global)
            return vec
        f_vis, g = self.visual(clip_global, clip_patch, clip_value, return_spatial=False)
        vec, _ = self.composer.encode_gallery(f_vis, g)
        return vec

    def encode_query_batch(self, captions, ref_pixel):
        device = ref_pixel.device
        ref_global, ref_patch, ref_value = self.clip.encode_images_online(
            ref_pixel, need_tokens=self.local_basis
        )
        text_words, text_mask, text_eos = self.clip.encode_text(captions, device)
        if not self.local_basis:
            q_vec, _, _ = self.composer.compose_query(ref_global, text_eos)
            return q_vec
        f_ref, g, spatial_256, patch_mask = self.visual(
            ref_global, ref_patch, ref_value, return_spatial=True
        )
        f_mod = self.text_enc(text_eos, text_words, text_mask)
        q_vec, _, _ = self.composer.compose_query(
            f_ref, g, spatial_256, patch_mask, f_mod, text_words, text_mask, text_eos
        )
        return q_vec

    def _relational_kl(self, q_vec, v_tgt, tgt_bases):
        """Local target-target relational soft consistency loss (zero inference cost)."""
        basis_flat = F.normalize(F.normalize(tgt_bases.float(), dim=-1).flatten(1), dim=-1)
        sim_tt = basis_flat @ basis_flat.t()
        sim_qt = q_vec.float() @ v_tgt.float().t()
        log_p_qt = F.log_softmax(sim_qt / self.rel_temp, dim=-1)
        p_tt = F.softmax(sim_tt.detach() / self.rel_temp, dim=-1)
        return F.kl_div(log_p_qt, p_tt, reduction="batchmean")

    def forward(self, batch):
        """Return (total_loss, gibbs_loss, scalar_metrics) for standard or minimax updates."""
        device = batch["ref_pixel"].device
        b = batch["ref_pixel"].shape[0]
        all_g, all_p, all_v = self.clip.encode_images_online(
            torch.cat([batch["ref_pixel"], batch["tgt_pixel"]], dim=0),
            need_tokens=self.local_basis,
        )
        ref_global, tgt_global = all_g.chunk(2, dim=0)
        text_words, text_mask, text_eos = self.clip.encode_text(batch["captions"], device)

        if self.local_basis:
            ref_patch, tgt_patch = all_p.chunk(2, dim=0)
            ref_value, tgt_value = all_v.chunk(2, dim=0)
            f_ref, r_g, r_sp256, r_pmask = self.visual(
                ref_global, ref_patch, ref_value, return_spatial=True
            )
            f_tgt, t_g = self.visual(tgt_global, tgt_patch, tgt_value, return_spatial=False)
            f_mod = self.text_enc(text_eos, text_words, text_mask)
            q_vec, fused_bases, _ = self.composer.compose_query(
                f_ref, r_g, r_sp256, r_pmask, f_mod, text_words, text_mask, text_eos
            )
            v_tgt, tgt_bases = self.composer.encode_gallery(f_tgt, t_g)
            v_ref = self.composer.encode_gallery(f_ref, r_g)[0] if self.use_ref_neg else None
        else:
            q_vec, fused_bases, _ = self.composer.compose_query(ref_global, text_eos)
            v_tgt, tgt_bases = self.composer.encode_gallery(tgt_global)
            v_ref = self.composer.encode_gallery(ref_global)[0] if self.use_ref_neg else None

        labels = torch.arange(b, device=device)
        eye = torch.eye(b, dtype=torch.bool, device=device)
        tgt_rows = batch["tgt_row"]
        ref_rows = batch["ref_row"]
        dup_t = (tgt_rows.unsqueeze(1) == tgt_rows.unsqueeze(0)) & (~eye)
        dup_r = tgt_rows.unsqueeze(1) == ref_rows.unsqueeze(0)

        sim_qt = q_vec.float() @ v_tgt.float().t()
        scale = self.scale.float()

        if self.use_ref_neg:
            sim_qr = q_vec.float() @ v_ref.float().t()
            valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
            loss_q2t = masked_smooth_ce(
                torch.cat([sim_qt, sim_qr], dim=1) * scale,
                labels,
                valid_q2t,
                self.label_smoothing,
            )
        else:
            loss_q2t = masked_smooth_ce(
                sim_qt * scale, labels, ~dup_t, self.label_smoothing
            )

        if self.use_reverse_contrast:
            valid_t2q = ~dup_t.t()
            loss_t2q = masked_smooth_ce(
                sim_qt.t() * scale, labels, valid_t2q, self.label_smoothing
            )
            loss_gibbs = 0.5 * (loss_q2t + loss_t2q)
        else:
            loss_gibbs = loss_q2t

        if self.rel_weight > 0.0:
            loss_rel = self._relational_kl(q_vec, v_tgt, tgt_bases)
        else:
            loss_rel = torch.zeros((), device=device)

        if self.local_basis and fused_bases.shape[1] > 1:
            l_dq, eff_rank = slot_decorrelation_loss(fused_bases, margin=self.decorr_margin)
            if self.decorr_weight > 0.0:
                l_dt, _ = slot_decorrelation_loss(tgt_bases, margin=self.decorr_margin)
                loss_dec = 0.5 * (l_dq + l_dt)
            else:
                loss_dec = torch.zeros((), device=device)
        else:
            eff_rank = 1.0
            loss_dec = torch.zeros((), device=device)

        energy_loss = loss_gibbs + self.rel_weight * loss_rel
        total_loss = energy_loss + self.decorr_weight * loss_dec

        metrics = {
            "total": float(total_loss.detach().item()),
            "gibbs": float(loss_gibbs.detach().item()),
            "rel": float(loss_rel.detach().item()),
            "dec": float(loss_dec.detach().item()),
            "tau": float(scale.detach().item()),
            "srank": eff_rank,
        }
        return total_loss, energy_loss, metrics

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
            raise ValueError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(f"Missing trainable keys in checkpoint: {missing_trainable[:5]}")
