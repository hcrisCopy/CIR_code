"""Orthogonal-Plane Factorized Frame CIR (OPFC): Pure Single-Backbone Subspace Retrieval.

Unifies Composed Image Retrieval on a single CLIP-ViT-H/14 hypersphere (ZERO DINOv3, ZERO Pillar 2,
ZERO COMBINER SAA/UPC, ZERO Add-and-Erase) into two tightly coupled geometric components:

  1. Subspace-Factorized Orthogonal-Plane Composition (IncoherentVisualFrame + OrthogonalPlaneComposer):
     * Visual Carrier Frame: U=12 orthonormal-initialized frame queries attend over the unified
       visual carrier bank X_V = [global CLS; post-FFN patches; pre-FFN attention values] without
       scrambling value projections at step 0, regularized by Welch-margin incoherence L_frame(F).
     * Cross-Modal Subspace Composition: the U-frame undergoes word-level cross-attention followed
       by edit-conditioned 256-patch spatial re-grounding, then explicitly decomposes the query on
       P(r, T) (+) P_perp(r, T) where P(r, T) = span(v_r, e_T):
           q = Normalize( q_hat_par + q_perp ),
           q_hat_par = Normalize((1 - w_T) * v_r + w_T * e_T) in P(r, T),
           q_perp    = Pi_{P_perp} Delta_perp(F_hat_r)        in P_perp(r, T),
       with optional smooth spectral norm cap / L2 shrinkage on the (d-2)-D off-plane residual.

  2. Local-Manifold Symmetric Bidirectional Gibbs Energy & Exact Dual-Partition Retrieval:
     * Trained on Voronoi visual-neighborhood batches with symmetric bidirectional [targets|refs]
       Gibbs contrastive loss L_Bi-Gibbs (optionally with 1x-cost closed-form Orthogonal-Complement
       Worst-Case Perturbation OCWP inside P_perp), coupled with target-frame Frobenius isometry
       L_iso and Welch-margin frame incoherence L_frame.
     * Inference restores the exact zero-free-parameter symmetric Gibbs log-posterior at
       tau = tau_train, beta = 0.50:
           s*(q, v_j) = q^T v_j - (1 / (2 * tau_train)) * log E_{q'}[exp(tau_train * q'^T v_j)].
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v21 import masked_smooth_ce, slot_decorrelation_loss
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
}


def orthonormal_plane_basis(a1, a2, eps=1e-6):
    """Gram-Schmidt orthonormal basis (u1, u2) spanning the 2D semantic plane P = span(a1, a2)."""
    u1 = F.normalize(a1.float(), dim=-1, eps=eps)
    v2 = a2.float() - (a2.float() * u1).sum(dim=-1, keepdim=True) * u1
    v2_norm = v2.norm(dim=-1, keepdim=True)
    u2 = torch.where(v2_norm > 1e-5, v2 / v2_norm.clamp_min(eps), torch.zeros_like(v2))
    return u1, u2


def project_orthogonal_complement(x, u1, u2):
    """Project vector x onto P_perp = span(u1, u2)^perp using detached orthonormal basis (u1, u2)."""
    xf = x.float()
    c1 = (xf * u1).sum(dim=-1, keepdim=True)
    c2 = (xf * u2).sum(dim=-1, keepdim=True)
    return xf - c1 * u1 - c2 * u2


class IncoherentVisualFrame(nn.Module):
    """Geometry-preserving U-frame readout over unified visual carriers [CLS; cpatch; cvalue].

    Unlike COMBINER's multi-branch SAA stack, a single multi-head attention routing layer reads
    directly from unscrambled CLIP carrier values so every frame vector starts strictly on the
    pretrained CLIP hypersphere at step 0, while carrier/spatial embeddings guide routing keys.
    """

    def __init__(self, dim=CLIP_DIM, num_frames=12, num_heads=8, dropout=0.5,
                 patch_drop=0.4, feat_noise=0.25):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = int(dim)
        self.num_frames = int(num_frames)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.patch_drop = float(patch_drop)
        self.feat_noise = float(feat_noise)

        # Mild zero-init residual adapters keep patch/value carriers anchored to CLIP geometry.
        self.patch_norm = nn.LayerNorm(dim)
        self.patch_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.patch_proj[-1].weight)
        nn.init.zeros_(self.patch_proj[-1].bias)

        self.val_norm = nn.LayerNorm(dim)
        self.val_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        nn.init.zeros_(self.val_proj[-1].weight)
        nn.init.zeros_(self.val_proj[-1].bias)

        # Learnable carrier blend for query-side 256-token spatial re-grounding.
        self.val_mix_logit = nn.Parameter(torch.tensor(0.0))

        # Orthonormal-initialized frame queries + key-only carrier & spatial embeddings.
        q_init = torch.empty(num_frames, dim)
        nn.init.orthogonal_(q_init)
        self.frame_queries = nn.Parameter(q_init.unsqueeze(0))  # [1, U, D]
        self.carrier_emb = nn.Parameter(torch.zeros(3, dim))    # 0=CLS, 1=cpatch, 2=cvalue
        self.pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))

        self.q_norm = nn.LayerNorm(dim)
        self.k_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        # Zero-init frame refinement preserves step-0 convex-combination CLIP geometry.
        self.frame_refine = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.frame_refine[-1].weight)
        nn.init.zeros_(self.frame_refine[-1].bias)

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
        b, n_tok, d = clip_patch.shape
        g = self._jitter(clip_global)
        p = self._jitter(clip_patch)
        v = self._jitter(clip_value)
        keep_mask = self._patch_keep_mask(b, n_tok, p.device)

        p_in = F.normalize(p + 0.25 * torch.tanh(self.patch_proj(self.patch_norm(p))), dim=-1)
        v_in = F.normalize(v + 0.25 * torch.tanh(self.val_proj(self.val_norm(v))), dim=-1)

        # Unified carrier bank X_V = [CLS; cpatch; cvalue] of shape [B, 1 + 2N, D].
        x_val = torch.cat([g.unsqueeze(1), p_in, v_in], dim=1)
        c0 = self.carrier_emb[0].to(x_val.dtype).view(1, 1, d)
        c1 = self.carrier_emb[1].to(x_val.dtype).view(1, 1, d)
        c2 = self.carrier_emb[2].to(x_val.dtype).view(1, 1, d)
        pos = self.pos_emb[:, :n_tok, :].to(x_val.dtype)
        x_key = torch.cat([
            g.unsqueeze(1) + c0,
            p_in + c1 + pos,
            v_in + c2 + pos,
        ], dim=1)

        # Multi-head routing weights averaged across heads; values remain unscrambled CLIP carriers.
        q = self.q_proj(self.q_norm(self.frame_queries.to(x_val.dtype))).expand(b, -1, -1)
        k = self.k_proj(self.k_norm(x_key))
        qh = q.view(b, self.num_frames, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, U, dh]
        kh = k.view(b, 1 + 2 * n_tok, self.num_heads, self.head_dim).transpose(1, 2)    # [B, H, L, dh]
        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) / math.sqrt(self.head_dim)

        if self.training and self.patch_drop > 0.0:
            cls_keep = torch.ones((b, 1), dtype=torch.bool, device=p.device)
            full_keep = torch.cat([cls_keep, keep_mask, keep_mask], dim=1)  # [B, 1 + 2N]
            logits = logits.masked_fill(~full_keep[:, None, None, :], -1e4)

        attn = torch.softmax(logits, dim=-1).mean(dim=1)  # [B, U, 1 + 2N]
        attn = self.attn_drop(attn).to(x_val.dtype)
        f_raw = torch.bmm(attn, x_val)  # [B, U, D]
        f_vis = F.normalize(f_raw + 0.25 * torch.tanh(self.frame_refine(f_raw)), dim=-1)

        if not return_spatial:
            return f_vis, g

        mix = torch.sigmoid(self.val_mix_logit).to(p.dtype)
        spatial_256 = F.normalize((1.0 - mix) * p_in + mix * v_in, dim=-1)
        return f_vis, g, spatial_256, keep_mask


class OrthogonalPlaneComposer(nn.Module):
    """Cross-modal frame modulation + explicit P(r, T) (+) P_perp(r, T) subspace composition head."""

    def __init__(self, dim=CLIP_DIM, num_heads=8, dropout=0.5, off_plane_cap=0.0):
        super().__init__()
        self.dim = int(dim)
        self.off_plane_cap = float(off_plane_cap)

        # Gallery side: ultra-light zero-init residual around pretrained CLIP global vector.
        self.gal_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, dim),
        )
        nn.init.zeros_(self.gal_proj[-1].weight)
        nn.init.zeros_(self.gal_proj[-1].bias)
        self.gal_alpha_logit = nn.Parameter(torch.tensor(-1.0))

        # Query Step 1: Visual U-frame cross-attends to modification text tokens.
        self.txt_q_norm = nn.LayerNorm(dim)
        self.txt_kv_norm = nn.LayerNorm(dim)
        self.txt_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.txt_attn.out_proj.weight)
        nn.init.zeros_(self.txt_attn.out_proj.bias)
        self.txt_drop = nn.Dropout(dropout)

        # Query Step 2: Text-conditioned U-frame re-grounds over all 256 fused spatial tokens.
        self.sp_q_norm = nn.LayerNorm(dim)
        self.sp_kv_norm = nn.LayerNorm(dim)
        self.sp_pos_emb = nn.Parameter(torch.zeros(1, CLIP_TOKENS, dim))
        self.sp_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.sp_attn.out_proj.weight)
        nn.init.zeros_(self.sp_attn.out_proj.bias)
        self.sp_drop = nn.Dropout(dropout)

        # Query Step 3: Edit-conditioned slot selection over the U grounded frame vectors.
        self.slot_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.slot_gate[-1].weight)
        nn.init.zeros_(self.slot_gate[-1].bias)

        # Query Step 4a: In-plane coordinate gate w_T in (0, 1) spanning P(r, T) = span(v_r, e_T).
        self.plane_gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )
        nn.init.zeros_(self.plane_gate[-1].weight)
        nn.init.zeros_(self.plane_gate[-1].bias)  # step-0: w_T = 0.5 -> Normalize(0.5*v_r + 0.5*e_T)

        # Query Step 4b: Orthogonal-complement residual Delta_perp projected strictly onto P_perp(r, T).
        self.perp_mlp = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.perp_mlp[-1].weight)
        nn.init.zeros_(self.perp_mlp[-1].bias)
        self.perp_res_scale = nn.Parameter(torch.tensor(0.05))

    @property
    def gal_alpha(self):
        return 0.5 * torch.sigmoid(self.gal_alpha_logit)

    def encode_gallery(self, f_tgt, tgt_global):
        f_mean = f_tgt.mean(dim=1)
        delta = self.gal_proj(f_mean)
        v_gal = F.normalize(tgt_global + self.gal_alpha.to(tgt_global.dtype) * delta, dim=-1)
        return v_gal, f_tgt

    def compose_query(self, f_ref, v_ref, spatial_256, patch_mask, text_words, text_mask, text_eos):
        # 1. Word-level cross-attention updates reference U-frame with edit semantics.
        ctx_t, _ = self.txt_attn(
            self.txt_q_norm(f_ref),
            self.txt_kv_norm(text_words),
            self.txt_kv_norm(text_words),
            key_padding_mask=~text_mask,
            need_weights=False,
        )
        f_edit = F.normalize(f_ref + self.txt_drop(ctx_t), dim=-1)

        # 2. Edit-conditioned 256-patch spatial re-grounding verifies unedited regions.
        q_sp = self.sp_q_norm(f_edit + text_eos.unsqueeze(1))
        kv_sp = self.sp_kv_norm(spatial_256 + self.sp_pos_emb[:, :spatial_256.shape[1], :].to(spatial_256.dtype))
        ctx_s, _ = self.sp_attn(q_sp, kv_sp, kv_sp, key_padding_mask=~patch_mask, need_weights=False)
        f_hat = F.normalize(f_edit + self.sp_drop(ctx_s), dim=-1)

        # 3. Edit-selective aggregation over the U grounded frame vectors.
        eos_exp = text_eos.unsqueeze(1).expand_as(f_hat)
        slot_logits = self.slot_gate(torch.cat([f_hat, eos_exp], dim=-1)).squeeze(-1)  # [B, U]
        slot_w = torch.softmax(slot_logits.float(), dim=-1).to(f_hat.dtype)
        h_bar = torch.bmm(slot_w.unsqueeze(1), f_hat).squeeze(1)  # [B, D]

        # 4. Explicit orthogonal-plane decomposition on P(r, T) (+) P_perp(r, T).
        joint = torch.cat([v_ref, text_eos, h_bar], dim=-1)
        w_txt = torch.sigmoid(self.plane_gate(joint).float())  # [B, 1] in (0, 1)
        q_par = F.normalize((1.0 - w_txt) * v_ref.float() + w_txt * text_eos.float(), dim=-1, eps=1e-6)

        with torch.no_grad():
            u1, u2 = orthonormal_plane_basis(v_ref, text_eos)
        delta_raw = self.perp_res_scale.float() * h_bar.float() + self.perp_mlp(joint).float()
        q_perp = project_orthogonal_complement(delta_raw, u1, u2)

        if self.off_plane_cap > 0.0:
            # Smooth spectral norm cap: ||q_perp|| <= cap without hard kink.
            cap = self.off_plane_cap
            r = q_perp.norm(dim=-1, keepdim=True)
            q_perp = q_perp * (cap / torch.sqrt(cap * cap + r * r))

        q_vec = F.normalize(q_par + q_perp, dim=-1, eps=1e-6).to(v_ref.dtype)
        return q_vec, f_hat, w_txt, q_perp, (u1, u2)


class OPFCModel(nn.Module):
    """Full Orthogonal-Plane Factorized Frame CIR model (DDP-safe, zero unused params)."""

    def __init__(self, clip_tower, variant="opfc", dropout=0.5, patch_drop=0.4,
                 feat_noise=0.25, label_smoothing=0.05, kl_temp=0.1, kl_weight=1.0,
                 online_vision=False, unfreeze_vision_layers=16, unfreeze_text_layers=0,
                 grad_checkpoint=False, clip_dropout=0.0, slot_ortho_weight=0.05,
                 slot_ortho_margin=0.30, one_way_nce=False, num_frames=12,
                 off_plane_cap=0.0, perp_reg=0.0, ocwp_rho=0.0):
        super().__init__()
        if variant not in VARIANT_CONFIG_OPFC:
            raise ValueError(f"Unknown OPFC variant {variant!r}; choose from {sorted(VARIANT_CONFIG_OPFC)}.")
        self.variant = variant
        self.online_vision = bool(online_vision)
        self.unfreeze_vision_layers = int(unfreeze_vision_layers) if self.online_vision else 0
        self.unfreeze_text_layers = int(unfreeze_text_layers)
        self.clip_dropout = float(clip_dropout)
        self.label_smoothing = float(label_smoothing)
        self.kl_temp = float(kl_temp)
        self.kl_weight = float(kl_weight)
        self.slot_ortho_weight = float(slot_ortho_weight)
        self.slot_ortho_margin = float(slot_ortho_margin)
        self.one_way_nce = bool(one_way_nce)
        self.num_frames = int(num_frames)
        self.off_plane_cap = float(off_plane_cap)
        self.perp_reg = float(perp_reg)
        self.ocwp_rho = float(ocwp_rho)
        self.ocwp_active = False  # Enabled by train_v2 after warmup epochs.
        self.edit_alpha = 0.0
        self.twin_anneal_k = 0.0
        self.edit_rank = 0
        self.plain_composer = False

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
            "plain_composer": False,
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

        self.visual = IncoherentVisualFrame(
            dim=CLIP_DIM, num_frames=self.num_frames, num_heads=8,
            dropout=dropout, patch_drop=patch_drop, feat_noise=feat_noise,
        )
        self.composer = OrthogonalPlaneComposer(
            dim=CLIP_DIM, num_heads=8, dropout=dropout, off_plane_cap=self.off_plane_cap,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(8.0, 18.0)

    def set_ocwp_active(self, flag):
        self.ocwp_active = bool(flag)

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
        f_ref, g, spatial_256, patch_mask = self.visual(
            ref_global, ref_patch, ref_value, return_spatial=True,
        )
        v_ref, _ = self.composer.encode_gallery(f_ref, g)
        q_c, _, _, _, _ = self.composer.compose_query(
            f_ref, v_ref, spatial_256, patch_mask, text_words, text_mask, text_eos,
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
        """Local target-frame Frobenius isometry KL: preserves multi-factor neighborhood metric."""
        # Normalized Frobenius cosine: (1/U) * tr(F_i^T F_j).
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
        f_ref, r_g, r_sp256, r_pmask = self.visual(
            ref_global, ref_patch, ref_value, return_spatial=True,
        )
        f_tgt, t_g = self.visual(
            tgt_global, tgt_patch, tgt_value, return_spatial=False,
        )

        v_ref, _ = self.composer.encode_gallery(f_ref, r_g)
        v_tgt, tgt_frame = self.composer.encode_gallery(f_tgt, t_g)
        q_c, q_frame, w_txt, q_perp, (u1, u2) = self.composer.compose_query(
            f_ref, v_ref, r_sp256, r_pmask, text_words, text_mask, text_eos,
        )

        scale = self.scale.float()

        # Optional 1x-cost Orthogonal-Complement Worst-Case Perturbation (OCWP) strictly in P_perp.
        q_for_nce = q_c
        if self.training and self.ocwp_active and self.ocwp_rho > 0.0:
            with torch.enable_grad():
                q_det = q_c.detach().float().requires_grad_(True)
                l_tmp, _ = self._bi_gibbs_nce(
                    q_det, v_tgt.detach(), v_ref.detach(), labels, dup_t, valid_q2t, valid_t2q, scale.detach(),
                )
                g_q = torch.autograd.grad(l_tmp, q_det, create_graph=False)[0]
            g_perp = project_orthogonal_complement(g_q, u1, u2)
            delta_perp = self.ocwp_rho * F.normalize(g_perp, dim=-1, eps=1e-6)
            q_for_nce = F.normalize(q_c.float() + delta_perp.detach(), dim=-1, eps=1e-6).to(q_c.dtype)

        loss_nce, _ = self._bi_gibbs_nce(
            q_for_nce, v_tgt, v_ref, labels, dup_t, valid_q2t, valid_t2q, scale,
        )
        loss_kl = (
            self._frame_isometry_loss(q_c, v_tgt, tgt_frame)
            if self.kl_weight > 0.0 else torch.zeros((), device=device)
        )

        l_oq, rank_q = slot_decorrelation_loss(q_frame, margin=self.slot_ortho_margin)
        if self.slot_ortho_weight > 0.0:
            l_ot, _ = slot_decorrelation_loss(tgt_frame, margin=self.slot_ortho_margin)
            loss_ortho = 0.5 * (l_oq + l_ot)
        else:
            loss_ortho = torch.zeros((), device=device)

        perp_sq = q_perp.float().square().sum(dim=-1).mean()
        loss_perp = self.perp_reg * perp_sq if self.perp_reg > 0.0 else torch.zeros((), device=device)

        total = (
            loss_nce
            + self.kl_weight * loss_kl
            + self.slot_ortho_weight * loss_ortho
            + loss_perp
        )

        with torch.no_grad():
            gal_clip_cos = float((v_tgt.float() * tgt_global.detach().float()).sum(dim=-1).mean().item())
            q_perp_norm = float(q_perp.detach().float().norm(dim=-1).mean().item())
            w_img_mean = float((1.0 - w_txt.detach()).mean().item())

        metrics = {
            "total": float(total.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "kl": float(loss_kl.detach().item()),
            "mrc": 0.0,
            "ortho": float(loss_ortho.detach().item()),
            "slot_rank": rank_q,
            "phi": q_perp_norm,
            "scale": float(self.scale.detach().item()),
            "gal_cos": gal_clip_cos,
            "dino_alpha": 0.0,
            "hub_gamma": 0.0,
            "q_skip": w_img_mean,
            "gal_skip": float(self.composer.gal_alpha.detach().item()),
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
