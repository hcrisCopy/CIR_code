"""Core CIR architecture: frozen dual vision towers, three innovations, one training stage.

Both CLIP-ViT-H/14 vision and DINOv3-ViT-L/16 vision stay 100% frozen; all image features are
read from offline memmaps. The only trainable backbone weights are LoRA adapters on the CLIP
text tower, plus lightweight downstream heads:

  1. ShadowGate            Zero-initialised cross-space SwiGLU residual that injects DINOv3
                           fine-grained geometry into frozen CLIP vectors and local modes.
  2. OrthogonalComplement  Query-adaptive soft orthogonal projection P_perp = I - U_D W U_D^T
                           with exact O(K) evaluation over the full 1024-d whitened DINOv3
                           inner product, paired with step-aware displacement alignment phi.
  3. LocalSubspace /       Shared ShadowGate + differentiable Newton-Schulz polar basis W_j
     LocalQueries          and M distinct positive / negative local query slots Q+, Q-.

Ablation variants share one model class and one DDP-safe forward() path:
  B0  Text LoRA + query displacement MLP (no innovation 1/2/3)
  B1  + Innovation 1 (ShadowGate + query-side reference value reading)
  B2  + Step-aware displacement alignment phi + vector calibration loss
  B3  + Innovation 2 (Hub orthogonal complement P_perp + adaptive keep gate)
  B4  + Innovation 3 (Local spectral subspace rerank Q+/Q- + reference-vanishing loss)
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from spec import CLIP_DIM, GATE_ALPHA, GATE_HIDDEN, LOCAL_MODES, LOCAL_SLOTS

VARIANT_FLAGS = {
    "B0": dict(gate=False, phi=False, calibrate=False, complement=False, keep_gate=False, local=False),
    "B1": dict(gate=True,  phi=False, calibrate=False, complement=False, keep_gate=False, local=False),
    "B2": dict(gate=True,  phi=True,  calibrate=True,  complement=False, keep_gate=False, local=False),
    "B3": dict(gate=True,  phi=True,  calibrate=True,  complement=True,  keep_gate=True,  local=False),
    "B4": dict(gate=True,  phi=True,  calibrate=True,  complement=True,  keep_gate=True,  local=True),
}


# ------------------------------------------------------------------------ displacement math
def phi_displacement(delta_q, delta_j, eps=1e-4):
    """Step- and direction-aware alignment in [-1, 1]; equals 0 when delta_j = 0."""
    num = 2.0 * (delta_q * delta_j).sum(dim=-1)
    den = delta_q.square().sum(dim=-1) + delta_j.square().sum(dim=-1) + eps
    return num / den


def phi_against_gallery(delta_q, gallery, reference, eps=1e-4):
    """Evaluate phi(delta_q, g_j - r) for [B, d] vs [N, d] without materialising [B, N, d]."""
    cross = delta_q @ gallery.t() - (delta_q * reference).sum(dim=-1, keepdim=True)
    step_q = delta_q.square().sum(dim=-1, keepdim=True)
    gal_sq = gallery.square().sum(dim=-1).unsqueeze(0)
    ref_sq = reference.square().sum(dim=-1, keepdim=True)
    step_j = (gal_sq - 2.0 * (reference @ gallery.t()) + ref_sq).clamp_min(0.0)
    return 2.0 * cross / (step_q + step_j + eps)


def polar_orthonormalize(matrix, iterations=6, eps=1e-6):
    """Differentiable thin polar orthonormalisation [..., d, k] -> [..., d, k] in FP32.

    Uses Newton-Schulz on the k x k Gram matrix (k=12) to avoid the eigenvalue-collision
    singularity of SVD/eigh backward passes.
    """
    if matrix.shape[-2] < matrix.shape[-1]:
        raise ValueError(f"Expected d >= k for orthonormalisation, got {tuple(matrix.shape)}")
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        x = matrix.float()
        col_norm = x.norm(dim=-2, keepdim=True).clamp_min(eps)
        x = x / col_norm
        gram = x.transpose(-1, -2) @ x
        k = gram.shape[-1]
        eye = torch.eye(k, dtype=torch.float32, device=x.device)
        # Scale by spectral norm upper bound (Frobenius norm) so initial spectrum < sqrt(3).
        scale = gram.square().sum(dim=(-1, -2)).clamp_min(eps).sqrt().view(*gram.shape[:-2], 1, 1)
        scaled = gram / scale
        y = eye.expand_as(gram)
        for _ in range(iterations):
            y = 0.5 * y @ (3.0 * eye - scaled @ y @ y)
        inv_root = y / scale.sqrt()
        basis = x @ inv_root
        return basis


# ------------------------------------------------------------------------ building blocks
class CrossAttentionBlock(nn.Module):
    """Pre-LN multi-head cross-attention + GELU FFN updating only the query stream."""

    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, query, key_value, key_mask=None, query_mask=None):
        """query [B, Q, d], key_value [B, K, d], bool masks (True = valid token)."""
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        pad_mask = None if key_mask is None else ~key_mask
        attended, _ = self.attn(q, kv, kv, key_padding_mask=pad_mask, need_weights=False)
        out = query + attended
        out = out + self.ff(self.norm_ff(out))
        if query_mask is not None:
            out = out * query_mask[..., None].to(out.dtype)
        return out


# --------------------------------------------------------- innovation 1: shadow gating
class ShadowGate(nn.Module):
    """Zero-initialised cross-space SwiGLU residual injecting DINOv3 geometry into CLIP."""

    def __init__(self, dim=CLIP_DIM, hidden=GATE_HIDDEN, alpha=GATE_ALPHA):
        super().__init__()
        self.norm_c = nn.LayerNorm(dim)
        self.norm_d = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, clip_feat, dino_feat):
        """[..., d], [..., d] -> [..., d] unit-normalised."""
        mixed = F.silu(self.gate(self.norm_c(clip_feat))) * self.value(self.norm_d(dino_feat))
        return F.normalize(clip_feat + self.alpha * self.out(mixed), dim=-1)


# --------------------------------------------------- innovation 2: orthogonal complement
class OrthogonalComplement(nn.Module):
    """Query-adaptive soft orthogonal complement P_perp = I - U_D diag(w) U_D^T.

    Evaluates exact cos(P_perp d_r, P_perp d_j) in O(K) using the full 1024-d whitened inner
    product <d_r, d_j> minus the masked K-dim projection overlap:
        <P_perp d_r, P_perp d_j> = <d_r, d_j> - sum_k omega_k z_{r,k} z_{j,k}
        ||P_perp d||^2           = ||d||^2    - sum_k omega_k z_k^2
    where omega_k = 2 w_k - w_k^2 in [0, 1).
    """

    def __init__(self, basis_h, sigma, tau0):
        super().__init__()
        if basis_h.ndim != 2 or basis_h.shape[0] != CLIP_DIM:
            raise ValueError(f"U_H must be ({CLIP_DIM}, K), got {tuple(basis_h.shape)}")
        rank = int(basis_h.shape[1])
        sigma = sigma.float().reshape(-1)
        if sigma.numel() != rank:
            raise ValueError(f"sigma length {sigma.numel()} != rank {rank}")
        self.rank = rank
        self.register_buffer("basis_h", basis_h.float())
        self.register_buffer("sigma", sigma)
        tau0 = max(float(tau0), 1e-6)
        raw = math.log(math.expm1(tau0)) if tau0 < 20.0 else tau0
        self.raw_tau = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    @property
    def tau(self):
        return F.softplus(self.raw_tau).clamp_min(1e-6)

    def weights(self, delta_white):
        """delta_white: unit vector in whitened CLIP space [B, d] -> w [B, K] in [0, 1)."""
        with torch.autocast(device_type=delta_white.device.type, enabled=False):
            proj = delta_white.float() @ self.basis_h
            act = self.sigma.square().unsqueeze(0) * proj.square()
            return act / (act + self.tau)

    @staticmethod
    def mask_strength(w):
        """omega_k = 2 w_k - w_k^2 in [0, 1)."""
        return 2.0 * w - w.square()

    @staticmethod
    def masked_cosine(raw_inner, z_gal, norm_sq_gal, z_ref, norm_sq_ref, omega, eps=1e-6):
        """Exact cos(P_perp d_r, P_perp d_j) for [B, N] without building any d x d matrix.

        Args:
            raw_inner:   [B, N] full d-dim whitened inner product <d_r, d_j>
            z_gal:       [N, K] gallery hub coordinates U_D^T d_j
            norm_sq_gal: [N]    full d-dim squared norms ||d_j||^2
            z_ref:       [B, K] reference hub coordinates U_D^T d_r
            norm_sq_ref: [B]    full d-dim squared norms ||d_r||^2
            omega:       [B, K] mask strengths 2w - w^2
        """
        with torch.autocast(device_type=raw_inner.device.type, enabled=False):
            raw_inner = raw_inner.float()
            z_gal = z_gal.float()
            z_ref = z_ref.float()
            norm_sq_gal = norm_sq_gal.float()
            norm_sq_ref = norm_sq_ref.float()
            omega = omega.float()

            masked_inner = (omega * z_ref) @ z_gal.t()
            kept_ref = (norm_sq_ref - (omega * z_ref.square()).sum(dim=-1)).clamp_min(eps).sqrt()
            kept_gal = (norm_sq_gal.unsqueeze(0) - omega @ z_gal.square().t()).clamp_min(eps).sqrt()
            return (raw_inner - masked_inner) / (kept_ref.unsqueeze(1) * kept_gal)


# ------------------------------------------------ innovation 3: local subspace & queries
class LocalSubspace(nn.Module):
    """Shared ShadowGate + polar orthonormalisation: (U_c, U_d) [N, k, d] -> W [N, d, k]."""

    def __init__(self, gate, rank=LOCAL_MODES):
        super().__init__()
        self.gate = gate
        self.rank = rank

    def forward(self, umode_c, umode_d):
        fused = self.gate(umode_c, umode_d)               # [N, k, d]
        return polar_orthonormalize(fused.transpose(-1, -2))  # [N, d, k]


class LocalQueries(nn.Module):
    """M distinct positive (must appear) and negative (must vanish) local attribute slots.

    Q+ slots attend over [text words; gated reference summary].
    Q- slots attend over [FiLM-modulated reference cvalue tokens; text words] so implicit
    replacements ("change to a dog") can identify the concept ("cat") residing in the reference.
    """

    def __init__(self, dim=CLIP_DIM, slots=LOCAL_SLOTS):
        super().__init__()
        self.slots = slots
        self.plus_slots = nn.Parameter(torch.randn(1, slots, dim) / math.sqrt(dim))
        self.minus_slots = nn.Parameter(torch.randn(1, slots, dim) / math.sqrt(dim))
        self.plus_block = CrossAttentionBlock(dim)
        self.film = nn.Linear(dim, dim)
        self.minus_block = CrossAttentionBlock(dim)

    def forward(self, word, word_mask, ref_values, ref_tilde, text_eos):
        """Returns q_plus [B, M, d], q_minus [B, M, d], both unit-normalised per slot."""
        bsz = word.shape[0]
        ref_ctx = ref_tilde.unsqueeze(1)                                       # [B, 1, d]
        plus_kv = torch.cat([word, ref_ctx], dim=1)                            # [B, T+1, d]
        one = torch.ones((bsz, 1), dtype=torch.bool, device=word.device)
        plus_mask = torch.cat([word_mask, one], dim=1)
        q_plus = self.plus_block(self.plus_slots.expand(bsz, -1, -1), plus_kv, key_mask=plus_mask)
        q_plus = F.normalize(q_plus, dim=-1)

        mod = torch.tanh(self.film(text_eos)).unsqueeze(1)                     # [B, 1, d]
        mod_ref = ref_values * (1.0 + mod)                                     # [B, 256, d]
        minus_kv = torch.cat([mod_ref, word], dim=1)                           # [B, 256+T, d]
        ref_valid = torch.ones(ref_values.shape[:2], dtype=torch.bool, device=word.device)
        minus_mask = torch.cat([ref_valid, word_mask], dim=1)
        q_minus = self.minus_block(self.minus_slots.expand(bsz, -1, -1), minus_kv, key_mask=minus_mask)
        q_minus = F.normalize(q_minus, dim=-1)
        return q_plus, q_minus


# ---------------------------------------------------------------------------- full model
class CIRModel(nn.Module):
    """Frozen dual-vision CIR model with clean variant gating and native DDP support."""

    def __init__(self, clip, hub=None, variant="B4", rank=LOCAL_MODES, gate_alpha=GATE_ALPHA):
        super().__init__()
        if variant not in VARIANT_FLAGS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_FLAGS)}")
        self.variant = variant
        self.flags = dict(VARIANT_FLAGS[variant])
        self.clip = clip
        self.dim = clip.dim
        self.rank = rank
        self.lora_config = None

        # Innovation 1: shared ShadowGate + query-side reference value reader
        self.gate = ShadowGate(self.dim, GATE_HIDDEN, gate_alpha)
        self.reader = CrossAttentionBlock(self.dim)
        self.delta_mlp = nn.Sequential(
            nn.Linear(4 * self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )

        # Innovation 2: hub orthogonal complement + adaptive keep gate + separate positive scalars
        if self.flags["complement"]:
            if hub is None:
                raise ValueError(f"Variant {variant} requires hub_svd payload.")
            self.complement = OrthogonalComplement(hub["U_H"], hub["sigma"], hub["tau0"])
            self.register_buffer("w_h", hub["W_H"].float())
        else:
            self.complement = None
            self.register_buffer("w_h", torch.empty(0))

        self.keep_gate = nn.Parameter(torch.tensor([2.0, 1.0], dtype=torch.float32))
        # Separate scalar parameters so DDP never sees partially-unused tensors in B2/B3.
        self.raw_lambda1 = nn.Parameter(torch.tensor(math.log(math.expm1(0.3)), dtype=torch.float32))
        self.raw_lambda2 = nn.Parameter(torch.tensor(math.log(math.expm1(0.2)), dtype=torch.float32))
        self.raw_lambda3 = nn.Parameter(torch.tensor(math.log(math.expm1(0.2)), dtype=torch.float32))

        # Innovation 3: local subspace & positive/negative attribute queries
        self.subspace = LocalSubspace(self.gate, rank)
        self.local_queries = LocalQueries(self.dim, LOCAL_SLOTS)
        self.vanish_gate = nn.Sequential(
            nn.Linear(3 * self.dim, self.dim // 4),
            nn.GELU(),
            nn.Linear(self.dim // 4, 1),
        )

        clip.set_text_trainable(False)
        clip.set_vision_trainable(False)
        self._freeze_inactive_modules()

    def _freeze_inactive_modules(self):
        """Ensure every parameter with requires_grad=True participates in the active variant."""
        f = self.flags
        if not f["gate"]:
            for mod in (self.gate, self.reader):
                mod.requires_grad_(False)
        if not f["phi"]:
            self.raw_lambda1.requires_grad_(False)
        if not f["complement"]:
            self.raw_lambda2.requires_grad_(False)
            self.keep_gate.requires_grad_(False)
        if not f["local"]:
            for mod in (self.local_queries, self.vanish_gate):
                mod.requires_grad_(False)
            self.raw_lambda3.requires_grad_(False)

    def enable_text_lora(self, rank, alpha, dropout=0.05):
        """Attach LoRA adapters to the CLIP text encoder attention projections."""
        from peft import LoraConfig, get_peft_model

        config = LoraConfig(
            r=int(rank),
            lora_alpha=int(alpha),
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            lora_dropout=float(dropout),
            bias="none",
        )
        self.clip.model.text_model = get_peft_model(self.clip.model.text_model, config)
        self.lora_config = {"rank": int(rank), "alpha": int(alpha), "dropout": float(dropout)}

    @property
    def lambda1(self):
        return F.softplus(self.raw_lambda1)

    @property
    def lambda2(self):
        return F.softplus(self.raw_lambda2)

    @property
    def lambda3(self):
        return F.softplus(self.raw_lambda3)

    # ------------------------------------------------------------------ encoding helpers
    def encode_text(self, captions, device):
        return self.clip.encode_text(captions, device)

    def gallery_vectors(self, clip_global, dino_cls):
        """Static gallery vectors v~_j: CLIP global (B0) or ShadowGate(v_c, d_v) (B1..B4)."""
        clip_global = F.normalize(clip_global.float(), dim=-1)
        if not self.flags["gate"]:
            return clip_global
        return self.gate(clip_global, F.normalize(dino_cls.float(), dim=-1))

    def local_subspaces(self, umode_c, umode_d):
        return self.subspace(umode_c.float(), umode_d.float())

    def read_reference(self, word, word_mask, ref_values):
        """Text tokens cross-attend to reference CLIP value tokens -> masked mean context."""
        read = self.reader(word, ref_values, query_mask=word_mask)      # [B, T, d]
        valid = word_mask.to(read.dtype)                                 # [B, T]
        weight = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context = torch.einsum("bt,btd->bd", weight, read)
        return F.normalize(context, dim=-1)

    def encode_query(self, ref_clip, ref_dino, ref_values, word, word_mask, text_eos):
        """Build query representation dict for all variants B0..B4."""
        ref_clip = F.normalize(ref_clip.float(), dim=-1)
        text_eos = F.normalize(text_eos.float(), dim=-1)
        if self.flags["gate"]:
            ref_tilde = self.gate(ref_clip, F.normalize(ref_dino.float(), dim=-1))
            context = self.read_reference(word.float(), word_mask, ref_values.float())
        else:
            ref_tilde = ref_clip
            context = ref_clip

        feat4 = torch.cat([ref_tilde, text_eos, context, ref_tilde * text_eos], dim=-1)
        delta = self.delta_mlp(feat4)                                    # unnormalised on purpose
        target = F.normalize(ref_tilde + delta, dim=-1)

        out = {"reference": ref_tilde, "delta": delta, "target": target, "context": context}
        if self.flags["complement"]:
            step = delta.norm(dim=-1)
            a0 = self.keep_gate[0]
            a2 = F.softplus(self.keep_gate[1])
            out["keep"] = torch.sigmoid(a0 - a2 * step)
        if self.flags["local"]:
            q_plus, q_minus = self.local_queries(
                word.float(), word_mask, ref_values.float(), ref_tilde, text_eos
            )
            feat3 = torch.cat([ref_tilde, text_eos, context], dim=-1)
            gamma = torch.sigmoid(self.vanish_gate(feat3)).squeeze(-1)
            out["q_plus"] = q_plus
            out["q_minus"] = q_minus
            out["gamma"] = gamma
        return out

    # ------------------------------------------------------------------ scoring helpers
    def score_first(self, query, gallery_vec, gal_dino=None, ref_dino=None):
        """Compute Stage-1 score S1 [B, N] against a gallery (or batch unique candidates)."""
        score = query["target"].float() @ gallery_vec.float().t()
        if self.flags["phi"]:
            score = score + self.lambda1 * phi_against_gallery(
                query["delta"].float(), gallery_vec.float(), query["reference"].float()
            )
        if self.flags["complement"]:
            delta_white = F.normalize(query["delta"].float() @ self.w_h, dim=-1)
            w = self.complement.weights(delta_white)
            omega = self.complement.mask_strength(w)
            raw_inner = ref_dino["white"].float() @ gal_dino["white"].float().t()
            keep = self.complement.masked_cosine(
                raw_inner,
                gal_dino["z"], gal_dino["norm_sq"],
                ref_dino["z"], ref_dino["norm_sq"],
                omega,
            )
            score = score + self.lambda2 * query["keep"].unsqueeze(1) * keep
        return score

    def score_local(self, query, subspaces):
        """Local spectral projection energy difference for batched candidate subspaces.

        Args:
            query:     dict containing q_plus [B, M, d], q_minus [B, M, d], gamma [B]
            subspaces: [B, C, d, k] orthonormal local subspaces per query candidate
        Returns:
            bonus [B, C] = lambda3 * mean_m(||W_j^T q+_m||^2 - gamma ||W_j^T q-_m||^2)
        """
        with torch.autocast(device_type=subspaces.device.type, enabled=False):
            w = subspaces.float()
            qp = query["q_plus"].float()
            qm = query["q_minus"].float()
            plus_e = torch.einsum("bcdk,bmd->bcmk", w, qp).square().sum(dim=-1).mean(dim=-1)
            minus_e = torch.einsum("bcdk,bmd->bcmk", w, qm).square().sum(dim=-1).mean(dim=-1)
            return self.lambda3 * (plus_e - query["gamma"].float().unsqueeze(1) * minus_e)

    @staticmethod
    def vanish_loss(q_minus, spaces_ref, spaces_tgt):
        """Adaptive reference-vanishing loss using exact principal-angle ceiling.

        lambda_max^+ = sqrt(1 - sigma_min^2(W_r^T W_t)) in [0, 1].
        spaces_ref, spaces_tgt are detached [B, d, k]; q_minus is [B, M, d].
        """
        with torch.autocast(device_type=q_minus.device.type, enabled=False):
            wr = spaces_ref.detach().float()
            wt = spaces_tgt.detach().float()
            qm = q_minus.float()
            svals = torch.linalg.svdvals(wr.transpose(-1, -2) @ wt)
            sigma_min = svals[:, -1].clamp(-1.0, 1.0)
            ceiling = (1.0 - sigma_min.square()).clamp_min(0.0).sqrt().unsqueeze(1)  # [B, 1]
            before = torch.einsum("bdk,bmd->bmk", wr, qm).square().sum(dim=-1)       # [B, M]
            after = torch.einsum("bdk,bmd->bmk", wt, qm).square().sum(dim=-1)        # [B, M]
            return F.relu(0.5 * ceiling - (before - after)).mean()

    # ------------------------------------------------------------ DDP-safe training step
    def forward(self, batch_tensors, captions, tau1=0.07, tau2=0.07, alpha1=0.5, alpha2=0.3,
                hard_pool=32):
        """Single-stage end-to-end training forward (called through DDP wrapper)."""
        device = batch_tensors["ref_clip"].device
        bsz = batch_tensors["ref_clip"].shape[0]
        word, word_mask, text_eos = self.encode_text(captions, device)
        query = self.encode_query(
            batch_tensors["ref_clip"],
            batch_tensors["ref_dino"],
            batch_tensors.get("ref_values"),
            word, word_mask, text_eos,
        )

        # Evaluate S1 against unique candidate images in the pool, then gather to [B, C].
        gal_vec = self.gallery_vectors(batch_tensors["cand_clip"], batch_tensors["cand_dino"])
        gal_dino = batch_tensors.get("gal_dino")
        ref_dino = batch_tensors.get("ref_dino_hub")
        s1_unique = self.score_first(query, gal_vec, gal_dino=gal_dino, ref_dino=ref_dino)

        inverse = batch_tensors["inverse"]                   # [B, C] indices into unique cands
        dup_mask = batch_tensors["dup_target_mask"]          # [B, C] True on false negatives
        s1 = torch.gather(s1_unique, 1, inverse)             # [B, C]
        s1_masked = s1.masked_fill(dup_mask, -1e4)

        labels = torch.zeros(bsz, dtype=torch.long, device=device)
        first_loss = F.cross_entropy(s1_masked / tau1, labels)

        # Online dynamic hard-negative local rerank (Innovation 3)
        rerank_loss = s1.new_zeros(())
        vanish = s1.new_zeros(())
        if self.flags["local"]:
            num_cands = s1.shape[1]
            k_keep = min(hard_pool, num_cands)
            ref_col = batch_tensors["ref_col"]               # scalar column index of own ref
            # Exclude col 0 (target), ref_col (near-dup anchor), and duplicate-target columns.
            pick_score = s1_masked.detach().clone()
            pick_score[:, 0] = -1e9
            pick_score[:, ref_col] = -1e9
            n_hard = max(0, k_keep - 2)
            hard_cols = torch.topk(pick_score, n_hard, dim=1).indices
            anchors = torch.tensor([0, ref_col], dtype=torch.long, device=device)
            keep_cols = torch.cat([anchors.unsqueeze(0).expand(bsz, -1), hard_cols], dim=1)

            keep_u_idx = torch.gather(inverse, 1, keep_cols)  # [B, K_keep] into unique cands
            uniq_local, local_inv = torch.unique(keep_u_idx.reshape(-1), return_inverse=True)
            local_inv = local_inv.reshape(keep_u_idx.shape)
            u_c = batch_tensors["cand_umode_c"][uniq_local]
            u_d = batch_tensors["cand_umode_d"][uniq_local]
            spaces_uniq = self.local_subspaces(u_c, u_d)     # [U_loc, d, k]
            spaces_batch = spaces_uniq[local_inv]            # [B, K_keep, d, k]

            bonus = self.score_local(query, spaces_batch)
            s_final = torch.gather(s1_masked, 1, keep_cols) + bonus
            rerank_loss = F.cross_entropy(s_final / tau2, labels)

            # Reference-vanishing self-supervision (detached subspaces)
            with torch.no_grad():
                tgt_u_idx = inverse[:, 0]
                ref_u_idx = inverse[:, ref_col]
                spaces_ref = self.local_subspaces(
                    batch_tensors["cand_umode_c"][ref_u_idx],
                    batch_tensors["cand_umode_d"][ref_u_idx],
                )
                spaces_tgt = self.local_subspaces(
                    batch_tensors["cand_umode_c"][tgt_u_idx],
                    batch_tensors["cand_umode_d"][tgt_u_idx],
                )
            vanish = self.vanish_loss(query["q_minus"], spaces_ref, spaces_tgt)

        # Displacement step & direction calibration loss
        cal_loss = s1.new_zeros(())
        if self.flags["calibrate"]:
            tgt_vec = gal_vec[inverse[:, 0]]
            truth_delta = tgt_vec - query["reference"]
            cal_loss = (1.0 - phi_displacement(query["delta"].float(), truth_delta.float())).mean()

        total = first_loss + rerank_loss + alpha1 * cal_loss + alpha2 * vanish
        stats = torch.stack([first_loss, rerank_loss, cal_loss, vanish]).detach()
        extra = torch.stack([
            query["delta"].detach().float().norm(dim=-1).mean(),
            self.lambda1.detach(),
            self.lambda2.detach(),
            self.lambda3.detach(),
        ])
        return total, stats, extra

    # --------------------------------------------------------- metadata & checkpoints
    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        trained = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_str = (f"LoRA(r={self.lora_config['rank']},a={self.lora_config['alpha']})"
                    if self.lora_config else "no-LoRA")
        return (f"CIRModel[{self.variant}] | {lora_str} | dim={self.dim} | k={self.rank} | "
                f"total={total / 1e6:.2f}M, trainable={trained / 1e6:.2f}M")

    def trainable_state(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        current = {name: p for name, p in self.named_parameters() if p.requires_grad}
        missing = sorted(set(current) - set(state))
        extra = sorted(set(state) - set(current))
        if missing or extra:
            raise ValueError(
                f"Checkpoint trainable keys mismatch: missing={missing[:5]}, extra={extra[:5]}"
            )
        for name, param in current.items():
            saved = state[name]
            if saved.shape != param.shape:
                raise ValueError(f"{name}: checkpoint {tuple(saved.shape)} vs model {tuple(param.shape)}")
            param.data.copy_(saved.to(param.device))
        return len(current)
