"""Fast mathematical, shape, gradient, and DDP-safety self-test (CPU or GPU, <5s).

Run from CIR_code/:
  python probes/selftest.py
"""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from method import (
    CIRModel,
    LocalQueries,
    OrthogonalComplement,
    VARIANT_FLAGS,
    phi_against_gallery,
    phi_displacement,
    polar_orthonormalize,
)
from spec import CLIP_DIM, LOCAL_MODES, LOCAL_SLOTS
from train import build_pool


class DummyClip:
    """Minimal stand-in for ClipTower so selftest runs without loading checkpoint files."""

    def __init__(self, dim=CLIP_DIM):
        self.dim = dim
        self.model = torch.nn.Module()
        self.model.text_model = torch.nn.Linear(dim, dim)

    def set_text_trainable(self, flag):
        for p in self.model.parameters():
            p.requires_grad = bool(flag)

    def set_vision_trainable(self, flag):
        pass

    def encode_text(self, captions, device):
        bsz = len(captions)
        seq = 10
        gen = torch.Generator(device="cpu").manual_seed(42)
        word = F.normalize(torch.randn(bsz, seq, self.dim, generator=gen), dim=-1).to(device)
        mask = torch.ones(bsz, seq, dtype=torch.bool, device=device)
        mask[:, -2:] = False
        eos = F.normalize(word[:, 0], dim=-1)
        return word, mask, eos


def test_masked_cosine_exact():
    """Verify O(K) masked_cosine matches explicit d x d projection P_perp = I - U_D W U_D^T."""
    torch.manual_seed(42)
    d, k, b, n = 128, 32, 4, 15
    q_mat, _ = torch.linalg.qr(torch.randn(d, k))
    u_d = q_mat                                               # [d, k] orthonormal
    white_ref = torch.randn(b, d)
    white_gal = torch.randn(n, d)
    w = torch.rand(b, k) * 0.95                               # in [0, 0.95)
    omega = OrthogonalComplement.mask_strength(w)

    raw_inner = white_ref @ white_gal.t()
    fast = OrthogonalComplement.masked_cosine(
        raw_inner,
        white_gal @ u_d, white_gal.square().sum(-1),
        white_ref @ u_d, white_ref.square().sum(-1),
        omega,
    )

    # Explicit d x d reference
    exact = torch.zeros(b, n)
    eye = torch.eye(d)
    for i in range(b):
        p_perp = eye - u_d @ torch.diag(w[i]) @ u_d.t()
        pr = p_perp @ white_ref[i]
        pg = white_gal @ p_perp.t()
        exact[i] = F.cosine_similarity(pr.unsqueeze(0), pg, dim=-1)

    err = (fast - exact).abs().max().item()
    assert err < 1e-5, f"masked_cosine mismatch: max_err={err}"
    print(f"[PASS] masked_cosine O(K) == explicit dxd projection (max_err={err:.2e})")


def test_polar_orthonormalize():
    torch.manual_seed(42)
    x = torch.randn(4, CLIP_DIM, LOCAL_MODES, requires_grad=True)
    w = polar_orthonormalize(x)
    eye = torch.eye(LOCAL_MODES).unsqueeze(0).expand(4, -1, -1)
    orth_err = (w.transpose(-1, -2) @ w - eye).abs().max().item()
    assert orth_err < 1e-4, f"polar basis not orthonormal: {orth_err}"
    loss = (w ** 2 * torch.arange(LOCAL_MODES).float()).sum()
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0
    print(f"[PASS] polar_orthonormalize orthonormal (err={orth_err:.2e}) & finite gradients")


def test_phi_near_duplicate():
    torch.manual_seed(42)
    ref = F.normalize(torch.randn(3, 64), dim=-1)
    dq = torch.randn(3, 64) * 0.5
    gal = torch.cat([ref + dq, ref, ref + 1e-6 * dq], dim=0)   # exact target, exact dup, near dup
    scores = phi_against_gallery(dq, gal, ref)
    assert scores[0, 0] > 0.999, f"Expected ~1.0 for exact target, got {scores[0, 0]}"
    assert abs(scores[0, 3]) < 1e-6, f"Expected 0.0 for exact duplicate, got {scores[0, 3]}"
    assert scores[0, 6] < 1e-4, f"Expected ~0 for near duplicate, got {scores[0, 6]}"
    print("[PASS] phi_against_gallery: exact target=1.0, near-duplicate=0.0")


def test_local_queries_distinct():
    torch.manual_seed(42)
    lq = LocalQueries(dim=CLIP_DIM, slots=LOCAL_SLOTS)
    word = F.normalize(torch.randn(2, 8, CLIP_DIM), dim=-1)
    mask = torch.ones(2, 8, dtype=torch.bool)
    ref_val = F.normalize(torch.randn(2, 16, CLIP_DIM), dim=-1)
    ref_img = F.normalize(torch.randn(2, CLIP_DIM), dim=-1)
    eos = F.normalize(torch.randn(2, CLIP_DIM), dim=-1)
    qp, qm = lq(word, mask, ref_val, ref_img, eos)
    assert qp.shape == (2, LOCAL_SLOTS, CLIP_DIM) and qm.shape == (2, LOCAL_SLOTS, CLIP_DIM)
    # Off-diagonal slot cosine must NOT be 1.0 (catching the K=1 identical-slot bug).
    sim_p = (qp[0] @ qp[0].t()) - torch.eye(LOCAL_SLOTS)
    sim_m = (qm[0] @ qm[0].t()) - torch.eye(LOCAL_SLOTS)
    assert sim_p.abs().max() < 0.98, f"Q+ slots collapsed: {sim_p}"
    assert sim_m.abs().max() < 0.98, f"Q- slots collapsed: {sim_m}"
    print(f"[PASS] LocalQueries slots distinct (max off-diag cos: Q+={sim_p.abs().max():.3f}, Q-={sim_m.abs().max():.3f})")


def test_build_pool_masking():
    batch = {
        "target_row": torch.tensor([10, 20, 10, 30]),
        "reference_row": torch.tensor([1, 2, 3, 4]),
        "extra_rows": [torch.tensor([10, 99]), torch.tensor([20]), torch.tensor([]), torch.tensor([40])],
    }
    cols, dup_mask, ref_col = build_pool(batch, torch.device("cpu"))
    assert ref_col == 5
    # Col 0 is never masked; any other column equal to own target MUST be masked.
    assert not dup_mask[:, 0].any()
    assert dup_mask[0, 1] and dup_mask[0, 3] and dup_mask[0, 6]
    assert dup_mask[1, 2] and dup_mask[1, 6]
    print("[PASS] build_pool masks diagonal & duplicate targets without false negatives")


def test_all_variants_ddp_grad_coverage():
    """Every requires_grad=True param must get a finite gradient in B0..B4 (DDP safety)."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k_hub = 32
    u_h, _ = torch.linalg.qr(torch.randn(CLIP_DIM, k_hub))
    hub = {
        "W_H": torch.eye(CLIP_DIM),
        "U_H": u_h,
        "sigma": torch.linspace(1.0, 0.1, k_hub),
        "tau0": 0.05,
    }
    bsz, n_cand = 4, 10
    for variant in sorted(VARIANT_FLAGS):
        clip = DummyClip(CLIP_DIM)
        model = CIRModel(clip, hub=hub, variant=variant).to(device)
        batch = {
            "target_row": torch.arange(bsz),
            "reference_row": torch.arange(bsz, 2 * bsz),
            "extra_rows": [torch.tensor([8, 9]) for _ in range(bsz)],
        }
        cols, dup_mask, ref_col = build_pool(batch, device)
        uniq, inv = torch.unique(cols.reshape(-1), return_inverse=True)
        inv = inv.reshape(cols.shape)
        u_n = len(uniq)
        tensors = {
            "ref_clip": F.normalize(torch.randn(bsz, CLIP_DIM, device=device), dim=-1),
            "ref_dino": F.normalize(torch.randn(bsz, CLIP_DIM, device=device), dim=-1),
            "cand_clip": F.normalize(torch.randn(u_n, CLIP_DIM, device=device), dim=-1),
            "cand_dino": F.normalize(torch.randn(u_n, CLIP_DIM, device=device), dim=-1),
            "ref_values": F.normalize(torch.randn(bsz, 16, CLIP_DIM, device=device), dim=-1),
            "gal_dino": {
                "white": torch.randn(u_n, CLIP_DIM, device=device),
                "z": torch.randn(u_n, k_hub, device=device),
                "norm_sq": torch.full((u_n,), float(CLIP_DIM), device=device),
            },
            "ref_dino_hub": {
                "white": torch.randn(bsz, CLIP_DIM, device=device),
                "z": torch.randn(bsz, k_hub, device=device),
                "norm_sq": torch.full((bsz,), float(CLIP_DIM), device=device),
            },
            "cand_umode_c": F.normalize(torch.randn(u_n, LOCAL_MODES, CLIP_DIM, device=device), dim=-1),
            "cand_umode_d": F.normalize(torch.randn(u_n, LOCAL_MODES, CLIP_DIM, device=device), dim=-1),
            "inverse": inv,
            "dup_target_mask": dup_mask,
            "ref_col": ref_col,
        }
        loss, stats, _ = model(tensors, [f"edit {i}" for i in range(bsz)], hard_pool=6)
        assert torch.isfinite(loss), f"{variant} produced non-finite loss"
        loss.backward()
        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"{variant} has unused trainable params (would break DDP): {unused}"
        bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
        assert not bad, f"{variant} has non-finite grads: {bad}"
        print(f"[PASS] variant {variant}: loss={loss.item():.4f}, all trainable params receive finite grads")


if __name__ == "__main__":
    test_masked_cosine_exact()
    test_polar_orthonormalize()
    test_phi_near_duplicate()
    test_local_queries_distinct()
    test_build_pool_masking()
    test_all_variants_ddp_grad_coverage()
    print("\nALL SELFTESTS PASSED.")
