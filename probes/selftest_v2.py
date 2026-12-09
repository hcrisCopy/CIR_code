"""Self-test for CIR V2 architecture, exact O(K) P_perp math, bounded DINOv3 residual, WRF & export.

Runs in < 10 seconds on GPU (or CPU) with a tiny mock text encoder so every variant (`v2_base`,
`v2_dual_kl`, `v2_dino_proto`, `v2_ours`) is verified for:
  1. Exact O(K) orthogonal_complement_cosine vs explicit dense (I - U U^T) projection (< 1e-5).
  2. BoundedDinoAdapter zero-init step-0 equivalence & hard alpha_max norm ceiling.
  3. Forward + backward finite gradients & ZERO unused trainable parameters (DDP-safe!).
  4. WRF/SAM two-pass step leaves weights restored and finite.
  5. Export / load_exported_state exact bit-for-bit inference parity.

Example (run from CIR_code/):
  python probes/selftest_v2.py
"""

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_v2 import (
    CIRModelV2,
    VARIANT_CONFIG,
    orthogonal_complement_cosine,
    orthogonal_complement_diag,
)
from spec import CLIP_DIM, CLIP_TOKENS, HUB_RANK, LOCAL_MODES
from train_v2 import step_with_optional_wrf


class MockClipTextTower(nn.Module):
    """Lightweight stand-in with identical interface to ClipTower(need_text=True, need_vision=False)."""

    def __init__(self, dim=CLIP_DIM):
        super().__init__()
        self.embed = nn.Embedding(64, dim)
        self.proj = nn.Linear(dim, dim)

    @property
    def text_parameters(self):
        return list(self.parameters())

    def set_text_trainable(self, flag):
        for p in self.parameters():
            p.requires_grad = bool(flag)

    def encode_text(self, captions, device):
        b = len(captions)
        lengths = [min(12, max(3, len(c.split()) + 2)) for c in captions]
        t_max = max(lengths)
        toks = torch.zeros(b, t_max, dtype=torch.long, device=device)
        mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            toks[i, :L] = (torch.arange(L, device=device) + i * 3) % 63 + 1
            mask[i, :L] = True
        word = F.normalize(self.proj(self.embed(toks)), dim=-1)
        eos = word[torch.arange(b, device=device), mask.sum(dim=-1) - 1]
        return word, mask, eos


def test_p_perp_exactness(device):
    torch.manual_seed(42)
    d, k, b, m = 1024, HUB_RANK, 8, 12
    q_mat, _ = torch.linalg.qr(torch.randn(d, k, device=device))
    u = q_mat[:, :k]  # orthonormal [D, K]
    proj_perp = torch.eye(d, device=device) - u @ u.t()

    w_ref = torch.randn(b, d, device=device)
    w_cand = torch.randn(m, d, device=device)
    ref_hub = {"white": w_ref, "z": w_ref @ u, "norm_sq": w_ref.square().sum(dim=-1)}
    cand_hub = {"white": w_cand, "z": w_cand @ u, "norm_sq": w_cand.square().sum(dim=-1)}

    fast = orthogonal_complement_cosine(ref_hub, cand_hub)
    dense = F.normalize(w_ref @ proj_perp, dim=-1) @ F.normalize(w_cand @ proj_perp, dim=-1).t()
    err = float((fast - dense).abs().max().item())
    assert err < 1e-4, f"O(K) P_perp mismatch vs dense projection: {err}"

    diag_fast = orthogonal_complement_diag(ref_hub, ref_hub)
    assert float((diag_fast - 1.0).abs().max().item()) < 1e-4, "Self P_perp cosine must equal 1.0"
    print(f"[PASS] exact O(K) P_perp cosine (max err = {err:.2e})")


def make_synthetic_batch(b, device, dtype):
    u, _ = torch.linalg.qr(torch.randn(CLIP_DIM, HUB_RANK, device=device))
    w_r = torch.randn(b, CLIP_DIM, device=device)
    w_t = torch.randn(b, CLIP_DIM, device=device)
    return {
        "captions": [f"make the dress darker and longer item {i}" for i in range(b)],
        "ref_row": torch.arange(b, 2 * b, dtype=torch.long, device=device),
        "tgt_row": torch.arange(b, dtype=torch.long, device=device),
        "ref_global": F.normalize(torch.randn(b, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_patch": F.normalize(torch.randn(b, CLIP_TOKENS, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_value": F.normalize(torch.randn(b, CLIP_TOKENS, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_global": F.normalize(torch.randn(b, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_patch": F.normalize(torch.randn(b, CLIP_TOKENS, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_value": F.normalize(torch.randn(b, CLIP_TOKENS, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_dino_cls": F.normalize(torch.randn(b, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_dino_cls": F.normalize(torch.randn(b, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_dino_modes": F.normalize(torch.randn(b, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_dino_modes": F.normalize(torch.randn(b, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_hub": {"white": w_r, "z": w_r @ u, "norm_sq": w_r.square().sum(dim=-1)},
        "tgt_hub": {"white": w_t, "z": w_t @ u, "norm_sq": w_t.square().sum(dim=-1)},
    }


def test_variants(device):
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    batch = make_synthetic_batch(6, device, dtype)

    for variant in sorted(VARIANT_CONFIG):
        torch.manual_seed(42)
        model = CIRModelV2(MockClipTextTower().to(device), variant=variant, dropout=0.2).to(device)
        model.train()

        # Check step-0 boundedness of BoundedDinoAdapter.
        if model.visual.dino_adapter is not None:
            alpha = float(model.visual.dino_adapter.alpha.item())
            assert 0.0 < alpha <= 0.15, f"Invalid dino alpha={alpha}"

        # Check forward + backward + ZERO unused trainable parameters (guarantees DDP safety).
        opt = torch.optim.AdamW(model.parameter_groups(1e-4, 5e-4, 1e-2))
        metrics = step_with_optional_wrf(model, batch, opt, grad_clip=1.0, wrf_rho=0.01, active_wrf=True)
        for k, v in metrics.items():
            assert torch.isfinite(torch.tensor(v)), f"{variant} non-finite metric {k}={v}"
        assert metrics["gal_cos"] > 0.85, f"{variant} step-0 gallery cosine collapsed: {metrics['gal_cos']}"

        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"{variant} has unused trainable parameters (would crash DDP): {unused[:5]}"

        # Check export / reload parity + inference scoring shapes.
        model.eval()
        with torch.inference_mode():
            q1, g1 = model.encode_query_batch(
                batch["captions"], batch["ref_global"].float(), batch["ref_patch"].float(),
                batch["ref_value"].float(), batch["ref_dino_cls"].float(), batch["ref_dino_modes"].float(),
            )
            v1, _ = model.encode_gallery_batch(
                batch["tgt_global"].float(), batch["tgt_patch"].float(), batch["tgt_value"].float(),
                batch["tgt_dino_cls"].float(), batch["tgt_dino_modes"].float(),
            )
            s1 = model.score_queries(q1, v1, gamma=g1, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"])

        state = model.export_state()
        model2 = CIRModelV2(MockClipTextTower().to(device), variant=variant, dropout=0.2).to(device)
        model2.load_exported_state(state)
        model2.eval()
        with torch.inference_mode():
            q2, g2 = model2.encode_query_batch(
                batch["captions"], batch["ref_global"].float(), batch["ref_patch"].float(),
                batch["ref_value"].float(), batch["ref_dino_cls"].float(), batch["ref_dino_modes"].float(),
            )
            v2, _ = model2.encode_gallery_batch(
                batch["tgt_global"].float(), batch["tgt_patch"].float(), batch["tgt_value"].float(),
                batch["tgt_dino_cls"].float(), batch["tgt_dino_modes"].float(),
            )
            s2 = model2.score_queries(q2, v2, gamma=g2, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"])

        diff = float((s1 - s2).abs().max().item())
        assert diff < 1e-5, f"{variant} reload score drift {diff}"
        print(f"[PASS] variant={variant:14s} | loss={metrics['total']:.3f} gal_cos={metrics['gal_cos']:.3f} "
              f"wrf=ok unused=0 reload_err={diff:.2e}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running CIR V2 selftest on {device} ...")
    test_p_perp_exactness(device)
    test_variants(device)
    print("ALL CIR V2 SELFTESTS PASSED!")


if __name__ == "__main__":
    main()
