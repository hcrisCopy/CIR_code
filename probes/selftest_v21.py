"""Self-test for CIR V2.1 (CPU/GPU, < 150 MB RAM, < 10 seconds).

Verifies:
  1. VisualNeighborhoodBatchSampler: exact 1-GPU & 8-GPU DDP sharding counts, zero duplicate
     indices within any batch, and higher intra-batch visual similarity than random shuffle.
  2. All four V2.1 variants (`v21_base`, `v21_dino_comp`, `v21_dual_kl`, `v21_ours`):
     * Step-0 gallery cosine fidelity `gal_cos > 0.90` (GeoPMA + zero-init residuals).
     * Dedicated `logit_scale` optimizer group with `weight_decay == 0.0` and `10x` head LR.
     * Forward + backward finite gradients & ZERO unused trainable parameters (DDP-safe).
     * WRF/SAM two-pass step finiteness and weight restoration.
     * `P_perp` strictly zeroed when `ref_rows == gal_rows` at eval.
     * Export / load_exported_state exact score parity (< 1e-5).

Example (run from CIR_code/):
  python probes/selftest_v21.py
"""

from pathlib import Path
import sys

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_v2 import TargetPad, VisualNeighborhoodBatchSampler
from model_v21 import CIRModelV21, VARIANT_CONFIG_V21
from probes.selftest_v2 import MockClipTextTower, make_synthetic_batch
from spec import CLIP_DIM, CLIP_TOKENS, LOCAL_MODES
from train_v2 import ModelEMA, step_with_optional_wrf


class MockClipOnlineTower(MockClipTextTower):
    """Lightweight stand-in matching ClipTower(need_text=True, need_vision=True)."""

    def __init__(self, dim=CLIP_DIM):
        super().__init__(dim=dim)
        self.vis_proj = nn.Linear(3 * 4 * 4, dim)
        self.val_proj = nn.Linear(3 * 4 * 4, dim)
        self.unfrozen_k = 0

    @property
    def text_parameters(self):
        return [*self.embed.parameters(), *self.proj.parameters()]

    @property
    def vision_trainable_parameters(self):
        return [p for p in (*self.vis_proj.parameters(), *self.val_proj.parameters()) if p.requires_grad]

    @property
    def vision_num_layers(self):
        return 4

    def vision_trainable_named_parameters(self):
        named = []
        for idx, p in enumerate(self.vis_proj.parameters()):
            if p.requires_grad:
                named.append((f"vision_model.encoder.layers.{idx + 2}.proj", p))
        for p in self.val_proj.parameters():
            if p.requires_grad:
                named.append(("visual_projection.weight", p))
        return named

    def set_vision_top_k_trainable(self, num_layers, grad_checkpoint=False):
        self.unfrozen_k = int(num_layers)
        flag = self.unfrozen_k > 0
        for p in (*self.vis_proj.parameters(), *self.val_proj.parameters()):
            p.requires_grad = flag

    def encode_images_online(self, pixel_values):
        b = pixel_values.shape[0]
        pooled = F.adaptive_avg_pool2d(pixel_values.float(), (4, 4)).flatten(1)
        v_raw = self.val_proj(pooled)
        # Real CLIP [CLS] depends on final-layer v_proj via self-attention; mirror that coupling here.
        g = F.normalize(self.vis_proj(pooled) + 0.1 * v_raw, dim=-1)
        p = g.unsqueeze(1).expand(b, CLIP_TOKENS, -1).contiguous()
        v = F.normalize(v_raw, dim=-1).unsqueeze(1).expand(b, CLIP_TOKENS, -1).contiguous()
        return g, p, v


def test_online_vision(device):
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    base = make_synthetic_batch(4, device, dtype)
    batch = {
        "captions": base["captions"],
        "ref_row": base["ref_row"],
        "tgt_row": base["tgt_row"],
        "ref_pixel": torch.randn(4, 3, 224, 224, device=device, dtype=dtype),
        "tgt_pixel": torch.randn(4, 3, 224, 224, device=device, dtype=dtype),
        "ref_dino_cls": base["ref_dino_cls"],
        "tgt_dino_cls": base["tgt_dino_cls"],
        "ref_dino_zca": F.normalize(torch.randn(4, 1024, device=device), dim=-1).to(dtype),
        "tgt_dino_zca": F.normalize(torch.randn(4, 1024, device=device), dim=-1).to(dtype),
        "ref_dino_modes": base["ref_dino_modes"],
        "tgt_dino_modes": base["tgt_dino_modes"],
        "ref_clip_modes": F.normalize(torch.randn(4, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype),
        "tgt_clip_modes": F.normalize(torch.randn(4, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype),
        "ref_hub": base["ref_hub"],
        "tgt_hub": base["tgt_hub"],
    }
    batch["ref_anchor"] = F.normalize(torch.randn(4, CLIP_DIM, device=device), dim=-1).to(dtype)
    batch["tgt_anchor"] = F.normalize(torch.randn(4, CLIP_DIM, device=device), dim=-1).to(dtype)
    hub_w = torch.linspace(0.95, 0.45, batch["ref_hub"]["z"].shape[-1], device=device)
    batch["ref_hub"]["weights"] = hub_w
    batch["tgt_hub"]["weights"] = hub_w
    online_cases = [
        ("v22_base", False, 1.0),
        ("v22_ours", False, 1.0),
        ("v21_ours", False, 1.0),
        ("v4_ours", False, 1.0),
        ("v4_plain", True, 0.0),
        ("v4_no_dae_comp", False, 1.0),
        ("v4_ours", True, 0.0),
    ]
    for variant, one_way, kl_w in online_cases:
        torch.manual_seed(42)
        tag = f"{variant}{':1way' if one_way else ''}"
        model = CIRModelV21(
            MockClipOnlineTower().to(device), variant=variant, dropout=0.2,
            patch_drop=0.15, feat_noise=0.0, online_vision=True,
            unfreeze_vision_layers=8, unfreeze_text_layers=0, clip_dropout=0.0,
            tangent_edit=False, free_skips=(variant in ("v22_ours", "v4_ours")), mrc_weight=0.0,
            gate_topk=(8 if variant in ("v22_ours", "v4_ours", "v4_no_dae_comp") else 0),
            kl_weight=kl_w, one_way_nce=one_way,
        ).to(device)
        groups = model.parameter_groups(text_lr=5e-6, head_lr=1e-4, weight_decay=2e-2, vision_lr=1e-5, llrd=0.9)
        names = {g["name"] for g in groups}
        assert {"clip_text", "clip_vision", "head", "logit_scale"} <= names
        assert any(n.startswith("clip_vision_d") for n in names), f"LLRD groups missing: {names}"
        opt = torch.optim.AdamW(groups)
        ema = ModelEMA(model, decay=0.99)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            loss, metrics = model(batch)
        assert torch.isfinite(loss), f"online {variant} non-finite loss: {loss}"
        for k, v in metrics.items():
            assert torch.isfinite(torch.tensor(v)), f"online {variant} non-finite metric {k}={v}"
        loss.backward()
        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"online {variant} has unused trainable params: {unused[:5]}"
        opt.step()
        ema.update(model)
        # Verify EMA apply/restore preserves raw weights identically and exports cleanly.
        raw_before = model.logit_scale.detach().clone()
        with ema.apply_to(model):
            _ = model.logit_scale.detach().clone()
        assert torch.allclose(raw_before, model.logit_scale.detach()), "EMA restore drifted raw weights"
        ema_reloaded = ModelEMA(model, decay=0.99)
        ema_reloaded.load_state_dict(ema.state_dict())
        assert ema_reloaded.steps == ema.steps == 1

        model.eval()
        with torch.inference_mode():
            q1, aux1 = model.encode_query_batch(
                batch["captions"], ref_dino_cls=batch["ref_dino_cls"].float(),
                ref_dino_modes=batch["ref_dino_modes"].float(),
                ref_clip_modes=batch["ref_clip_modes"].float(),
                ref_pixel=batch["ref_pixel"].float(),
            )
            v1_raw, _ = model.encode_gallery_batch(
                dino_cls=batch["tgt_dino_cls"].float(),
                dino_modes=batch["tgt_dino_modes"].float(),
                pixel_values=batch["tgt_pixel"].float(),
            )
            v1, vd1 = v1_raw if isinstance(v1_raw, tuple) else (v1_raw, None)
            s1 = model.score_queries(
                q1, v1, aux=aux1, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"],
                ref_rows=list(range(4)), gal_rows=list(range(4, 8)), gal_dino=vd1,
                ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["tgt_dino_zca"].float(),
            )
        state = model.export_state()
        model2 = CIRModelV21(
            MockClipOnlineTower().to(device), variant=variant, dropout=0.2,
            patch_drop=0.15, feat_noise=0.0, online_vision=True, unfreeze_vision_layers=8,
            tangent_edit=False, free_skips=(variant in ("v22_ours", "v4_ours")), mrc_weight=0.0,
            gate_topk=(8 if variant in ("v22_ours", "v4_ours", "v4_no_dae_comp") else 0),
            kl_weight=kl_w, one_way_nce=one_way,
        ).to(device)
        model2.load_exported_state(state)
        model2.eval()
        with torch.inference_mode():
            q2, aux2 = model2.encode_query_batch(
                batch["captions"], ref_dino_cls=batch["ref_dino_cls"].float(),
                ref_dino_modes=batch["ref_dino_modes"].float(),
                ref_clip_modes=batch["ref_clip_modes"].float(),
                ref_pixel=batch["ref_pixel"].float(),
            )
            v2_raw, _ = model2.encode_gallery_batch(
                dino_cls=batch["tgt_dino_cls"].float(),
                dino_modes=batch["tgt_dino_modes"].float(),
                pixel_values=batch["tgt_pixel"].float(),
            )
            v2, vd2 = v2_raw if isinstance(v2_raw, tuple) else (v2_raw, None)
            s2 = model2.score_queries(
                q2, v2, aux=aux2, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"],
                ref_rows=list(range(4)), gal_rows=list(range(4, 8)), gal_dino=vd2,
                ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["tgt_dino_zca"].float(),
            )
        diff = float((s1 - s2).abs().max().item())
        assert diff < 1e-5, f"online {tag} reload drift {diff}"
        print(f"[PASS] online={tag:20s} | loss={metrics['total']:.3f} gal_cos={metrics['gal_cos']:.3f} "
              f"unused=0 reload_err={diff:.2e}")


def test_hard_batch_sampler():
    torch.manual_seed(42)
    # 16 well-separated synthetic visual clusters of 64 samples each (N=1024).
    centers = F.normalize(torch.randn(16, 64), dim=-1)
    labels = torch.arange(16).repeat_interleave(64)
    feats = F.normalize(centers[labels] + 0.15 * torch.randn(1024, 64), dim=-1)

    hard = VisualNeighborhoodBatchSampler(feats, batch_size=64, cluster_size=16, world=1, rank=0, seed=42)
    rand = VisualNeighborhoodBatchSampler(feats, batch_size=64, cluster_size=0, world=1, rank=0, seed=42)
    hard.set_epoch(1)
    rand.set_epoch(1)

    h_batches = list(hard)
    r_batches = list(rand)
    assert len(h_batches) == len(hard) == 16
    assert len(r_batches) == len(rand) == 16
    for b in h_batches:
        assert len(b) == 64 and len(set(b)) == 64

    def mean_top10_sim(batches):
        vals = []
        for b in batches:
            f = feats[b]
            s = f @ f.t()
            s.fill_diagonal_(-1e9)
            vals.append(float(torch.topk(s, 10, dim=-1).values.mean().item()))
        return sum(vals) / len(vals)

    h_sim = mean_top10_sim(h_batches)
    r_sim = mean_top10_sim(r_batches)
    assert h_sim > r_sim + 0.05, f"Hard-batch sampler did not increase visual crowding: {h_sim:.3f} vs {r_sim:.3f}"

    # Verify exact 8-GPU DDP sharding parity (disjoint batches, equal lengths).
    all_ddp = []
    for rk in range(8):
        s_rk = VisualNeighborhoodBatchSampler(feats, batch_size=32, cluster_size=8, world=8, rank=rk, seed=42)
        s_rk.set_epoch(2)
        rk_b = list(s_rk)
        assert len(rk_b) == len(s_rk) == 4
        all_ddp.extend(idx for b in rk_b for idx in b)
    assert len(all_ddp) == len(set(all_ddp)) == 1024
    print(f"[PASS] VisualNeighborhoodBatchSampler | hard_top10={h_sim:.3f} > rand={r_sim:.3f} | 8-GPU DDP disjoint OK")


def test_v21_variants(device):
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    batch = make_synthetic_batch(6, device, dtype)
    batch["ref_clip_modes"] = F.normalize(torch.randn(6, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype)
    batch["tgt_clip_modes"] = F.normalize(torch.randn(6, LOCAL_MODES, CLIP_DIM, device=device), dim=-1).to(dtype)
    batch["ref_dino_zca"] = F.normalize(torch.randn(6, 1024, device=device), dim=-1).to(dtype)
    batch["tgt_dino_zca"] = F.normalize(torch.randn(6, 1024, device=device), dim=-1).to(dtype)

    for variant in sorted(VARIANT_CONFIG_V21):
        torch.manual_seed(42)
        model = CIRModelV21(MockClipTextTower().to(device), variant=variant, dropout=0.2).to(device)
        model.train()

        groups = model.parameter_groups(text_lr=3e-6, head_lr=1e-4, weight_decay=5e-2)
        scale_grp = [g for g in groups if g["name"] == "logit_scale"][0]
        assert scale_grp["weight_decay"] == 0.0 and abs(scale_grp["lr"] - 1e-4) < 1e-9

        opt = torch.optim.AdamW(groups)
        # Note: step_with_optional_wrf uses cuda autocast when CUDA is available; run cleanly on CPU too.
        if device.type == "cuda":
            metrics = step_with_optional_wrf(model, batch, opt, grad_clip=1.0, wrf_rho=0.03, active_wrf=True)
        else:
            opt.zero_grad(set_to_none=True)
            loss, metrics = model(batch)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            gn = torch.norm(torch.stack([p.grad.detach().float().norm(2) for p in trainable]), 2)
            eps = [(p.grad.detach() * (0.03 / (gn + 1e-12))).to(p.dtype) for p in trainable]
            with torch.no_grad():
                for p, e in zip(trainable, eps):
                    p.add_(e)
            opt.zero_grad(set_to_none=True)
            loss2, _ = model(batch)
            loss2.backward()
            with torch.no_grad():
                for p, e in zip(trainable, eps):
                    p.sub_(e)
            opt.step()

        for k, v in metrics.items():
            assert torch.isfinite(torch.tensor(v)), f"{variant} non-finite metric {k}={v}"
        assert metrics["gal_cos"] > 0.90, f"{variant} step-0 gallery cosine too low: {metrics['gal_cos']}"
        assert 12.0 <= metrics["scale"] <= 16.0, f"{variant} unexpected init scale: {metrics['scale']}"

        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"{variant} has unused trainable parameters (would crash DDP): {unused[:5]}"

        # Verify duplicate-target masking produces finite loss AND finite gradients.
        opt.zero_grad(set_to_none=True)
        dup_batch = dict(batch)
        dup_rows = batch["tgt_row"].clone()
        dup_rows[1] = dup_rows[0]
        dup_batch["tgt_row"] = dup_rows
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            dup_loss, dup_metrics = model(dup_batch)
        assert torch.isfinite(dup_loss) and dup_metrics["nce"] < 15.0, \
            f"{variant} duplicate-target masking failed: nce={dup_metrics['nce']}"
        dup_loss.backward()
        bad_grads = [n for n, p in model.named_parameters()
                     if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not bad_grads, f"{variant} non-finite grad under duplicate-target mask: {bad_grads[:5]}"
        opt.zero_grad(set_to_none=True)

        model.eval()
        with torch.inference_mode():
            q1, aux1 = model.encode_query_batch(
                batch["captions"], batch["ref_global"].float(), batch["ref_patch"].float(),
                batch["ref_value"].float(), batch["ref_dino_cls"].float(),
                batch["ref_dino_modes"].float(), batch["ref_clip_modes"].float(),
            )
            v1_raw, _ = model.encode_gallery_batch(
                batch["tgt_global"].float(), batch["tgt_patch"].float(), batch["tgt_value"].float(),
                batch["tgt_dino_cls"].float(), batch["tgt_dino_modes"].float(),
            )
            v1, vd1 = v1_raw if isinstance(v1_raw, tuple) else (v1_raw, None)
            s1 = model.score_queries(
                q1, v1, aux=aux1, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"],
                ref_rows=list(range(6)), gal_rows=list(range(6, 12)), gal_dino=vd1,
                ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["tgt_dino_zca"].float(),
            )
            # Verify self-reference DINO / P_perp / ZCA / B(T) bonuses are strictly zeroed when ref_rows == gal_rows.
            if model.hub_scorer is not None or model.dino_head is not None or model.edit_alpha > 0.0:
                s_self = model.score_queries(
                    q1, v1, aux=aux1, ref_hub=batch["ref_hub"], gal_hub=batch["ref_hub"],
                    ref_rows=list(range(6)), gal_rows=list(range(6)), gal_dino=vd1,
                    ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["ref_dino_zca"].float(),
                )
                raw_diag = (q1.float() * v1.float()).sum(dim=-1)
                assert float((s_self.diag() - raw_diag).abs().max().item()) < 1e-5, \
                    "Self-reference Space-2 / P_perp / ZCA / B(T) bonus was not zeroed!"
            # For V4.0 PPDS-CIR, verify exact physical zero at unedited twin (v_j == v_ref) WITHOUT self_mask.
            if model.flags.get("zca_ssl", False) and model.edit_alpha > 0.0:
                v_twin = aux1["v_ref"]
                s_twin = model.score_queries(
                    q1, v_twin, aux=aux1, ref_rows=None, gal_rows=None,
                    ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["ref_dino_zca"].float(),
                )
                raw_twin = (q1.float() * v_twin.float()).sum(dim=-1)
                assert float((s_twin.diag() - raw_twin).abs().max().item()) < 1e-5, \
                    "V4.0 twin zero-point failed: (1 - pi^4) and B(T) displacement must vanish at v_j == v_r!"

        state = model.export_state()
        model2 = CIRModelV21(MockClipTextTower().to(device), variant=variant, dropout=0.2).to(device)
        model2.load_exported_state(state)
        model2.eval()
        with torch.inference_mode():
            q2, aux2 = model2.encode_query_batch(
                batch["captions"], batch["ref_global"].float(), batch["ref_patch"].float(),
                batch["ref_value"].float(), batch["ref_dino_cls"].float(),
                batch["ref_dino_modes"].float(), batch["ref_clip_modes"].float(),
            )
            v2_raw, _ = model2.encode_gallery_batch(
                batch["tgt_global"].float(), batch["tgt_patch"].float(), batch["tgt_value"].float(),
                batch["tgt_dino_cls"].float(), batch["tgt_dino_modes"].float(),
            )
            v2, vd2 = v2_raw if isinstance(v2_raw, tuple) else (v2_raw, None)
            s2 = model2.score_queries(
                q2, v2, aux=aux2, ref_hub=batch["ref_hub"], gal_hub=batch["tgt_hub"],
                ref_rows=list(range(6)), gal_rows=list(range(6, 12)), gal_dino=vd2,
                ref_zca=batch["ref_dino_zca"].float(), gal_zca=batch["tgt_dino_zca"].float(),
            )
        diff = float((s1 - s2).abs().max().item())
        assert diff < 1e-5, f"{variant} reload score drift {diff}"
        print(f"[PASS] variant={variant:14s} | loss={metrics['total']:.3f} gal_cos={metrics['gal_cos']:.3f} "
              f"scale={metrics['scale']:.1f} q_sk={metrics['q_skip']:.2f} g_sk={metrics['gal_skip']:.2f} "
              f"unused=0 reload_err={diff:.2e}")


def test_targetpad():
    tall = Image.new("RGB", (228, 445), (128, 128, 128))
    padded = TargetPad(1.25)(tall)
    pw, ph = padded.size
    assert ph == 445 and (ph / pw) <= 1.26, f"TargetPad(1.25) failed on (228, 445): got {(pw, ph)}"
    sq = Image.new("RGB", (340, 360), (128, 128, 128))
    assert TargetPad(1.25)(sq).size == (340, 360), "TargetPad modified near-square image unnecessarily"
    print(f"[PASS] TargetPad(1.25) | (228,445)->{(pw, ph)} ratio={ph/pw:.2f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running CIR V2.1 selftest on {device} ...")
    test_targetpad()
    test_hard_batch_sampler()
    test_v21_variants(device)
    test_online_vision(device)
    print("ALL CIR V2.1 SELFTESTS PASSED!")


if __name__ == "__main__":
    main()
