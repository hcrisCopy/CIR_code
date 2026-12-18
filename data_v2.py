"""Offline memmap feature store and PyTorch datasets for CIR V2.

Loads already-extracted frozen features from ../CIR_data/assets/<dataset>/:
  * global/<split>/{global.f16, cls.f16}           in-memory unit vectors
  * raw/<split>/cpatch.f16                         memmap [N, 256, 1024] float16
  * value/<split>/cvalue.f16                       memmap [N, 256, 1024] float16
  * derived/<split>/umode_d.f16                    memmap [N, 12, 1024]  float16 (optional)
  * derived/hub_svd.pt + dino_hub_coords_<split>.pt  in-memory hub tensors (optional)

Every index alignment is strictly asserted; any mismatch raises immediately.
"""

from collections import OrderedDict
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

import assets
from derive import coords_path, hub_path
from spec import CLIP_RESOLUTION

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class TargetPad:
    """Pad tall/wide images down to a target aspect ratio before square resize/crop.

    Matches the standard CIR preprocessing (CLIP4CIR / TIP26-COMBINER) so 1:2 portrait FashionIQ
    dress images keep their neckline, sleeves, and skirt hem intact instead of losing 50% to CenterCrop.
    """

    def __init__(self, target_ratio=1.25):
        self.target_ratio = float(target_ratio)

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / max(1, min(w, h))
        if actual_ratio <= self.target_ratio:
            return image
        scaled_max = max(w, h) / self.target_ratio
        hp = max(int((scaled_max - w) / 2), 0)
        vp = max(int((scaled_max - h) / 2), 0)
        return TF.pad(image, [hp, vp, hp, vp], 0, "constant")


def build_clip_transform(is_train=False):
    """CIR-standard CLIP-ViT-H-14 transform with TargetPad(1.25).

    Preserves full garment silhouettes (especially 1:2 portrait dresses) while giving mild
    scale/position jitter during training without horizontal flip or color jitter.
    """
    if is_train:
        return transforms.Compose([
            TargetPad(1.25),
            transforms.RandomResizedCrop(
                CLIP_RESOLUTION,
                scale=(0.90, 1.0),
                ratio=(0.92, 1.08),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
    return transforms.Compose([
        TargetPad(1.25),
        transforms.Resize(CLIP_RESOLUTION, interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(CLIP_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def load_hub(assets_root, dataset, basis="static"):
    """Load whitening matrices, top-K cross-covariance basis, and tau0 init."""
    path = hub_path(assets_root, dataset)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python derive.py --dataset {dataset} --what hub` first."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if basis not in payload:
        raise KeyError(f"{path} has no basis {basis!r}; rebuild with --clean.")
    entry = payload[basis]
    return {
        "mu_H": payload["mu_H"].float(),
        "W_H": payload["W_H"].float(),
        "mu_D": payload["mu_D"].float(),
        "W_D": payload["W_D"].float(),
        "U_H": entry["U_H"].float(),
        "U_D": entry["U_D"].float(),
        "sigma": entry["sigma"].float(),
        "tau0": float(entry["tau0"]),
        "basis": basis,
        "config": payload["config"],
    }


def zca_cache_path(assets_root, dataset, ssl_field="cls", eps=0.05):
    """Canonical path for train-only single-vector ZCA whitening parameters."""
    eps_tag = f"{float(eps):g}".replace(".", "p")
    return assets.stage_dir(assets_root, dataset, "derived") / f"zca_{ssl_field}_e{eps_tag}.pt"


def fit_or_load_cls_zca(assets_root, dataset, eps=0.05, ssl_field="cls"):
    """Fit or load regularized ZCA whitening strictly on train global/train/<ssl_field>.f16.

    Zero validation/test leakage: uses only the source dataset's training images.
    Computes in <0.5s on CPU and caches atomically under derived/.
    """
    cache_file = zca_cache_path(assets_root, dataset, ssl_field=ssl_field, eps=eps)
    tr_dir = assets.split_dir(assets_root, dataset, "global", "train")
    tr_ids = assets.read_index(tr_dir)
    if cache_file.is_file():
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        if (
            payload.get("ssl_field") == ssl_field
            and abs(float(payload.get("eps", -1.0)) - float(eps)) < 1e-9
            and int(payload.get("train_count", -1)) == len(tr_ids)
        ):
            return payload["mu"].float(), payload["W"].float()

    x_raw = np.array(assets.open_rows(tr_dir, ssl_field, len(tr_ids)), dtype=np.float32)
    x = F.normalize(torch.from_numpy(x_raw), dim=-1)
    mu = x.mean(dim=0, keepdim=True)
    xc = x - mu
    cov = (xc.t() @ xc) / max(1, x.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov.double())
    evals = evals.clamp_min(0.0)
    lam = float(eps) * float(evals.mean().item())
    inv_sqrt = (evals + lam).rsqrt()
    w = ((evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()).float()
    mu_vec = mu.squeeze(0).float()

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
    torch.save({
        "dataset": dataset,
        "ssl_field": ssl_field,
        "eps": float(eps),
        "train_count": len(tr_ids),
        "mu": mu_vec,
        "W": w,
    }, tmp_file)
    tmp_file.replace(cache_file)
    return mu_vec, w


class V2SplitStore:
    """Validated offline feature tables for one dataset split."""

    def __init__(self, assets_root, dataset, split, *, need_clip_cache=True, need_dino_cls=False,
                 need_dino_modes=False, need_clip_modes=False, need_hub=False, basis="static",
                 hub_dataset=None, need_zca=False, zca_dataset=None, zca_eps=0.05, ssl_field="cls"):
        self.assets_root = Path(assets_root)
        self.dataset = dataset
        self.hub_dataset = hub_dataset or dataset
        self.zca_dataset = zca_dataset or dataset
        self.zca_eps = float(zca_eps)
        self.ssl_field = str(ssl_field)
        self.split = split
        self.need_clip_cache = bool(need_clip_cache)
        self.need_dino_cls = bool(need_dino_cls)
        self.need_dino_modes = bool(need_dino_modes)
        self.need_clip_modes = bool(need_clip_modes)
        self.need_hub = bool(need_hub)
        self.need_zca = bool(need_zca)
        self.basis = basis

        self.global_dir = assets.split_dir(assets_root, dataset, "global", split)
        self.raw_dir = assets.split_dir(assets_root, dataset, "raw", split)
        self.value_dir = assets.split_dir(assets_root, dataset, "value", split)
        self.derived_dir = assets.split_dir(assets_root, dataset, "derived", split)

        self.ids = assets.read_index(self.global_dir)
        self.count = len(self.ids)
        self.row_of = assets.row_of(self.ids)

        if self.need_clip_cache:
            if assets.read_index(self.raw_dir) != self.ids:
                raise ValueError(f"{self.raw_dir}/index.json differs from global assets.")
            if assets.read_index(self.value_dir) != self.ids:
                raise ValueError(f"{self.value_dir}/index.json differs from global assets.")
            # Validate flat file byte sizes eagerly on main process so errors surface before training.
            _ = assets.open_rows(self.raw_dir, "cpatch", self.count)
            _ = assets.open_rows(self.value_dir, "cvalue", self.count)

        if (self.need_dino_modes or self.need_clip_modes) and assets.read_index(self.derived_dir) != self.ids:
            raise ValueError(f"{self.derived_dir}/index.json differs from global assets.")
        if self.need_dino_modes:
            _ = assets.open_rows(self.derived_dir, "umode_d", self.count)
        if self.need_clip_modes:
            _ = assets.open_rows(self.derived_dir, "umode_c", self.count)

        # Keep compact global vectors in RAM (~90 MB max).
        g_raw = np.array(assets.open_rows(self.global_dir, "global", self.count), dtype=np.float32)
        self.clip_global = F.normalize(torch.from_numpy(g_raw), dim=-1)

        self.dino_cls = None
        if self.need_dino_cls or self.need_dino_modes or self.need_hub or self.need_zca:
            d_raw = np.array(assets.open_rows(self.global_dir, self.ssl_field, self.count), dtype=np.float32)
            self.dino_cls = F.normalize(torch.from_numpy(d_raw), dim=-1)

        self.dino_zca = None
        if self.need_zca:
            zca_mu, zca_w = fit_or_load_cls_zca(
                self.assets_root, self.zca_dataset, eps=self.zca_eps, ssl_field=self.ssl_field,
            )
            self.dino_zca = F.normalize((self.dino_cls - zca_mu) @ zca_w, dim=-1)

        self.white_d, self.z, self.norm_sq, self.hub_sigma = None, None, None, None
        if self.need_hub:
            hub = load_hub(assets_root, self.hub_dataset, basis=basis)
            self.hub_sigma = hub["sigma"].float().clamp(0.0, 1.0)
            c_path = coords_path(assets_root, dataset, split)
            if not c_path.is_file():
                extra = f" --hub-dataset {self.hub_dataset}" if self.hub_dataset != dataset else ""
                raise FileNotFoundError(
                    f"Missing {c_path}. Run `python derive.py --dataset {dataset} "
                    f"--what coords --split {split}{extra} --basis {basis}` first."
                )
            coords = torch.load(c_path, map_location="cpu", weights_only=False)
            if coords["ids"] != self.ids:
                raise ValueError(f"{c_path} lists different images than global assets.")
            saved_basis = coords.get("config", {}).get("basis")
            if saved_basis is not None and saved_basis != basis:
                raise ValueError(f"{c_path} built with basis={saved_basis!r}, expected {basis!r}.")
            saved_hub_ds = coords.get("config", {}).get("hub_dataset", dataset)
            if saved_hub_ds != self.hub_dataset:
                raise ValueError(
                    f"{c_path} was projected with hub_dataset={saved_hub_ds!r}, "
                    f"expected {self.hub_dataset!r}. Rebuild with --clean."
                )
            self.z = coords["z"].float()
            self.norm_sq = coords["norm_sq"].float()
            self.white_d = (self.dino_cls - hub["mu_D"]) @ hub["W_D"]
            if not torch.allclose(self.norm_sq, self.white_d.square().sum(-1), rtol=2e-2, atol=2e-2):
                raise ValueError(f"{c_path} norm_sq disagrees with whitened DINOv3 norms.")

        # Lazy per-process memmap handles for safe DataLoader multiprocessing.
        self._cpatch = None
        self._cvalue = None
        self._umode_d = None
        self._umode_c = None

    def _ensure_memmaps(self):
        if self.need_clip_cache and self._cpatch is None:
            self._cpatch = assets.open_rows(self.raw_dir, "cpatch", self.count)
            self._cvalue = assets.open_rows(self.value_dir, "cvalue", self.count)
        if self.need_dino_modes and self._umode_d is None:
            self._umode_d = assets.open_rows(self.derived_dir, "umode_d", self.count)
        if self.need_clip_modes and self._umode_c is None:
            self._umode_c = assets.open_rows(self.derived_dir, "umode_c", self.count)

    def read_dino_item(self, row_idx):
        self._ensure_memmaps()
        item = {}
        if self.dino_cls is not None:
            item["dino_cls"] = self.dino_cls[row_idx]
        if self.dino_zca is not None:
            item["dino_zca"] = self.dino_zca[row_idx]
        if self.need_dino_modes:
            item["dino_modes"] = torch.from_numpy(np.array(self._umode_d[row_idx], dtype=np.float16))
        if self.need_clip_modes:
            item["clip_modes"] = torch.from_numpy(np.array(self._umode_c[row_idx], dtype=np.float16))
        if self.need_hub:
            item["hub_white"] = self.white_d[row_idx]
            item["hub_z"] = self.z[row_idx]
            item["hub_norm_sq"] = self.norm_sq[row_idx]
            item["hub_weights"] = self.hub_sigma
        return item

    def read_visual_item(self, row_idx):
        self._ensure_memmaps()
        item = {
            "global": self.clip_global[row_idx],
            "patch": torch.from_numpy(np.array(self._cpatch[row_idx], dtype=np.float16)),
            "value": torch.from_numpy(np.array(self._cvalue[row_idx], dtype=np.float16)),
        }
        item.update(self.read_dino_item(row_idx))
        return item

    def gallery_index(self, gallery_dict):
        rows_by_cat, pos_by_cat = OrderedDict(), {}
        for cat, names in gallery_dict.items():
            missing = [n for n in names if n not in self.row_of]
            if missing:
                raise ValueError(f"Gallery {cat} misses {len(missing)} ids, e.g. {missing[:3]}")
            rows_by_cat[cat] = [self.row_of[n] for n in names]
            pos_by_cat[cat] = {n: i for i, n in enumerate(names)}
        return rows_by_cat, pos_by_cat

    def zca_slice(self, row_indices, device):
        if self.dino_zca is None:
            raise ValueError("zca_slice requires V2SplitStore(..., need_zca=True).")
        idx = torch.as_tensor(row_indices, dtype=torch.long)
        return self.dino_zca[idx].to(device, non_blocking=True)

    def hub_slice(self, row_indices, device):
        idx = torch.as_tensor(row_indices, dtype=torch.long)
        return {
            "white": self.white_d[idx].to(device, non_blocking=True),
            "z": self.z[idx].to(device, non_blocking=True),
            "norm_sq": self.norm_sq[idx].to(device, non_blocking=True),
            "weights": self.hub_sigma.to(device, non_blocking=True),
        }


class TrainTripletDataset(Dataset):
    """Dataset of (ref_visual, caption, tgt_visual) backed by offline memmaps."""

    def __init__(self, bench, store):
        self.store = store
        self.captions = []
        self.ref_rows = []
        self.tgt_rows = []
        for q in bench.queries:
            if q.target is None:
                raise ValueError(f"Training query {q.key} has no target.")
            self.captions.append(q.caption)
            self.ref_rows.append(store.row_of[q.reference])
            self.tgt_rows.append(store.row_of[q.target])

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        r = self.store.read_visual_item(self.ref_rows[idx])
        t = self.store.read_visual_item(self.tgt_rows[idx])
        sample = {
            "caption": self.captions[idx],
            "ref_row": self.ref_rows[idx],
            "tgt_row": self.tgt_rows[idx],
            "ref_global": r["global"],
            "ref_patch": r["patch"],
            "ref_value": r["value"],
            "tgt_global": t["global"],
            "tgt_patch": t["patch"],
            "tgt_value": t["value"],
        }
        if "dino_cls" in r:
            sample["ref_dino_cls"] = r["dino_cls"]
            sample["tgt_dino_cls"] = t["dino_cls"]
        if "dino_zca" in r:
            sample["ref_dino_zca"] = r["dino_zca"]
            sample["tgt_dino_zca"] = t["dino_zca"]
        if "dino_modes" in r:
            sample["ref_dino_modes"] = r["dino_modes"]
            sample["tgt_dino_modes"] = t["dino_modes"]
        if "clip_modes" in r:
            sample["ref_clip_modes"] = r["clip_modes"]
            sample["tgt_clip_modes"] = t["clip_modes"]
        if "hub_white" in r:
            sample["ref_hub_white"] = r["hub_white"]
            sample["ref_hub_z"] = r["hub_z"]
            sample["ref_hub_norm_sq"] = r["hub_norm_sq"]
            sample["tgt_hub_white"] = t["hub_white"]
            sample["tgt_hub_z"] = t["hub_z"]
            sample["tgt_hub_norm_sq"] = t["hub_norm_sq"]
            sample["hub_weights"] = r["hub_weights"]
        return sample


class OnlineTrainTripletDataset(Dataset):
    """Online RGB image triplet dataset paired with 100% frozen offline DINOv3 assets."""

    def __init__(self, bench, store, transform=None):
        self.store = store
        self.transform = transform or build_clip_transform(is_train=True)
        self.captions = []
        self.ref_rows = []
        self.tgt_rows = []
        self.ref_paths = []
        self.tgt_paths = []
        for q in bench.queries:
            if q.target is None:
                raise ValueError(f"Training query {q.key} has no target.")
            if q.reference not in bench.image_paths or q.target not in bench.image_paths:
                raise FileNotFoundError(f"Missing image path for query {q.key}.")
            self.captions.append(q.caption)
            self.ref_rows.append(store.row_of[q.reference])
            self.tgt_rows.append(store.row_of[q.target])
            self.ref_paths.append(bench.image_paths[q.reference])
            self.tgt_paths.append(bench.image_paths[q.target])

    def __len__(self):
        return len(self.captions)

    def _load_rgb(self, path):
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))

    def __getitem__(self, idx):
        r = self.store.read_dino_item(self.ref_rows[idx])
        t = self.store.read_dino_item(self.tgt_rows[idx])
        sample = {
            "caption": self.captions[idx],
            "ref_row": self.ref_rows[idx],
            "tgt_row": self.tgt_rows[idx],
            "ref_pixel": self._load_rgb(self.ref_paths[idx]),
            "tgt_pixel": self._load_rgb(self.tgt_paths[idx]),
            "ref_anchor": self.store.clip_global[self.ref_rows[idx]],
            "tgt_anchor": self.store.clip_global[self.tgt_rows[idx]],
        }
        if "dino_cls" in r:
            sample["ref_dino_cls"] = r["dino_cls"]
            sample["tgt_dino_cls"] = t["dino_cls"]
        if "dino_zca" in r:
            sample["ref_dino_zca"] = r["dino_zca"]
            sample["tgt_dino_zca"] = t["dino_zca"]
        if "dino_modes" in r:
            sample["ref_dino_modes"] = r["dino_modes"]
            sample["tgt_dino_modes"] = t["dino_modes"]
        if "clip_modes" in r:
            sample["ref_clip_modes"] = r["clip_modes"]
            sample["tgt_clip_modes"] = t["clip_modes"]
        if "hub_white" in r:
            sample["ref_hub_white"] = r["hub_white"]
            sample["ref_hub_z"] = r["hub_z"]
            sample["ref_hub_norm_sq"] = r["hub_norm_sq"]
            sample["tgt_hub_white"] = t["hub_white"]
            sample["tgt_hub_z"] = t["hub_z"]
            sample["tgt_hub_norm_sq"] = t["hub_norm_sq"]
            sample["hub_weights"] = r["hub_weights"]
        return sample


class ImageRowDataset(Dataset):
    """Dataset for batched offline gallery or query-reference visual feature loading."""

    def __init__(self, store, row_indices):
        self.store = store
        self.row_indices = list(row_indices)

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, idx):
        return self.store.read_visual_item(self.row_indices[idx])


class OnlineImageRowDataset(Dataset):
    """Dataset for batched online RGB image loading paired with frozen offline DINOv3 assets."""

    def __init__(self, store, image_paths_by_id, row_indices, transform=None):
        self.store = store
        self.transform = transform or build_clip_transform(is_train=False)
        self.row_indices = list(row_indices)
        self.paths = []
        for r in self.row_indices:
            img_id = store.ids[r]
            if img_id not in image_paths_by_id:
                raise FileNotFoundError(f"Missing image path for asset id {img_id!r}.")
            self.paths.append(image_paths_by_id[img_id])

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            px = self.transform(img.convert("RGB"))
        item = {"pixel": px}
        item.update(self.store.read_dino_item(self.row_indices[idx]))
        return item


def collate_train_batch(items):
    """Collate list of sample dicts (offline cached or online pixel) into a clean tensor dict."""
    out = {
        "captions": [x["caption"] for x in items],
        "ref_row": torch.tensor([x["ref_row"] for x in items], dtype=torch.long),
        "tgt_row": torch.tensor([x["tgt_row"] for x in items], dtype=torch.long),
    }
    if "ref_pixel" in items[0]:
        out["ref_pixel"] = torch.stack([x["ref_pixel"] for x in items], dim=0)
        out["tgt_pixel"] = torch.stack([x["tgt_pixel"] for x in items], dim=0)
    else:
        out["ref_global"] = torch.stack([x["ref_global"] for x in items], dim=0)
        out["ref_patch"] = torch.stack([x["ref_patch"] for x in items], dim=0)
        out["ref_value"] = torch.stack([x["ref_value"] for x in items], dim=0)
        out["tgt_global"] = torch.stack([x["tgt_global"] for x in items], dim=0)
        out["tgt_patch"] = torch.stack([x["tgt_patch"] for x in items], dim=0)
        out["tgt_value"] = torch.stack([x["tgt_value"] for x in items], dim=0)
    for key in ("ref_anchor", "tgt_anchor", "ref_dino_cls", "tgt_dino_cls",
                "ref_dino_zca", "tgt_dino_zca",
                "ref_dino_modes", "tgt_dino_modes", "ref_clip_modes", "tgt_clip_modes"):
        if key in items[0]:
            out[key] = torch.stack([x[key] for x in items], dim=0)
    if "ref_hub_white" in items[0]:
        out["ref_hub"] = {
            "white": torch.stack([x["ref_hub_white"] for x in items], dim=0),
            "z": torch.stack([x["ref_hub_z"] for x in items], dim=0),
            "norm_sq": torch.stack([x["ref_hub_norm_sq"] for x in items], dim=0),
        }
        out["tgt_hub"] = {
            "white": torch.stack([x["tgt_hub_white"] for x in items], dim=0),
            "z": torch.stack([x["tgt_hub_z"] for x in items], dim=0),
            "norm_sq": torch.stack([x["tgt_hub_norm_sq"] for x in items], dim=0),
        }
        if "hub_weights" in items[0]:
            out["ref_hub"]["weights"] = items[0]["hub_weights"]
            out["tgt_hub"]["weights"] = items[0]["hub_weights"]
    return out


def move_batch(batch, device, dtype=torch.bfloat16):
    """Transfer collated training batch to GPU with normalized float32/bf16 visual tensors."""
    moved = {"captions": batch["captions"]}
    for key, val in batch.items():
        if key == "captions":
            continue
        if isinstance(val, dict):
            moved[key] = {k: v.to(device, non_blocking=True) for k, v in val.items()}
        else:
            # Cast float16 patch memmaps cleanly to target compute dtype on GPU.
            t = val.to(device, non_blocking=True)
            if t.is_floating_point():
                t = t.to(dtype)
            moved[key] = t
    return moved


class VisualNeighborhoodBatchSampler:
    """Dataset-agnostic, unsupervised visual-neighborhood hard-batch sampler (DDP-safe).

    Every epoch, partitions training queries into spherical Voronoi neighborhoods using ONLY frozen
    CLIP target vectors (no category labels), splits them into chunks of `cluster_size` (e.g. 32),
    and assembles each mini-batch of `batch_size` (e.g. 128) from `batch_size // cluster_size`
    distinct neighborhood chunks. This packs ~31 crowded visual confusers alongside ~96 diverse
    global negatives inside every batch, identically on FashionIQ and CIRR.
    """

    def __init__(self, target_features, batch_size, cluster_size=32, world=1, rank=0, seed=42):
        self.feats = F.normalize(target_features.float().cpu(), dim=-1)
        self.n = int(self.feats.shape[0])
        self.batch_size = int(batch_size)
        self.cluster_size = int(cluster_size)
        self.world = int(world)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

        if self.n < self.batch_size * self.world:
            raise ValueError(
                f"Dataset size ({self.n}) cannot fill {self.world} rank(s) x batch_size={self.batch_size}."
            )
        if self.cluster_size > 0 and self.batch_size % self.cluster_size != 0:
            raise ValueError(
                f"--batch-size ({self.batch_size}) must be divisible by --hard-cluster-size ({self.cluster_size})."
            )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _build_global_batches(self):
        gen = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
        if self.cluster_size <= 0:
            order = torch.randperm(self.n, generator=gen).tolist()
            return [order[i:i + self.batch_size] for i in range(0, self.n - self.batch_size + 1, self.batch_size)]

        n_anchors = max(8, self.n // self.cluster_size)
        anchor_idx = torch.randperm(self.n, generator=gen)[:n_anchors]
        anchors = self.feats[anchor_idx]  # [K, D]

        # Assign every query to its nearest spherical anchor in chunks to keep RAM tiny (< 50 MB).
        assign = torch.empty(self.n, dtype=torch.long)
        for s in range(0, self.n, 4096):
            e = min(s + 4096, self.n)
            assign[s:e] = (self.feats[s:e] @ anchors.t()).argmax(dim=-1)

        # Group indices by anchor, shuffle inside each group, and flatten in random cluster order.
        buckets = [[] for _ in range(n_anchors)]
        for qi, cid in enumerate(assign.tolist()):
            buckets[cid].append(qi)

        cluster_order = torch.randperm(n_anchors, generator=gen).tolist()
        flat = []
        for cid in cluster_order:
            members = buckets[cid]
            if len(members) > 1:
                perm = torch.randperm(len(members), generator=gen).tolist()
                members = [members[i] for i in perm]
            flat.extend(members)

        # Slice contiguous neighborhood chunks of size `cluster_size` and mix chunks across batches.
        n_chunks = len(flat) // self.cluster_size
        chunks = [flat[i * self.cluster_size:(i + 1) * self.cluster_size] for i in range(n_chunks)]
        chunk_perm = torch.randperm(len(chunks), generator=gen).tolist()
        chunks = [chunks[i] for i in chunk_perm]

        per_batch = self.batch_size // self.cluster_size
        n_batches = len(chunks) // per_batch
        batches = []
        for bi in range(n_batches):
            merged = []
            for ci in range(bi * per_batch, (bi + 1) * per_batch):
                merged.extend(chunks[ci])
            batches.append(merged)
        return batches

    def __iter__(self):
        batches = self._build_global_batches()
        usable = (len(batches) // self.world) * self.world
        for b in batches[:usable][self.rank::self.world]:
            yield b

    def __len__(self):
        total = self.n // self.batch_size
        return (total // self.world)

