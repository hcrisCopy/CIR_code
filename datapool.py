"""Frozen feature pool, protocol galleries, and deterministic batch sharding.

Reads offline memmaps written by extract.py / derive.py. Never instantiates any vision tower.
Supports both FashionIQ evaluation protocols from the same extracted val assets:
  * standard: full per-category split (15.4k/15.5k images, bench.index_galleries)
  * combiner: caption-only val gallery (8.6k images, bench.galleries)
"""

from collections import OrderedDict
import json

import numpy as np
import torch
import torch.nn.functional as F

import assets
from derive import coords_path, hub_path, neighbors_path


def load_hub(assets_root, dataset, basis="displacement"):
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


class FeaturePool:
    """In-memory globals + memmap-backed local tokens for one dataset split."""

    def __init__(self, assets_root, bench, device, *, basis="displacement",
                 need_hub=True, need_values=True, need_modes=True):
        self.dataset = bench.dataset
        self.split = bench.split
        self.device = device

        global_dir = assets.split_dir(assets_root, bench.dataset, "global", bench.split)
        self.ids = assets.read_index(global_dir)
        self.row = assets.row_of(self.ids)
        self.clip_global = F.normalize(self._matrix(global_dir, "global", len(self.ids)), dim=-1)
        self.dino_cls = F.normalize(self._matrix(global_dir, "cls", len(self.ids)), dim=-1)

        self.hub, self.z, self.norm_sq, self.white_d = None, None, None, None
        if need_hub:
            self.hub = load_hub(assets_root, bench.dataset, basis)
            c_path = coords_path(assets_root, bench.dataset, bench.split)
            if not c_path.is_file():
                raise FileNotFoundError(
                    f"Missing {c_path}. Run `python derive.py --dataset {bench.dataset} "
                    f"--what coords --split {bench.split}` first."
                )
            coordinates = torch.load(c_path, map_location="cpu", weights_only=False)
            if coordinates["ids"] != self.ids:
                raise ValueError(f"{c_path} lists different images than global assets. Rebuild with --clean.")
            saved_basis = coordinates.get("config", {}).get("basis")
            if saved_basis is not None and saved_basis != basis:
                raise ValueError(
                    f"{c_path} was built with basis={saved_basis!r}, requested {basis!r}. "
                    "Rebuild with `derive.py --what coords --basis ... --clean`."
                )
            self.z = coordinates["z"].float()
            self.norm_sq = coordinates["norm_sq"].float()
            self.white_d = (self.dino_cls - self.hub["mu_D"]) @ self.hub["W_D"]
            if not torch.allclose(self.norm_sq, self.white_d.square().sum(-1), rtol=2e-2, atol=2e-2):
                raise ValueError(
                    f"{c_path} norm_sq disagrees with whitened DINOv3 norms; rebuild coords with --clean."
                )

        self.values, self.umode_c, self.umode_d = None, None, None
        if need_values:
            value_dir = assets.split_dir(assets_root, bench.dataset, "value", bench.split)
            if assets.read_index(value_dir) != self.ids:
                raise ValueError(f"{value_dir}/index.json differs from global assets.")
            self.values = assets.open_rows(value_dir, "cvalue", len(self.ids))
        if need_modes:
            derived_dir = assets.split_dir(assets_root, bench.dataset, "derived", bench.split)
            if assets.read_index(derived_dir) != self.ids:
                raise ValueError(f"{derived_dir}/index.json differs from global assets.")
            self.umode_c = assets.open_rows(derived_dir, "umode_c", len(self.ids))
            self.umode_d = assets.open_rows(derived_dir, "umode_d", len(self.ids))

    @staticmethod
    def _matrix(directory, name, count):
        return torch.from_numpy(np.array(assets.open_rows(directory, name, count), dtype=np.float32))

    def gallery_index(self, gallery_dict):
        """Map category -> (row tensor, {image_id: position}) for any protocol gallery."""
        rows_by_cat, pos_by_cat = OrderedDict(), {}
        for category, names in gallery_dict.items():
            missing = [n for n in names if n not in self.row]
            if missing:
                raise ValueError(
                    f"Gallery {category} misses {len(missing)} ids in assets, e.g. {missing[:3]}"
                )
            rows_by_cat[category] = torch.tensor([self.row[n] for n in names], dtype=torch.long)
            pos_by_cat[category] = {name: i for i, name in enumerate(names)}
        return rows_by_cat, pos_by_cat

    def rows(self, names):
        return torch.tensor([self.row[n] for n in names], dtype=torch.long)

    def values_of(self, index):
        idx = index.detach().cpu().numpy() if torch.is_tensor(index) else np.asarray(index)
        return torch.from_numpy(np.array(self.values[idx], dtype=np.float32)).to(self.device)

    def modes_of(self, index):
        idx = index.detach().cpu().numpy() if torch.is_tensor(index) else np.asarray(index)
        c = torch.from_numpy(np.array(self.umode_c[idx], dtype=np.float32)).to(self.device)
        d = torch.from_numpy(np.array(self.umode_d[idx], dtype=np.float32)).to(self.device)
        return c, d

    def dino_hub_of(self, index):
        idx = index.detach().cpu() if torch.is_tensor(index) else torch.as_tensor(index, dtype=torch.long)
        return {
            "white": self.white_d[idx].to(self.device),
            "z": self.z[idx].to(self.device),
            "norm_sq": self.norm_sq[idx].to(self.device),
        }


class TrainQueries:
    """Labelled training queries aligned with asset row indices and optional hard negatives."""

    def __init__(self, bench, pool, static_neighbors=None):
        self.keys, self.captions, self.categories = [], [], []
        self.row_reference, self.row_target, self.extra = [], [], []
        for pos, query in enumerate(bench.queries):
            if query.target is None:
                raise ValueError(f"Train query {query.key} has no target.")
            self.keys.append(query.key)
            self.captions.append(query.caption)
            self.categories.append(query.category)
            ref_r = pool.row[query.reference]
            tgt_r = pool.row[query.target]
            self.row_reference.append(ref_r)
            self.row_target.append(tgt_r)

            extra = [pool.row[name] for name in query.group if name not in (query.reference, query.target)]
            if static_neighbors is not None:
                if len(static_neighbors) != len(bench.queries):
                    raise ValueError(
                        f"Static neighbor table has {len(static_neighbors)} rows, split has {len(bench.queries)}."
                    )
                extra.extend(int(r) for r in static_neighbors[pos] if int(r) not in (ref_r, tgt_r))
            self.extra.append(torch.tensor(sorted(set(extra)), dtype=torch.long))

    def __len__(self):
        return len(self.keys)

    def gather(self, indices):
        return {
            "index": list(indices),
            "caption": [self.captions[i] for i in indices],
            "category": [self.categories[i] for i in indices],
            "reference_row": torch.tensor([self.row_reference[i] for i in indices], dtype=torch.long),
            "target_row": torch.tensor([self.row_target[i] for i in indices], dtype=torch.long),
            "extra_rows": [self.extra[i] for i in indices],
        }


class ShardedBatchSampler:
    """Deterministic epoch batching shared identically across any GPU count."""

    def __init__(self, size, batch_size, world, rank, seed=42):
        if size < batch_size:
            raise ValueError(f"{size} queries cannot fill a batch of {batch_size}.")
        self.size, self.batch_size = size, batch_size
        self.world, self.rank, self.seed = world, rank, seed

    def batches(self, epoch):
        gen = torch.Generator().manual_seed(self.seed + 1000 * epoch)
        order = torch.randperm(self.size, generator=gen).tolist()
        per = self.batch_size
        shared = [order[i:i + per] for i in range(0, self.size - per + 1, per)]
        # Keep equal step count across all ranks so DDP never hangs on the last step.
        usable = (len(shared) // self.world) * self.world
        return shared[:usable][self.rank::self.world]

    def __len__(self):
        return len(self.batches(0))


def load_static_neighbors(assets_root, dataset):
    path = neighbors_path(assets_root, dataset)
    if not path.is_file():
        return None
    return np.load(path)


def derived_summary(assets_root, dataset):
    path = hub_path(assets_root, dataset).with_suffix(".json")
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
