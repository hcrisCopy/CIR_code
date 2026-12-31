"""Online RGB triplet/image datasets and spherical Voronoi visual-neighborhood batch sampler.

Strictly single-tower CLIP: reads raw RGB images online with CIR-standard TargetPad(1.25)
preprocessing, and optionally reads frozen CLIP `global.f16` strictly on the train split
to form visual-neighborhood mini-batches (zero category labels, zero val/test leakage).
"""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

import assets
from spec import CLIP_RESOLUTION

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class TargetPad:
    """Pad tall/wide images to target aspect ratio before square resize/crop (CIR standard)."""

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


def load_train_clip_globals(assets_root, dataset, target_ids):
    """Load frozen CLIP global unit vectors [len(target_ids), CLIP_DIM] for neighborhood sampling."""
    directory = assets.split_dir(assets_root, dataset, "train")
    ids = assets.read_index(directory)
    row_map = assets.row_of(ids)
    missing = [name for name in target_ids if name not in row_map]
    if missing:
        raise ValueError(
            f"Missing {len(missing)} train target IDs in {directory}, e.g. {missing[:3]}."
        )
    raw = np.array(assets.open_global(directory, len(ids)), dtype=np.float32)
    table = F.normalize(torch.from_numpy(raw), dim=-1)
    idx = torch.tensor([row_map[name] for name in target_ids], dtype=torch.long)
    return table[idx]


class OnlineTripletDataset(Dataset):
    """Training triplet dataset returning online RGB tensors and deterministic integer IDs."""

    def __init__(self, bench, transform=None):
        self.transform = transform or build_clip_transform(is_train=True)
        unique_ids = sorted(bench.image_paths.keys())
        self.id_to_row = {name: i for i, name in enumerate(unique_ids)}

        self.captions = []
        self.ref_rows = []
        self.tgt_rows = []
        self.ref_paths = []
        self.tgt_paths = []
        self.ref_ids = []
        self.tgt_ids = []
        for q in bench.queries:
            if q.target is None:
                raise ValueError(f"Training query {q.key} has no target.")
            if q.reference not in bench.image_paths or q.target not in bench.image_paths:
                raise FileNotFoundError(f"Missing image path for query {q.key}.")
            self.captions.append(q.caption)
            self.ref_rows.append(self.id_to_row[q.reference])
            self.tgt_rows.append(self.id_to_row[q.target])
            self.ref_paths.append(bench.image_paths[q.reference])
            self.tgt_paths.append(bench.image_paths[q.target])
            self.ref_ids.append(q.reference)
            self.tgt_ids.append(q.target)

    def __len__(self):
        return len(self.captions)

    def _load_rgb(self, path):
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))

    def __getitem__(self, idx):
        return {
            "caption": self.captions[idx],
            "ref_row": self.ref_rows[idx],
            "tgt_row": self.tgt_rows[idx],
            "ref_pixel": self._load_rgb(self.ref_paths[idx]),
            "tgt_pixel": self._load_rgb(self.tgt_paths[idx]),
        }


class OnlineImageDataset(Dataset):
    """Evaluation dataset loading a fixed ordered list of image IDs as RGB tensors."""

    def __init__(self, image_paths_by_id, image_ids, transform=None):
        self.transform = transform or build_clip_transform(is_train=False)
        self.image_ids = list(image_ids)
        self.paths = []
        for img_id in self.image_ids:
            if img_id not in image_paths_by_id:
                raise FileNotFoundError(f"Missing image path for image ID {img_id!r}.")
            self.paths.append(image_paths_by_id[img_id])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def collate_triplet_batch(items):
    return {
        "captions": [x["caption"] for x in items],
        "ref_row": torch.tensor([x["ref_row"] for x in items], dtype=torch.long),
        "tgt_row": torch.tensor([x["tgt_row"] for x in items], dtype=torch.long),
        "ref_pixel": torch.stack([x["ref_pixel"] for x in items], dim=0),
        "tgt_pixel": torch.stack([x["tgt_pixel"] for x in items], dim=0),
    }


def move_batch(batch, device, dtype=torch.bfloat16):
    return {
        "captions": batch["captions"],
        "ref_row": batch["ref_row"].to(device, non_blocking=True),
        "tgt_row": batch["tgt_row"].to(device, non_blocking=True),
        "ref_pixel": batch["ref_pixel"].to(device, dtype=dtype, non_blocking=True),
        "tgt_pixel": batch["tgt_pixel"].to(device, dtype=dtype, non_blocking=True),
    }


class VisualNeighborhoodBatchSampler:
    """Unsupervised spherical Voronoi visual-neighborhood hard-batch sampler (DDP-safe).

    Every epoch, partitions training queries into spherical Voronoi neighborhoods using
    frozen CLIP target vectors (no category labels), splits them into chunks of
    `neighborhood_size`, and assembles each mini-batch from distinct neighborhood chunks.
    """

    def __init__(self, target_features, batch_size, neighborhood_size=8,
                 world=1, rank=0, seed=42):
        self.feats = F.normalize(target_features.float().cpu(), dim=-1)
        self.n = int(self.feats.shape[0])
        self.batch_size = int(batch_size)
        self.neighborhood_size = int(neighborhood_size)
        self.world = int(world)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

        if self.n < self.batch_size * self.world:
            raise ValueError(
                f"Dataset size ({self.n}) cannot fill {self.world} rank(s) x batch_size={self.batch_size}."
            )
        if self.neighborhood_size > 0 and self.batch_size % self.neighborhood_size != 0:
            raise ValueError(
                f"--batch-size ({self.batch_size}) must be divisible by "
                f"--neighborhood-size ({self.neighborhood_size})."
            )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _build_global_batches(self):
        gen = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
        if self.neighborhood_size <= 0:
            order = torch.randperm(self.n, generator=gen).tolist()
            return [
                order[i : i + self.batch_size]
                for i in range(0, self.n - self.batch_size + 1, self.batch_size)
            ]

        n_anchors = max(8, self.n // self.neighborhood_size)
        anchor_idx = torch.randperm(self.n, generator=gen)[:n_anchors]
        anchors = self.feats[anchor_idx]

        assign = torch.empty(self.n, dtype=torch.long)
        for s in range(0, self.n, 4096):
            e = min(s + 4096, self.n)
            assign[s:e] = (self.feats[s:e] @ anchors.t()).argmax(dim=-1)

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

        n_chunks = len(flat) // self.neighborhood_size
        chunks = [
            flat[i * self.neighborhood_size : (i + 1) * self.neighborhood_size]
            for i in range(n_chunks)
        ]
        chunk_perm = torch.randperm(len(chunks), generator=gen).tolist()
        chunks = [chunks[i] for i in chunk_perm]

        per_batch = self.batch_size // self.neighborhood_size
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
        for batch_indices in batches[:usable][self.rank :: self.world]:
            yield batch_indices

    def __len__(self):
        return (self.n // self.batch_size) // self.world
