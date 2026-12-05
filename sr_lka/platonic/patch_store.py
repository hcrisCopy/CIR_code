"""Locate and read cached visual-token tables of any split.

The first tables were written to a directory named for the validation split, before the
training split needed the same treatment. New writes use ``platonic_scope_patches``;
reads accept either name so existing artefacts stay valid without a migration.

The validation gallery is stored as one tensor per layer. The training gallery is stored
as fixed-boundary shards, because the whole training set is tens of gigabytes per layer:
it fits neither in device memory nor in host memory, and it does not need to, since
training reads a handful of references at a time. Both layouts return the same
(row tokens, row length) pairs, so callers do not branch on storage.
"""

import json
from pathlib import Path

import torch

from sr_lka.features import load_tensor


CURRENT = "platonic_scope_patches"
LEGACY = "platonic_val_patches"
SHARD_GLOB = "[0-9]" * 6 + "-" + "[0-9]" * 6 + ".lengths.pt"


class PatchStore:
    """One split's cached visual tokens, addressed by stored image order."""

    def __init__(self, directory):
        self.directory = Path(directory)
        config_path = self.directory / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"No visual-token cache under {self.directory}; "
                f"run sr_lka.platonic.scope_patches first")
        self.config = json.load(open(config_path))
        self.images = self.config["images"]
        self.layers = list(self.config["layers"])
        self.position = {name: i for i, name in enumerate(self.images)}
        if len(self.position) != len(self.images):
            raise ValueError(f"{self.directory} lists duplicate image names")
        self._shards = None

    @property
    def rows(self):
        return len(self.images)

    def rows_of(self, names):
        """Stored rows of the given gallery names, in the caller's order."""
        missing = [name for name in names if name not in self.position]
        if missing:
            raise KeyError(f"{len(missing)} images are outside the cache under "
                           f"{self.directory}, first: {missing[0]}")
        return [self.position[name] for name in names]

    def shards(self):
        """(start, end) row boundaries of the sharded layout, ordered."""
        if self._shards is None:
            found = []
            for path in self.directory.glob(SHARD_GLOB):
                start, end = path.name.split(".")[0].split("-")
                found.append((int(start), int(end)))
            self._shards = sorted(found)
        return self._shards

    def _layer_file(self, layer):
        return self.directory / ("final.pt" if layer == "final" else f"layer-{layer}.pt")

    def _shard_file(self, start, end, layer):
        stem = f"{start:06d}-{end:06d}"
        name = "final" if layer == "final" else f"layer-{layer}"
        return self.directory / f"{stem}.{name}.pt"

    def has(self, layer):
        if self._layer_file(layer).exists():
            return True
        return any(self._shard_file(a, b, layer).exists() for a, b in self.shards())

    def lengths(self):
        """Per-row token counts, read without materialising any image's tokens."""
        if (self.directory / "lengths.pt").exists():
            return [int(v) for v in load_tensor(self.directory / "lengths.pt").tolist()]
        out = [0] * self.rows
        for start, end in self.shards():
            path = self.directory / f"{start:06d}-{end:06d}.lengths.pt"
            if not path.exists():
                raise FileNotFoundError(f"Missing length shard {path}")
            values = load_tensor(path).tolist()
            if len(values) != end - start:
                raise ValueError(f"{path} holds {len(values)} counts for rows {start}-{end}")
            out[start:end] = [int(v) for v in values]
        return out

    def read(self, layer, rows):
        """Tokens and per-image counts of one layer, for the given stored rows.

        Returns pairs in the order the rows were given, so a caller can keep its own
        ordering (gallery order, batch order) without sorting afterwards.
        """
        rows = [int(r) for r in rows]
        if not rows:
            return torch.zeros(0, 0), []
        for r in rows:
            if not 0 <= r < self.rows:
                raise IndexError(f"row {r} is outside the {self.rows}-row cache")
        order = sorted(set(rows))
        tokens, counts = self._gather(layer, order)
        return torch.cat([tokens[r] for r in rows]), [counts[r] for r in rows]

    def _gather(self, layer, order):
        single = self._layer_file(layer)
        if single.exists():
            tiles = load_tensor(single)
            lengths = load_tensor(self.directory / "lengths.pt")
            bounds = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
            if int(bounds[-1]) != tiles.size(0):
                raise ValueError(f"{single} holds {tiles.size(0)} tokens but lengths sum "
                                 f"to {int(bounds[-1])}")
            return ({r: tiles[int(bounds[r]):int(bounds[r + 1])] for r in order},
                    {r: int(lengths[r]) for r in order})

        tokens, counts = {}, {}
        for start, end in self.shards():
            overlap = [r for r in order if start <= r < end]
            if not overlap:
                continue
            path = self._shard_file(start, end, layer)
            if not path.exists():
                raise FileNotFoundError(
                    f"Shard rows {start}-{end} of layer {layer} is missing; "
                    f"the cache is incomplete")
            blob = load_tensor(path)
            lengths = blob["lengths"]
            pickup = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
            if int(pickup[-1]) != blob["tokens"].size(0):
                raise ValueError(f"{path} holds {blob['tokens'].size(0)} tokens but its "
                                 f"lengths sum to {int(pickup[-1])}")
            for r in overlap:
                i = r - start
                tokens[r] = blob["tokens"][int(pickup[i]):int(pickup[i + 1])]
                counts[r] = int(lengths[i])
        if len(tokens) != len(order):
            raise ValueError(f"cache under {self.directory} does not cover rows {order[0]}"
                             f"..{order[-1]}; found {len(tokens)} of {len(order)}")
        return tokens, counts


def patch_directory(runs, dataset, split):
    """Directory holding one split's tables, preferring the current name."""
    for name in (CURRENT, LEGACY):
        candidate = Path(runs) / "_checks" / name / dataset / split
        if (candidate / "config.json").exists():
            return candidate
    return Path(runs) / "_checks" / CURRENT / dataset / split


def open_store(runs, dataset, split):
    return PatchStore(patch_directory(runs, dataset, split))


def native_order(runs, dataset, split):
    """Image order of the DINOv3 patch cache, so both caches can be indexed identically."""
    path = Path(runs) / "_checks" / "platonic_native_patches" / dataset / split / "complete.json"
    if not path.exists():
        return None
    return json.load(open(path))["ids"]
