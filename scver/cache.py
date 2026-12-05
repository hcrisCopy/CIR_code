"""Frozen-feature adapters for SCVER.

Every input this package trains on already exists on disk, produced by earlier stages of the
project. This module only resolves those stores, checks their identities, and hands back
tensors aligned to one name order, so no SCVER stage re-runs a backbone.

Stores used, all relative to --runs:
  Qwen layer-14 visual tokens, train  `_checks/platonic_scope_patches/{ds}/train/*.layer-14.pt`
                                     (shards; image order = native patch cache order)
  Qwen layer-14 visual tokens, val    `_checks/platonic_val_patches/{ds}/val/{layer-14,lengths}.pt`
  DINOv3 ViT-L/16 patches             `_checks/platonic_native_patches/{ds}/{split}/patches.f16`
  task-instruction edit tokens        `_checks/platonic_task_edit_tokens/{ds}/{split}/`
  task-instruction query vectors      `_checks/platonic_target_intent/{ds}/{split}/vectors.pt`
  short-instruction query vectors     `_checks/platonic_prompt_agreement/short_queries/{ds}/...`

DINOv3 patches are registered onto the Qwen token grid on the fly from the existing cache, so
the only derived quantity written here is the per-image token grid.
"""

from pathlib import Path

import torch

from runtime import read_json, save_tensor
from sr_lka.features import load_tensor
from sr_lka.platonic.native_patches import load_native_patches
from scver.grid import NATIVE_GRID, grids as compute_grids, register_batch


VISUAL_LAYER = 14


class VisualTokens:
    """Qwen visual tokens of one split, addressed by image name in an explicit order.

    The training cache is sharded and the validation cache is packed. Both are represented as
    a list of token blocks plus one (block, row) address per image, so a caller can ask for any
    subset of images without assembling the whole table in memory.
    """

    def __init__(self, runs: Path, dataset: str, split: str, names: list[str], layer=VISUAL_LAYER):
        self.layer, self.names = layer, list(names)
        # Depth 28 is stored under the `final` payload name by scope_patches; both the training
        # shards and the packed validation table use that suffix.
        # The packed validation table is `final.pt`; scope_patches names its training shards
        # `*.layer-final.pt`. The two suffixes differ, so keep them separate.
        self.payload = "final" if layer == 28 else f"layer-{layer}"
        self.shard_suffix = "layer-final" if layer == 28 else f"layer-{layer}"
        self.index = {name: i for i, name in enumerate(self.names)}
        if len(self.index) != len(self.names):
            raise ValueError("The requested image order contains duplicates")
        self.blocks = []
        self.block_of = [0] * len(self.names)
        self.local_row = [0] * len(self.names)
        self.lengths = torch.zeros(len(self.names), dtype=torch.long)
        self.offsets = {}
        if split == "val":
            directory = runs / "_checks/platonic_val_patches" / dataset / split
            cached = read_json(directory / "config.json")["images"]
            lookup = {name: i for i, name in enumerate(cached)}
            missing = [n for n in self.names if n not in lookup]
            if missing:
                raise KeyError(f"{len(missing)} requested images absent from {directory}, "
                               f"first {missing[0]}")
            tokens = load_tensor(directory / f"{self.payload}.pt")
            length = load_tensor(directory / "lengths.pt")
            if len(cached) != len(length):
                raise ValueError(f"{directory}: {len(cached)} names but {len(length)} lengths")
            offsets = torch.cat((torch.zeros(1, dtype=torch.long), length.cumsum(0)))
            self.blocks.append(tokens)
            self.offsets[0] = offsets
            for position, name in enumerate(self.names):
                source = lookup[name]
                if int(length[source]) < 1:
                    raise ValueError(f"{name} has no visual token in {directory}")
                self.local_row[position] = source
                self.lengths[position] = int(length[source])
            return
        self._load_sharded(runs / "_checks/platonic_scope_patches" / dataset / "train",
                           runs / "_checks/platonic_native_patches" / dataset / "train")

    def _load_sharded(self, token_directory: Path, native_directory: Path):
        native = read_json(native_directory / "complete.json")["ids"]
        if len(native) != len(self.names) or set(native) != set(self.names):
            raise ValueError("The training token cache and the requested image order differ")
        shards = sorted(token_directory.glob(f"*.{self.shard_suffix}.pt"))
        if not shards:
            raise FileNotFoundError(f"No layer-{self.layer} training shards in {token_directory}; "
                                    f"extract them with sr_lka.platonic.scope_patches")
        address = {name: i for i, name in enumerate(native)}
        covered = 0
        for shard in shards:
            part = load_tensor(shard)
            lengths = part["lengths"]
            if part["tokens"].shape[0] != int(lengths.sum()):
                raise ValueError(f"{shard}: token table does not match its per-image lengths")
            offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
            block = len(self.blocks)
            self.blocks.append(part["tokens"])
            self.offsets[block] = offsets
            for row in range(len(lengths)):
                name = native[covered + row]
                position = self.index[name]
                self.block_of[position] = block
                self.local_row[position] = row
                self.lengths[position] = int(lengths[row])
            covered += len(lengths)
        if covered != len(native):
            raise ValueError(f"{covered} cached images in the shards, order lists {len(native)}")

    def blocks_rows(self) -> list[list[int]]:
        """Name rows grouped by storage block, so a caller can read each block as one stream.

        Padding is bounded by sorting inside a block, not across the whole gallery: reordering
        across blocks turns a sequential read of tens of gigabytes into random access, which is
        far more expensive than the padding it saves.
        """
        groups = {}
        for position, block in enumerate(self.block_of):
            groups.setdefault(block, []).append(position)
        return [groups[block] for block in sorted(groups)]

    def tokens_of(self, rows) -> list[torch.Tensor]:
        """One [tokens, 2048] block per requested name row, in the requested order."""
        rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
        out = []
        for position in rows.tolist():
            block_index = self.block_of[position]
            block = self.blocks[block_index]
            offsets = self.offsets[block_index]
            row = self.local_row[position]
            out.append(block[int(offsets[row]):int(offsets[row + 1])])
        return out


class DinoPatches:
    """DINOv3 PCA-192 patch maps, mmap-read in an explicit name order."""

    def __init__(self, runs: Path, dataset: str, split: str, names: list[str]):
        directory = runs / "_checks/platonic_native_patches" / dataset / split
        table, basis = load_native_patches(directory, list(names))
        if table.shape[1] != NATIVE_GRID ** 2:
            raise ValueError(f"Native patch map is not {NATIVE_GRID}x{NATIVE_GRID}")
        self.table, self.basis_sha256 = table, basis
        self.index = {name: i for i, name in enumerate(names)}

    def patches_of(self, rows) -> torch.Tensor:
        rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
        return self.table.index_select(0, rows)


class GridIndex:
    """Per-image Qwen token grid, written once and reused for every later stage."""

    def __init__(self, runs: Path, dataset: str, split: str, bench, names: list[str]):
        directory = runs / "_checks" / "scver_grid" / dataset / split
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "grids.pt"
        self.names, self.index = list(names), {name: i for i, name in enumerate(names)}
        if path.is_file():
            cached = load_tensor(path)
            if cached["names"] != self.names:
                raise ValueError(f"{path} was written for a different image order")
            self.values = [tuple(int(v) for v in row) for row in cached["grids"].tolist()]
            return
        self.values = [tuple(int(v) for v in row) for row in compute_grids(bench, names)]
        save_tensor(path, dict(names=self.names,
                               grids=torch.tensor(self.values, dtype=torch.long)))

    def of(self, rows) -> list[tuple[int, int]]:
        return [self.values[int(r)] for r in torch.as_tensor(rows).reshape(-1).tolist()]


def evidence_inputs(visual: VisualTokens, dino: DinoPatches, grid: GridIndex, rows):
    """Padded Qwen tokens, registered DINOv3 vectors and a validity mask for the given rows.

    Returns `qwen [b, n, 2048]`, `native [b, n, 192]` and `mask [b, n]`, all on CPU fp16/fp32
    as cached. `n` is the longest token span in this subset, so callers should keep their
    image groups small enough that padding stays cheap.
    """
    rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
    spans = visual.tokens_of(rows)
    shapes = grid.of(rows)
    patches = dino.patches_of(rows)
    registered = register_batch(patches.float(), shapes)
    blocks = list(registered.split([r * c for r, c in shapes]))
    width = max(span.shape[0] for span in spans)
    qwen = torch.zeros((len(spans), width, spans[0].shape[1]), dtype=spans[0].dtype)
    native = torch.zeros((len(spans), width, blocks[0].shape[1]), dtype=blocks[0].dtype)
    mask = torch.zeros((len(spans), width), dtype=torch.bool)
    for i, (span, block) in enumerate(zip(spans, blocks, strict=True)):
        if span.shape[0] != block.shape[0]:
            raise ValueError(f"row {i}: {span.shape[0]} Qwen tokens but {block.shape[0]} registered")
        qwen[i, :span.shape[0]] = span
        native[i, :block.shape[0]] = block
        mask[i, :span.shape[0]] = True
    return qwen, native, mask
