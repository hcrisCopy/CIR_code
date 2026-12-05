"""Recover the frozen Qwen visual token grid and register DINOv3 patches onto it.

Qwen3-VL resizes every image with smart_resize (patch 16, merge 2) and emits one visual
token per 32x32 block of the resized image, in raster order and without padding. The cached
visual tokens therefore carry no coordinate record, but the grid shape is a deterministic
function of the original image size and the processor limits. This module reverses that
function and verifies the recovered grid against the cached token counts of every image.

DINOv3's processor squashes the image to 224x224 with patch 16 and returns a 14x14 map. Both
models see the whole image under the same normalised coordinates, so registration only needs
normalised area overlap. The output is one DINOv3 vector per Qwen token, which is the
\\bar{D}_i of the SCVER design; it is computed on the fly from the existing patch cache, so
no new dense-patch extraction and no runtime geometry step is required.
"""

import math
from pathlib import Path

import torch
from PIL import Image


PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
MIN_PIXELS = 4096
# The checkpoint's preprocessor_config records size.longest_edge = 1310720, but the visual
# tokens in the cache were produced with an area cap of exactly 1800 token cells. This value
# reproduces all 2297 cached CIRR validation counts and all 8619 FashionIQ ones; 1310720 does
# not (267 of 2297 differ). Keep the verified value, do not read the recorded one.
MAX_PIXELS = 1_843_200
NATIVE_GRID = 14


def smart_resize(height: int, width: int) -> tuple[int, int]:
    """Reproduce transformers' Qwen2VL/Qwen3VL smart_resize with this checkpoint's limits."""
    if height < 1 or width < 1:
        raise ValueError(f"Image size must be positive, got {height}x{width}")
    height_bar = round(height / FACTOR) * FACTOR
    width_bar = round(width / FACTOR) * FACTOR
    if height_bar * width_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        height_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        width_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif height_bar * width_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        height_bar = math.ceil(height * beta / FACTOR) * FACTOR
        width_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return height_bar, width_bar


def token_grid(height: int, width: int) -> tuple[int, int]:
    """Visual token grid (rows, columns) of the frozen encoder for this original image size."""
    height_bar, width_bar = smart_resize(height, width)
    rows, columns = height_bar // FACTOR, width_bar // FACTOR
    if rows < 1 or columns < 1:
        raise ValueError(f"Degenerate token grid {rows}x{columns} for {height}x{width}")
    return rows, columns


def image_sizes(bench, names):
    """Original (height, width) per gallery name, read from headers only."""
    sizes = []
    for name in names:
        path = Path(bench.image_paths[name])
        if not path.is_file():
            raise FileNotFoundError(f"Missing gallery image {path}")
        with Image.open(path) as handle:
            width, height = handle.size
        sizes.append((int(height), int(width)))
    return sizes


def grids(bench, names):
    """Visual token grid per name. Order matches `names`, not the gallery order."""
    return [token_grid(height, width) for height, width in image_sizes(bench, names)]


def overlap_weights(rows: int, columns: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Area overlap between each Qwen token cell and each native patch, rows normalised.

    Cells are compared in normalised image coordinates because both processors map the whole
    image onto their grid. Rows therefore sum to one, and every token receives a convex
    combination of native patches instead of a nearest-patch lookup.
    """
    if rows < 1 or columns < 1:
        raise ValueError(f"Invalid token grid {rows}x{columns}")
    token_y = torch.arange(rows + 1, device=device, dtype=dtype) / rows
    token_x = torch.arange(columns + 1, device=device, dtype=dtype) / columns
    patch_y = torch.arange(NATIVE_GRID + 1, device=device, dtype=dtype) / NATIVE_GRID
    patch_x = torch.arange(NATIVE_GRID + 1, device=device, dtype=dtype) / NATIVE_GRID

    def overlaps(token_edges: torch.Tensor, patch_edges: torch.Tensor) -> torch.Tensor:
        low = torch.maximum(token_edges[:-1, None], patch_edges[None, :-1])
        high = torch.minimum(token_edges[1:, None], patch_edges[None, 1:])
        return (high - low).clamp_min(0)

    # overlap[i, j, r, c] = overlap_y[i, r] * overlap_x[j, c] for token cell (i, j).
    weight = (overlaps(token_y, patch_y)[:, None, :, None]
              * overlaps(token_x, patch_x)[None, :, None, :]).reshape(
        rows * columns, NATIVE_GRID * NATIVE_GRID)
    total = weight.sum(1, keepdim=True)
    if not (total > 0).all():
        raise ValueError("A visual token cell overlaps no native patch")
    return weight / total


def register(native: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """Resample one image's [196, d] native patch map onto its [rows*columns, d] token grid."""
    if native.ndim != 2 or native.size(0) != NATIVE_GRID ** 2:
        raise ValueError(f"Expected [{NATIVE_GRID ** 2}, d] native patches, got {tuple(native.shape)}")
    weight = overlap_weights(rows, columns, native.device, torch.float32)
    return (weight @ native.float()).to(native.dtype)


def register_batch(native: torch.Tensor, grid_list) -> torch.Tensor:
    """Resample a batch whose per-image grids differ, returning one [tokens, d] block per image."""
    if native.ndim != 3 or native.size(1) != NATIVE_GRID ** 2:
        raise ValueError(f"Expected [b, {NATIVE_GRID ** 2}, d] native patches, got {tuple(native.shape)}")
    if len(grid_list) != native.size(0):
        raise ValueError(f"{len(grid_list)} grids for {native.size(0)} images")
    blocks = [register(native[i], rows, columns) for i, (rows, columns) in enumerate(grid_list)]
    return torch.cat(blocks)


def check_split(bench, names, lengths) -> dict:
    """Verify the recovered grid against cached token counts. Any mismatch is a hard error."""
    reported = torch.as_tensor(lengths, dtype=torch.long).reshape(-1).tolist()
    if len(reported) != len(names):
        raise ValueError(f"{len(reported)} cached lengths for {len(names)} images")
    recovered = grids(bench, names)
    wrong = [(name, grid, count) for name, grid, count in
             zip(names, recovered, reported, strict=True) if grid[0] * grid[1] != count]
    if wrong:
        name, grid, count = wrong[0]
        raise ValueError(f"{len(wrong)} of {len(names)} images disagree with the recovered grid; "
                         f"first {name}: grid {grid} -> {grid[0] * grid[1]} tokens, cache says {count}")
    shapes = sorted({tuple(g) for g in recovered})
    return dict(images=len(names), distinct_grids=len(shapes), grids=shapes,
                rows_min=min(g[0] for g in recovered), rows_max=max(g[0] for g in recovered),
                columns_min=min(g[1] for g in recovered), columns_max=max(g[1] for g in recovered))
