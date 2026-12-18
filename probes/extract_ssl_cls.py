"""Extract single-vector frozen SSL [CLS] embeddings aligned to existing global/<split>/index.json.

Used for backbone-agnostic V4.0 PPDS-CIR ablations (e.g. swapping DINOv3-ViT-L/16 with
DINOv2-ViT-L/14 via `--ssl-field dinov2_cls`). Writes `<assets>/<dataset>/global/<split>/<field>.f16`
with strict row alignment to `index.json`, supporting resume and `--clean`.

Example (run from CIR_code/):
  python probes/extract_ssl_cls.py --dataset cirr --split train --field dinov2_cls \
    --model-path ../CIR_data/pretrained/dinov2-large --resolution 336 --batch-size 128
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes", "circo"])
    p.add_argument("--split", required=True, choices=["train", "val", "test1", "gallery"])
    p.add_argument("--field", default="dinov2_cls", help="Output array name in global/<split>/ (must be in assets.DTYPES).")
    p.add_argument("--model-path", type=Path, default=Path("../CIR_data/pretrained/dinov2-large"))
    p.add_argument("--resolution", type=int, default=336,
                   help="Input square resolution (336 = 24*14 for DINOv2-ViT-L/14, matching DINOv3 @ 336px).")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    if args.field not in assets.DTYPES:
        raise ValueError(f"Unknown field {args.field!r}; register it in assets.SSL_EXTRA_SHAPES & assets.DTYPES.")
    expected_dim = assets.row_shape(args.field)[0]

    g_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    ids = assets.read_index(g_dir)
    out_file = assets.flat_path(g_dir, args.field)
    meta_file = g_dir / f"{args.field}_meta.json"

    if out_file.is_file() and meta_file.is_file() and not args.clean:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        expected_bytes = len(ids) * expected_dim * np.dtype(assets.DTYPES[args.field]).itemsize
        if (
            meta.get("count") == len(ids)
            and meta.get("model") == args.model_path.name
            and int(meta.get("resolution", -1)) == int(args.resolution)
            and out_file.stat().st_size == expected_bytes
        ):
            print(f"[SKIP] Already extracted: {out_file} ({len(ids)} x {expected_dim}d)", flush=True)
            return

    bench = load_split(args.data_root, args.dataset, args.split, 0, show_progress=False)
    missing = [name for name in ids if name not in bench.image_paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images in {g_dir}/index.json missing from {args.dataset}/{args.split}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(str(args.model_path)).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(str(args.model_path))
    processor.size = {"height": int(args.resolution), "width": int(args.resolution)}
    if getattr(processor, "do_center_crop", False):
        processor.do_center_crop = False
    if getattr(processor, "crop_size", None) is not None:
        processor.crop_size = {"height": int(args.resolution), "width": int(args.resolution)}
    hidden_dim = int(model.config.hidden_size)
    if hidden_dim != expected_dim:
        raise ValueError(f"{args.model_path} hidden_size={hidden_dim}, expected {expected_dim} for field {args.field!r}.")

    t0 = time.perf_counter()
    if args.clean and out_file.is_file():
        out_file.unlink()
    assets.allocate(g_dir, args.field, len(ids))
    table = assets.open_rows(g_dir, args.field, len(ids), mode="r+")

    def _load_rgb(name):
        with Image.open(bench.image_paths[name]) as img:
            return img.convert("RGB")

    pool = ThreadPoolExecutor(max_workers=args.num_workers) if args.num_workers > 1 else None
    try:
        for s in tqdm(range(0, len(ids), args.batch_size), desc=f"{args.field} {args.dataset}/{args.split}", unit="batch"):
            e = min(s + args.batch_size, len(ids))
            batch_ids = ids[s:e]
            imgs = list(pool.map(_load_rgb, batch_ids)) if pool is not None else [_load_rgb(n) for n in batch_ids]
            pixels = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(pixel_values=pixels, return_dict=True)
            cls = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
            table[s:e] = cls.cpu().numpy().astype(np.float16)
        table.flush()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    meta_file.write_text(json.dumps({
        "dataset": args.dataset,
        "split": args.split,
        "field": args.field,
        "model": args.model_path.name,
        "resolution": int(args.resolution),
        "count": len(ids),
        "dim": hidden_dim,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"[DONE] {out_file} ({len(ids)} x {hidden_dim}d) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
