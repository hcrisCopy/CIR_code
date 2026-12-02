"""Single-GPU parity check against the image demo shipped in the Qwen checkpoint."""

import argparse
from functools import cache
import gc
from pathlib import Path
import runpy

import torch
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize
from torch.nn import functional as F

from data import load_split
from model import CIRModel, MAX_PIXELS, MIN_PIXELS
from report import SR_LKA_LABELS
from sr_lka.encoder import SRLKAEncoder


def select_pair(bench, tokenizer):
    """Exercise real variable-length image, caption and padded pooling positions."""
    @cache
    def visual_length(name):
        with Image.open(bench.image_paths[name]) as image:
            width, height = image.size
        h, w = smart_resize(height, width, factor=32, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        return h * w // 32**2

    first = bench.queries[0]

    def lengths(q):
        v = visual_length(q.reference)
        t = len(tokenizer.encode(q.caption, add_special_tokens=False))
        return v, t, v + t, visual_length(q.target)

    initial = lengths(first)
    # Pick the most varied pair in a small prefix. Fixed-size image collections
    # still exercise variable-length edits and right-padded terminal positions.
    candidates = [(q, lengths(q)) for q in bench.queries[1:33]]
    if not candidates:
        raise ValueError("The parity check requires two training queries.")
    second, other = max(candidates, key=lambda pair: sum(a != b for a, b in zip(initial, pair[1])))
    print(f"Train pairs {first.key}, {second.key}: reference/edit/combined/target token counts "
          f"{initial}, {other}", flush=True)
    return [first, second]


def compare(label, expected, actual):
    if expected.shape != actual.shape or expected.shape != (2, 2048):
        raise ValueError(f"{label}: expected two 2048-d vectors, got {expected.shape}, {actual.shape}")
    max_diff = (expected - actual).abs().amax().item()
    min_cos = F.cosine_similarity(expected, actual, dim=1).amin().item()
    print(f"{label:<26} max_abs={max_diff:.8g}  min_cos={min_cos:.8f}", flush=True)
    if not (max_diff <= 0.0005 and min_cos >= 0.99999):
        raise AssertionError(f"{label}: parity requires max_abs <= 0.0005 and min_cos >= 0.99999")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], default="cirr")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The comparison requires one BF16-capable GPU")
    torch.manual_seed(42)
    bench = load_split(args.data_root, args.dataset, "train", show_progress=True)
    script = args.model_path / "scripts" / "qwen3_vl_embedding.py"
    official_class = runpy.run_path(str(script))["Qwen3VLEmbedder"]
    official = official_class(str(args.model_path), dtype=torch.bfloat16,
                              attn_implementation="sdpa", local_files_only=True)
    pair = select_pair(bench, official.processor.tokenizer)
    refs = [str(bench.image_paths[q.reference]) for q in pair]
    targets = [str(bench.image_paths[q.target]) for q in pair]
    edits = [q.caption for q in pair]
    queries = [{"image": image, "text": edit} for image, edit in zip(refs, edits)]
    expected_query = official.process(queries).float().cpu()
    expected_gallery = official.process([{"image": image} for image in targets]).float().cpu()
    del official
    gc.collect()
    torch.cuda.empty_cache()

    for mode in ("base", *SR_LKA_LABELS):
        if mode == "base":
            model = CIRModel(args.model_path, mode=mode)
        else:
            model = SRLKAEncoder(args.model_path, mode=mode, layer=28, dim=256, basis_rank=32)
            if mode in {"sr_lka", "sr_lka_subspace", "sr_lka_random"}:
                # A nonzero identity map exercises the SVD path in this initialization check.
                # Training fits the calibration on train images before learning the update.
                model.set_calibration(torch.eye(model.hidden_size))
        model.to("cuda").eval()
        query = model.encode_query(refs, edits).cpu()
        gallery = model.encode_gallery(targets).cpu()
        if mode == "base":
            compare("official vs base query", expected_query, query)
            compare("official vs base gallery", expected_gallery, gallery)
            # A zero-initialized external adapter returns its FP32-normalized native query.
            # The frozen gallery retains Qwen's original BF16 normalization.
            expected_query, expected_gallery = F.normalize(query, dim=-1), gallery
        else:
            compare(f"unit base vs {mode} query", expected_query, query)
            compare(f"base vs {mode} gallery", expected_gallery, gallery)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
