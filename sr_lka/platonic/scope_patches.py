"""Cache untruncated visual tokens of any split at selected depths.

The pooled cache answers "what is in this image" but not "where", and the local score
needs the latter. One forward pass captures every requested depth plus the final
normalised state, so a multi-depth comparison costs the same as a single depth.

Images default to the order of the DINOv3 patch cache when one exists. Both caches are
then indexed by the same row, which is what lets a word-to-patch alignment measured on
DINOv3 dense features be applied to a Qwen depth without a name lookup in between.

Tables are written as fixed-boundary shards. The training gallery is tens of gigabytes
per layer, so it is never assembled in one tensor; each shard is complete on its own and
a relaunch skips the shards already on disk.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from runtime import save_tensor, write_json
from sr_lka.encoder import FrozenReadout
from sr_lka.platonic.patch_store import (CURRENT, native_order, open_store,
                                         patch_directory)


DEPTHS = (7, 14)


@torch.inference_mode()
def capture(model, paths, layers, want_final):
    """Visual token spans of the requested blocks, plus the final state when asked.

    A pre-hook on block L sees the sequence that block consumes, which is the state the
    layer leaves to its successor. Reading it this way keeps every depth and the final
    output in one forward without materialising 28 intermediate sequences.
    """
    inputs, layout = model._inputs(paths, None)
    captured = {layer: [] for layer in layers}
    hooks = []
    for layer in layers:
        if not 1 <= layer < model.depth:
            raise ValueError(f"Layer {layer} is outside the backbone depth {model.depth}")
        hooks.append(model.backbone.language_model.layers[layer].register_forward_pre_hook(
            lambda _module, args, layer=layer: captured[layer].append(args[0])))
    try:
        final = model.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    rows = torch.arange(len(paths), device=final.device)
    columns, valid = layout.visual.columns, layout.visual.valid
    if int(valid.sum(1).min()) < 1:
        raise ValueError("A gallery image produced no visual token")
    out = {layer: captured[layer][0][rows[:, None], columns][valid].float().half().cpu()
           for layer in layers}
    spans = (final[rows[:, None], columns][valid].float().half().cpu()
             if want_final else None)
    return out, spans, valid.sum(1).cpu(), int(valid.size(1))


def image_order(args, bench):
    """Gallery names in the order both caches will share.

    Only reference images are ever needed for a word-to-patch alignment, and on
    FashionIQ that is half the gallery. Extracting the whole training gallery therefore
    stays optional rather than the default.
    """
    if args.images_from == "gallery":
        names = [n for values in bench.galleries.values() for n in values]
    else:
        native = native_order(args.runs, args.dataset, args.split)
        if native is None:
            if args.images_from == "native":
                raise FileNotFoundError(
                    f"No DINOv3 patch order for {args.dataset}/{args.split}; "
                    f"either extract it first or pass --images-from gallery")
            names = [n for values in bench.galleries.values() for n in values]
        else:
            outside = [n for n in native if n not in bench.image_paths]
            if outside:
                raise KeyError(f"{len(outside)} DINOv3 cache images have no file path, "
                               f"first: {outside[0]}")
            names = list(native)
    if args.images_from == "refs":
        wanted = {q.reference for q in bench.queries}
        kept = [n for n in names if n in wanted]
        if not kept:
            raise ValueError("No reference image of this split is in the chosen order")
        names = kept
    if len(set(names)) != len(names):
        raise ValueError("The chosen image order contains duplicate names")
    if args.limit:
        names = names[:args.limit]
    return names


def shard_path(directory, start, end, layer):
    return directory / f"{start:06d}-{end:06d}.layer-{layer}.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("train", "val", "test1"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard", type=int, default=512, help="Images per shard file")
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEPTHS))
    parser.add_argument("--images-from", default="native",
                        choices=("native", "native-or-gallery", "gallery", "refs"),
                        help="Share the DINOv3 patch cache's image order when available; "
                             "refs keeps only the query reference images")
    parser.add_argument("--final", action="store_true",
                        help="Also store the final state; it already exists for train")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Qwen BF16 configuration requires a BF16-capable GPU.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    bench = load_split(args.data_root, args.dataset, args.split)
    names = image_order(args, bench)
    directory = args.runs / "_checks" / CURRENT / args.dataset / args.split
    directory.mkdir(parents=True, exist_ok=True)
    layers = sorted(args.layers)
    identity = dict(dataset=args.dataset, split=args.split, images=names, layers=layers,
                    final=bool(args.final), batch_size=args.batch_size,
                    shard=args.shard, images_from=args.images_from,
                    model_path=str(args.model_path))
    # The image order is written before extraction so a reader can map names to rows even
    # if the run is interrupted and resumed later.
    existing = directory / "config.json"
    if existing.exists():
        old = json.load(open(existing))
        if old.get("images") != names:
            raise ValueError(f"{existing} records a different image order; a resumed run "
                             f"must cover the same gallery")
        lost = [layer for layer in old.get("layers", []) if layer not in layers]
        if lost:
            raise ValueError(f"{existing} already holds layers {lost}; request them too so "
                             f"the recorded depth list stays true")
        if old.get("final") and not args.final:
            raise ValueError(f"{existing} also holds the final state; pass --final")
    if rank == 0:
        write_json(existing, dict(identity, patches_per_image=None, padded_columns=None))

    model = FrozenReadout(args.model_path, layer=max(layers)).to(device).eval()
    if model.depth != 28:
        raise ValueError(f"Expected a 28-block backbone, found {model.depth}")

    total_patches, width = 0, 0
    boundaries = list(shards(len(names), args.shard, rank, world))
    done = 0
    for start, end in tqdm(boundaries, desc=f"{args.dataset}/{args.split} shards",
                           disable=rank != 0):
        wanted = [shard_path(directory, start, end, layer) for layer in layers]
        if args.final:
            wanted.append(shard_path(directory, start, end, "final"))
        lengths_path = directory / f"{start:06d}-{end:06d}.lengths.pt"
        if lengths_path.exists() and all(p.exists() for p in wanted):
            done += 1
            continue
        collected = {layer: [] for layer in layers}
        finals, counts = [], []
        for a in range(start, end, args.batch_size):
            b = min(a + args.batch_size, end)
            paths = [bench.image_paths[n] for n in names[a:b]]
            out, spans, count, width = capture(model, paths, layers, args.final)
            for layer in layers:
                collected[layer].append(out[layer])
            if args.final:
                finals.append(spans)
            counts.append(count)
        all_counts = torch.cat(counts)
        if int(all_counts.sum()) != sum(t.size(0) for t in collected[layers[0]]):
            raise ValueError(f"shard {start}-{end}: spans disagree with token counts")
        for layer in layers:
            save_tensor(shard_path(directory, start, end, layer),
                        dict(tokens=torch.cat(collected[layer]), lengths=all_counts))
        if args.final:
            save_tensor(shard_path(directory, start, end, "final"),
                        dict(tokens=torch.cat(finals), lengths=all_counts))
        save_tensor(lengths_path, all_counts)
        total_patches += int(all_counts.sum())
    del model
    torch.cuda.empty_cache()

    if rank == 0:
        store = open_store(args.runs, args.dataset, args.split)
        counts = store.lengths()
        if len(counts) != len(names):
            raise ValueError(f"cache holds {len(counts)} rows but {len(names)} were planned")
        write_json(directory / "config.json", dict(
            identity, patches_per_image=int(sum(counts) / max(len(counts), 1)),
            padded_columns=width, skipped_shards=done))
        print("written", directory, json.dumps(dict(images=len(names),
                                                    patches=sum(counts),
                                                    layers=layers, final=args.final,
                                                    skipped=done)), flush=True)


if __name__ == "__main__":
    main()
