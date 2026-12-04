"""Cache final-layer and mid-layer visual tokens of the validation gallery.

The existing raw cache holds the training split only, so every patch-level question
about the validation gallery has had to be answered from pooled vectors. This stores
the untruncated visual token sequence of each gallery image at two depths in one
forward pass, which is what a local (non-pooled) score needs.

Layer 14 is the midpoint of the 28-block backbone and was already measured to be the
better layer for word-to-region matching on FashionIQ while the final layer is better on
CIRR. Keeping both from the same forward makes that comparison possible on the full
gallery instead of on the 512-pair diagnostic subset.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from runtime import save_tensor, write_json
from sr_lka.encoder import FrozenReadout


EARLY = 14


@torch.inference_mode()
def capture(model, paths, layers):
    """Visual token spans of the requested blocks plus the final normalised state."""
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
    spans = final[rows[:, None], columns][valid].float().half().cpu()
    out = {layer: captured[layer][0][rows[:, None], columns][valid].float().half().cpu()
           for layer in layers}
    return out, spans, valid.sum(1).cpu(), int(valid.size(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--layers", type=int, nargs="+", default=[EARLY])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Qwen BF16 configuration requires a BF16-capable GPU.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    bench = load_split(args.data_root, args.dataset, args.split)
    names = [n for values in bench.galleries.values() for n in values]
    if args.limit:
        names = names[:args.limit]
    directory = args.runs / "_checks" / "platonic_val_patches" / args.dataset / args.split
    directory.mkdir(parents=True, exist_ok=True)

    model = FrozenReadout(args.model_path, layer=max(args.layers)).to(device).eval()
    if model.depth != 28:
        raise ValueError(f"Expected a 28-block backbone, found {model.depth}")
    layers = sorted(args.layers)
    collected = {layer: [] for layer in layers}
    finals, lengths = [], []
    spans_per_image = 0
    for a in tqdm(range(0, len(names), args.batch_size), desc=f"{args.dataset} patches"):
        paths = [bench.image_paths[n] for n in names[a:a + args.batch_size]]
        out, spans, count, width = capture(model, paths, layers)
        for layer in layers:
            collected[layer].append(out[layer])
        finals.append(spans)
        lengths.append(count)
        spans_per_image = width
    del model
    torch.cuda.empty_cache()

    stacked = {layer: torch.cat(collected[layer]) for layer in layers}
    for layer in layers:
        save_tensor(directory / f"layer-{layer}.pt", stacked[layer])
    all_lengths = torch.cat(lengths)
    save_tensor(directory / "final.pt", torch.cat(finals))
    save_tensor(directory / "lengths.pt", all_lengths)
    write_json(directory / "config.json", dict(
        dataset=args.dataset, split=args.split, images=names, layers=layers, final=True,
        patches_per_image=int(all_lengths.sum().item() / len(names)),
        padded_columns=spans_per_image, batch_size=args.batch_size, limit=args.limit))
    print("written", directory, json.dumps(dict(images=len(names),
                                                patches=int(all_lengths.sum().item()))), flush=True)


if __name__ == "__main__":
    main()
