"""Score a validation split with the SCVER slot branch and report the official metrics.

This stage answers one question before any fusion is attempted: does the slot representation
of a candidate, built from frozen Qwen tokens and registered DINOv3 patches, retrieve on its
own? It ranks the complete gallery with `metrics.rank_query` and aggregates with
`metrics.summarize`, so the numbers are on the same protocol as every published result.

The published parent scores are not reproduced here. Their intermediates
(`_checks/platonic_dual_readout`) were removed during a data-disk cleanup, and the archived
rankings store only each query's target rank, not the full ordering, so a ranked fusion cannot
be reconstructed from them either. Fusion therefore waits for a run that has the parent scores.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import read_json, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.task_edit_tokens import load_task_edit_tokens
from scver.cache import DinoPatches, GridIndex, VisualTokens, evidence_inputs
from scver.data import chunks
from scver.model import SCVER


def gallery_order(runs: Path, dataset: str, split: str) -> list[str]:
    """The image order the frozen caches use for this split."""
    return read_json(runs / "_checks/platonic_val_patches" / dataset / split
                     / "config.json")["images"]


def load_model(path: Path, device, random_init: bool = False):
    state = load_tensor(path)
    config = state["config"]
    model = SCVER(hidden=2048, native=config["native_width"], token_width=config["text_width"],
                  dim=config["dim"], slots=config["slots"], factors=config["factors"],
                  eta=config["eta"], slot_temperature=config["slot_temperature"],
                  local_temperature=config["local_temperature"]).to(device)
    if not random_init:
        model.load_state_dict(state["model"])
    model.eval()
    return model, config


def pooled_scores(model, selector, candidate_slots):
    """Sum_f beta_f * cos(e'_f, mean_s z_s): a matcher that pools instead of taking a maximum."""
    prototype = F.normalize(selector["target"].float(), dim=-1)
    pooled = F.normalize(candidate_slots.float().mean(2), dim=-1)
    cosine = torch.einsum("bfd,bjd->bfj", prototype, pooled)
    return (selector["beta"][..., None] * cosine).sum(1)


@torch.inference_mode()
def slot_table(model, visual, dino, grid, device, batch=48):
    pieces = [None] * len(visual.names)
    for group in visual.blocks_rows():
        ranked = sorted(group, key=lambda row: int(visual.lengths[row]))
        for start in range(0, len(ranked), batch):
            rows = torch.tensor(ranked[start:start + batch], dtype=torch.long)
            qwen, native, mask = evidence_inputs(visual, dino, grid, rows)
            out = model.slot_table(qwen.to(device), native.to(device), mask.to(device)).float()
            for offset, row in enumerate(rows.tolist()):
                pieces[row] = out[offset]
    if any(piece is None for piece in pieces):
        raise ValueError("Some gallery images received no slot")
    return torch.stack(pieces)


def run(args, device):
    bench = load_split(args.data_root, args.dataset, args.split, show_progress=True)
    names = gallery_order(args.runs, args.dataset, args.split)
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("Gallery order contains duplicates")
    needed = ({q.reference for q in bench.queries} | {q.target for q in bench.queries})
    outside = sorted(n for n in needed if n not in index)
    if outside:
        raise KeyError(f"{len(outside)} query images are absent from the gallery cache, "
                       f"first {outside[0]}")

    model, config = load_model(args.runs / "scver" / args.dataset / args.arm / args.run
                               / "model.pt", device, args.random_init)
    if args.random_init:
        print("random init: weights are freshly seeded, the checkpoint is NOT loaded", flush=True)
    visual = VisualTokens(args.runs, args.dataset, args.split, names)
    dino = DinoPatches(args.runs, args.dataset, args.split, names)
    grid = GridIndex(args.runs, args.dataset, args.split, bench, names)
    directory = args.runs / "_checks" / "platonic_task_edit_tokens" / args.dataset / args.split
    tokens = load_task_edit_tokens(directory, [q.key for q in bench.queries], device=device)

    slots = slot_table(model, visual, dino, grid, device)
    if slots.shape[0] != len(names):
        raise ValueError(f"Slot table {tuple(slots.shape)} does not match {len(names)} images")
    print(f"gallery slots {tuple(slots.shape)}", flush=True)

    rows = torch.arange(min(len(bench.queries), args.limit or len(bench.queries)))
    columns = {category: [index[n] for n in members] for category, members in bench.galleries.items()}
    lookup = {category: {n: i for i, n in enumerate(members)}
              for category, members in bench.galleries.items()}
    records = []
    for start in range(0, len(rows), args.batch):
        chunk = rows[start:start + args.batch]
        queries = [bench.queries[int(i)] for i in chunk]
        references = torch.tensor([index[q.reference] for q in queries], dtype=torch.long)
        qwen, native, mask = evidence_inputs(visual, dino, grid, references)
        # The text-swap control keeps the reference and replaces only the instruction, so a
        # pipeline that ignores the edit text scores exactly as well as with the real one.
        text_rows = chunk.to(device)
        if args.swap_text:
            generator = torch.Generator().manual_seed(42)
            text_rows = text_rows[torch.randperm(len(text_rows), generator=generator)]
        late, early, text_mask = tokens.batch(text_rows)
        out = model.encode(qwen.to(device), native.to(device), mask.to(device),
                           tokens.terminal[text_rows], late, early, text_mask)
        if args.match == "pooled":
            scores = pooled_scores(model, out["selector"], slots[None])
        else:
            scores = model.slot_scores(out["selector"], slots[None])
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite slot scores")
        scores = scores.float().cpu()
        for position, query in enumerate(queries):
            gallery = columns[query.category]
            value = scores[position, gallery]
            if value.numel() != len(bench.galleries[query.category]):
                raise ValueError(f"Score width disagrees with the {query.category} gallery")
            records.append(rank_query(query, bench.galleries[query.category], value,
                                      lookup[query.category]))
    if len({r["key"] for r in records}) != len(records):
        raise ValueError("Duplicate query keys in the scored rows")

    result = summarize(args.dataset, records)
    result.update(dataset=args.dataset, split=args.split, protocol=PROTOCOL, arm=args.arm,
                  run=args.run, queries=len(records), scope=scope_signature(bench),
                  gallery=len(names), matcher=args.match, random_init=bool(args.random_init),
                  text_swapped=bool(args.swap_text),
                  slot_config=dict(slots=config["slots"], dim=config["dim"],
                                   factors=config["factors"]))
    tag = args.tag or f"{args.match}" + ("-random" if args.random_init else "") \
        + ("-swapped" if args.swap_text else "")
    destination = args.runs / "scver" / args.dataset / args.arm / args.run / f"eval_{args.split}_{tag}"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "metrics.json", result)
    print(json.dumps(result["metrics"], ensure_ascii=False), flush=True)

    published = args.runs / args.dataset / "sr_lka_short_readout" / "eval" / "short_readout" \
        / args.split / "all" / "complete.json"
    if published.is_file() and args.limit == 0:
        reference = read_json(published)["metrics"]
        write_json(destination / "comparison.json", dict(
            published_short_readout=reference, scver_slot_only=result["metrics"],
            note="Slot branch alone, ranked on the complete gallery. The published row is the "
                 "three-way short-instruction pipeline; these are not a fused result."))
        print("published short_readout:", json.dumps(reference, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--arm", default="slots", choices=("slots", "full"))
    parser.add_argument("--run", default="arm2_v1")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="0 scores every query")
    parser.add_argument("--match", default="max", choices=("max", "pooled"),
                        help="Cross-image evidence matcher: smooth maximum over slots, or slot mean")
    parser.add_argument("--random-init", action="store_true",
                        help="Score the architecture with freshly seeded weights as a control")
    parser.add_argument("--swap-text", action="store_true",
                        help="Replace each instruction with another query's as a control")
    parser.add_argument("--tag", default="", help="Suffix for the written result directory")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must not be negative")
    torch.manual_seed(42)
    run(args, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
