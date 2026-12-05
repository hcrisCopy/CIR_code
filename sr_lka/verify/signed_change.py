"""Compare a signed change statistic with the unsigned one inside CIRR candidate groups.

Every method the project has tried compares an edit word with the candidate image, or with a
magnitude of change. Both are direction blind: <h, c> - <h, r> enters as a square or an absolute
value, so "longer" and "shorter" score the same. CIRR's subset metric asks exactly the question
that sign answers, and all six candidates share the reference, so any query-level constant cancels.

At layer L the caption tokens and the visual patches are two spans of one residual stream, so
<h_w, patch> is a legitimate compatibility without fitting a cross-space map. This script scores
each group member with three statistics and reports within-group accuracy:

    exist     sum_w max_k <h_w, c_k>                 the form already falsified as "attribute present"
    absolute  sum_w |<h_w, mean_k a_wk (c_k - r_k)>| the magnitude-only version
    signed    sum_w  <h_w, mean_k a_wk (c_k - r_k)>  the version this round tests

a_wk is the word-to-reference-patch support, so the change is read where the word applies.

Outputs (relative to --runs):
    _checks/verify_signed_change/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from runtime import digest_file, distributed, read_json, save_tensor, write_json
from sr_lka.features import load_tensor


def patch_index(path, names):
    """Flat patch tensor plus the per-image slice boundaries, keyed by image name."""
    value = load_tensor(path)
    lengths = load_tensor(path.parent / "lengths.pt")
    config = read_json(path.parent / "config.json")
    if config["images"] != list(names):
        raise ValueError(f"Patch cache order differs from the benchmark: {path}")
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    if offsets[-1] != value.shape[0]:
        raise ValueError("Patch row count does not match the reported lengths")
    return value, offsets


def word_spans(directory, keys):
    """Per-query token spans from the layer cache, returned in query order."""
    shards = sorted((directory / "queries").glob("*.pt"))
    spans = {}
    for path in tqdm(shards, desc="Read layer edit tokens"):
        part = load_tensor(path)
        tokens, offsets = part["tokens"].float(), part["offsets"]
        for i, key in enumerate(part["ids"]):
            start, end = int(offsets[i]), int(offsets[i + 1])
            spans[key] = tokens[start:end]
    missing = [k for k in keys if k not in spans]
    if missing:
        raise KeyError(f"{len(missing)} queries have no cached layer tokens, e.g. {missing[0]}")
    return spans


def centred(value):
    """Remove the shared residual-stream offset, then use unit vectors so norms cannot dominate."""
    value = value.float()
    value = value - value.mean(0, keepdim=True)
    return F.normalize(value, p=2, dim=-1)


@torch.inference_mode()
def statistics(reference, candidate, words):
    """Per-word strongest response in one image; the three statistics differ only in how they use it.

    Images have different patch counts, so a support map cannot be carried from the reference to a
    candidate. The per-word maximum is well defined on both sides and keeps the comparison exact:
    the three statistics share the same evidence and differ only by the reference subtraction and
    the sign, which is the single factor this experiment is meant to isolate.
    """
    r, c, h = centred(reference), centred(candidate), centred(words)
    here, there = (h @ c.T).amax(1), (h @ r.T).amax(1)
    change = here - there
    return change.sum(), here.sum(), change.abs().sum()


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    patches, offsets = patch_index(args.runs / args.cache, list(bench.image_paths))
    position = {n: i for i, n in enumerate(bench.image_paths)}
    directory = args.runs / args.dataset / "main/cache/layer-edits" / f"layer-{args.layer}" / args.split / "all"
    spans = word_spans(directory, [q.key for q in bench.queries])
    rows = list(range(len(bench.queries))) if args.limit <= 0 else list(range(0, len(bench.queries), max(1, len(bench.queries) // args.limit)))
    records = []
    for row in tqdm(rows, desc="Signed versus unsigned change inside each group", disable=rank != 0):
        query = bench.queries[row]
        group = [n for n in query.group if n != query.reference]
        if query.target not in group:
            raise ValueError(f"Labelled target missing from its group for {query.key}")
        words = spans[query.key].to(device)
        reference = patches[offsets[position[query.reference]]:offsets[position[query.reference] + 1]].to(device)
        values = {"signed": [], "exist": [], "absolute": []}
        for name in group:
            candidate = patches[offsets[position[name]]:offsets[position[name] + 1]].to(device)
            signed, exist, absolute = statistics(reference, candidate, words)
            values["signed"].append(float(signed))
            values["exist"].append(float(exist))
            values["absolute"].append(float(absolute))
        records.append(dict(key=query.key, target=group.index(query.target),
                            scores={k: v for k, v in values.items()}))
    report = dict(dataset=args.dataset, split=args.split, layer=args.layer,
                  queries=len(records), chance=100.0 / len(records[0]["scores"]["signed"]), metrics={},
                  cache=args.cache, source=digest_file(Path(__file__)))
    for name in ("exist", "absolute", "signed"):
        first, auc = 0, []
        for record in records:
            value = np.asarray(record["scores"][name], dtype=np.float64)
            order = np.argsort(-value, kind="stable")
            first += int(order[0] == record["target"])
            positive = value[record["target"]]
            negatives = np.delete(value, record["target"])
            # Probability that the target outscores a random same-group distractor.
            auc.append(float((positive > negatives).mean() + .5 * (positive == negatives).mean()))
        report["metrics"][name] = dict(subset_at1=100.0 * first / len(records), auc=100.0 * float(np.mean(auc)))
        print(name, report["metrics"][name], flush=True)
    dest = args.runs / "_checks/verify_signed_change" / args.dataset / args.split
    if rank == 0:
        dest.mkdir(parents=True, exist_ok=True)
        # Per-query records let later rounds compare a local pick against the archived pipeline pick.
        save_tensor(dest / "records.pt", dict(
            keys=[r["key"] for r in records], target=[r["target"] for r in records],
            signed=[torch.tensor(r["scores"]["signed"]) for r in records],
            exist=[torch.tensor(r["scores"]["exist"]) for r in records],
            absolute=[torch.tensor(r["scores"]["absolute"]) for r in records]))
        write_json(dest / "summary.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("cirr",))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--layer", type=int, default=14, choices=(7, 14))
    parser.add_argument("--cache", default="../assets/qwen/visual_patches/cirr/val/layer-14.pt")
    parser.add_argument("--limit", type=int, default=0, help="0 scores every query.")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli = parser.parse_args()
    if cli.layer == 7:
        cli.cache = "../assets/qwen/visual_patches/cirr/val/layer-7.pt"
    with distributed() as runtime:
        run(cli, *runtime)
