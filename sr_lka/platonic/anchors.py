"""Transfer query-to-training-image neighborhoods into a second frozen image space."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, whiten


def normalized_coords(train, val, width):
    center, projection = whiten(train, width)
    return tuple(F.normalize((x - center) @ projection, dim=1) for x in (train, val))


def select_anchors(train, val, k):
    """Rank training images with the entire native head. Exclude exact reference image IDs."""
    if len(train.replay.names) < k + 2:
        raise ValueError("Too few training images for the chosen neighborhood size")
    by_name = {name: i for i, name in enumerate(train.replay.names)}
    dev = val.base_query.device
    refs = torch.tensor([by_name.get(q.reference, -1) for q in val.replay.bench.queries], device=dev)
    scores, indices = [], []
    for rows in tqdm(torch.arange(len(refs), device=dev).split(128), desc="Retrieve training anchors"):
        similarities = val.base_query[rows] @ train.base_gallery.T + val.location[rows] @ train.coords.T
        present = torch.where(refs[rows] >= 0)[0]
        similarities[present, refs[rows][present]] = -torch.inf
        # One spare makes leave-self-out scoring possible for every candidate.
        values, ids = similarities.topk(k + 1, dim=1)
        if not values.isfinite().all():
            raise ValueError("Non-finite native training anchor score")
        scores.append(values)
        indices.append(ids)
    return torch.cat(scores), torch.cat(indices)


def neighborhood_scores(anchor_vectors, candidates, ids, logits, anchor_to_candidate):
    """Read a weighted candidate-to-anchor cosine; remove candidate self matches exactly."""
    top = ids[:, :-1]
    weights = logits[:, :-1].softmax(dim=1)
    prototype = (weights.unsqueeze(-1) * anchor_vectors[top]).sum(1)
    similarities = prototype @ candidates.T
    # If a training anchor also occurs in the validation index, replace it with
    # the spare for that candidate only. Other candidates retain the same readout.
    candidate_ids = anchor_to_candidate[top]
    rows, positions = torch.where(candidate_ids >= 0)
    if len(rows):
        cols = candidate_ids[rows, positions]
        adjusted = logits[rows].clone()
        adjusted[torch.arange(len(rows), device=rows.device), positions] = -torch.inf
        local_cosine = (anchor_vectors[ids[rows]] * candidates[cols, None]).sum(-1)
        similarities[rows, cols] = (adjusted.softmax(dim=1) * local_cosine).sum(1)
    return similarities


@torch.inference_mode()
def run(args):
    stage = native_stage(args)
    metrics_path = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    official = read_json(metrics_path)
    folder = args.runs / "_checks/platonic_anchors" / args.dataset
    config = dict(dataset=args.dataset, neighbors=args.neighbors, temperature=args.temperature,
                  rank=args.rank, weight=args.weight, protocol=PROTOCOL, seed=42,
                  adapter=digest_file(stage / "adapter.pt"), raw_metrics=digest_file(metrics_path),
                  dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")},
                  source=digest_file(Path(__file__)), transfer_source=digest_file(Path(__file__).with_name("transfer.py")))
    with stage_directory(folder, config, args.clean, 0):
        if (folder / "summary.json").is_file():
            print(f"Completed anchor experiment: {folder}", flush=True)
            return
        train = load_native(args, "train")
        val = load_native(args, "val")
        bench = val.replay.bench
        if (official["protocol"] != PROTOCOL or official["partial"] or official["scope_sha256"] != scope_signature(bench)
                or official["queries"] != len(bench.queries)):
            raise ValueError("Cannot verify the official validation scope")
        scores, ids = select_anchors(train, val, args.neighbors)
        logits = scores / args.temperature
        q_train, q_val = normalized_coords(train.replay.images, val.replay.images, args.rank)
        d_train, d_val = normalized_coords(load_dino(args, "train", train.replay),
                                           load_dino(args, "val", val.replay), args.rank)
        by_name = {name: i for i, name in enumerate(val.replay.names)}
        anchor_to_candidate = torch.tensor([by_name.get(name, -1) for name in train.replay.names], device=ids.device)
        summary = dict(protocol=PROTOCOL, official=official["metrics"], train_anchors=len(train.replay.names),
                       overlapping_ids=int((anchor_to_candidate >= 0).sum()),
                       effective_neighbors=float((1 / logits[:, :-1].softmax(1).square().sum(1)).mean()), arms={})
        del train
        native = []
        qwen_control = []
        # All arms use the same anchor identities, kernel weights and coordinate budget.
        for arm in ("native", "qwen_anchors", "dino_anchors", "dino_minus_qwen"):
            def score(rows):
                result = val.scores(rows)
                if arm in ("qwen_anchors", "dino_minus_qwen"):
                    q = neighborhood_scores(q_train, q_val, ids[rows], logits[rows], anchor_to_candidate)
                    result = result + (args.weight if arm == "qwen_anchors" else -args.weight) * q
                if arm in ("dino_anchors", "dino_minus_qwen"):
                    d = neighborhood_scores(d_train, d_val, ids[rows], logits[rows], anchor_to_candidate)
                    result = result + args.weight * d
                return result

            path = folder / f"ranks_{arm}.json"
            if path.is_file():
                ranks = read_json(path)
                result = summarize(args.dataset, ranks)
            else:
                ranks = []
                result = score_replay(val.replay, score, records=ranks)
                write_json(path, ranks)
            if arm == "native":
                native = ranks
            if arm == "qwen_anchors":
                qwen_control = ranks
            result["compared_with_native"] = effects(bench, ranks, native)
            result["cutoff_changes"] = paired_cutoffs(args.dataset, native, ranks)
            if arm == "dino_anchors":
                result["compared_with_qwen_anchors"] = effects(bench, ranks, qwen_control)
            summary["arms"][arm] = result
            print(args.dataset, arm, result["metrics"], result["compared_with_native"], flush=True)
        write_json(folder / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--weight", type=float, default=.2)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.rank, args.neighbors, args.temperature, args.weight) <= 0:
        parser.error("rank, neighbors, temperature and weight must be positive")
    run(args)
