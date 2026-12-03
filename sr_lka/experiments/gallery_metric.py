"""Test whether deviations from nearby training images help a fixed SR-LKA query rank candidates."""

import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shards
from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


VARIANTS = ("ordinary", "centered", "neighbors")


@torch.no_grad()
def neighbor_descriptors(replay, train, k):
    """Look up only training images. Exclude an exact self ID in either split."""
    if train.bench.split != "train" or len(train.names) <= k:
        raise ValueError("The neighbor bank must contain more than k distinct training images")
    bank = {name: i for i, name in enumerate(train.names)}
    if len(bank) != len(train.names):
        raise ValueError("Duplicate training image IDs in neighbor bank")
    descriptors = torch.empty_like(replay.images)
    radii = []
    for a, b in tqdm(list(shards(len(replay.names), 256)), desc=f"{replay.bench.split} training neighbors"):
        images = replay.images[a:b]
        cosine = images @ train.images.T
        same = torch.tensor([bank.get(name, -1) for name in replay.names[a:b]], device=images.device)
        rows = torch.where(same >= 0)[0]
        cosine[rows, same[rows]] = -torch.inf
        values, indices = cosine.topk(k, dim=1)
        residual = images - train.images[indices].mean(dim=1)
        descriptors[a:b] = F.normalize(residual, dim=1)
        radii.append(torch.stack((values.mean(1), residual.norm(dim=1)), dim=1))
    cosine, residual = torch.cat(radii).mean(0).tolist()
    return descriptors, dict(mean_neighbor_cosine=cosine, mean_residual_norm=residual)


class ResidualMetric(nn.Module):
    """A matched projection budget for each choice of gallery descriptor."""

    def __init__(self, hidden, rank):
        super().__init__()
        self.query = nn.Linear(hidden, rank, bias=False)
        self.gallery = nn.Linear(hidden, rank, bias=False)

    def encode_queries(self, queries):
        return F.normalize(self.query(queries), dim=1)

    def encode_gallery(self, descriptors):
        return F.normalize(self.gallery(descriptors), dim=1)


def fit(train, descriptors, args, directory):
    torch.manual_seed(42)
    # Autograd saves the fixed gallery input when computing the projection weight gradient.
    if torch.is_inference(descriptors):
        descriptors = descriptors.clone()
    head = ResidualMetric(train.queries.size(1), args.rank).to(train.queries.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(train.queries) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps)
    checkpoint = directory / "checkpoint.pt"
    history = []
    if checkpoint.exists():
        state = load_tensor(checkpoint)
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
    for epoch in range(len(history), args.epochs):
        start = time.perf_counter()
        order = torch.randperm(len(train.queries), generator=torch.Generator().manual_seed(42 + epoch))
        sum_loss = train.queries.new_zeros(())
        for rows in tqdm(order.split(args.batch_size), desc=f"{directory.name} epoch {epoch + 1}", leave=False):
            rows = rows.to(train.queries.device)
            queries = train.queries[rows]
            correction = head.encode_queries(queries) @ head.encode_gallery(descriptors).T
            scores = queries @ train.images.T + args.weight * correction
            loss = train.objective.loss_from_scores(scores, rows, args.temperature) / len(rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            sum_loss += len(rows) * loss.detach()
        value = float(sum_loss / len(order))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite full training gallery loss")
        history.append(dict(epoch=epoch + 1, loss=value, seconds=time.perf_counter() - start))
        save_tensor(checkpoint, dict(model=head.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=scheduler.state_dict(), history=history))
        print(directory.name, history[-1], flush=True)
    write_json(directory / "history.json", history)
    plot_loss(history, directory / "loss.png")
    return head.eval(), history


def deltas(current, reference):
    return {key: value - reference[key] for key, value in current.items()}


def paired_cutoffs(dataset, baseline, candidate):
    if [row["key"] for row in baseline] != [row["key"] for row in candidate]:
        raise ValueError("The two rankings must refer to the same ordered queries")
    cutoffs = [("global_rank", 10), ("global_rank", 50)] if dataset == "fashioniq" else [
        ("global_rank", 1), ("global_rank", 5), ("subset_rank", 1)]
    result = {}
    for field, k in cutoffs:
        gains = sum(old[field] > k >= new[field] for old, new in zip(baseline, candidate, strict=True))
        losses = sum(new[field] > k >= old[field] for old, new in zip(baseline, candidate, strict=True))
        result[f"{field}@{k}"] = dict(gained=gains, lost=losses)
    return result


def evaluate(args):
    root = args.runs / args.dataset
    old = root / "sr_lka_tokens"
    old_metrics = old / "eval/sr_lka/val/all/metrics.json"
    replay_source = Path(__file__).with_name("replay.py")
    config = dict(dataset=args.dataset, epochs=args.epochs, batch_size=args.batch_size, rank=args.rank,
                  k=args.neighbors, weight=args.weight, lr=args.lr, temperature=args.temperature, seed=42,
                  protocol=PROTOCOL, old_adapter=digest_file(old / "train/sr_lka/adapter.pt"),
                  official=digest_file(old_metrics), source=digest_file(Path(__file__)),
                  replay_source=digest_file(replay_source))
    destination = args.runs / "_checks/upgrade_metric" / args.dataset
    with stage_directory(destination, config, args.clean, 0):
        if (destination / "summary.json").is_file():
            print(read_json(destination / "summary.json"), flush=True)
            return
        device = torch.device("cuda:0")
        train = load_replay(args.dataset, "train", args.runs, args.data_root, device)
        val = load_replay(args.dataset, "val", args.runs, args.data_root, device)
        official = read_json(old_metrics)
        if (official["scope_sha256"] != scope_signature(val.bench) or official["protocol"] != PROTOCOL
                or official["partial"] or official["queries"] != len(val.queries)):
            raise ValueError("Official SR-LKA results do not match this validation split")
        old_ranks = []
        baseline = score_replay(val, lambda rows: val.queries[rows] @ val.images.T, records=old_ranks)
        summary = dict(official=official["metrics"], replay=baseline, queries=len(val.queries),
                       train_scope=scope_signature(train.bench), val_scope=scope_signature(val.bench),
                       replay_minus_official=deltas(baseline["metrics"], official["metrics"]), variants={})
        print("Old head replay", summary["replay_minus_official"], flush=True)
        write_json(destination / "baseline.json", summary)
        write_json(destination / "baseline_ranks.json", old_ranks)
        train_mean = train.images.mean(0)
        for variant in VARIANTS:
            directory = destination / variant
            result_file = directory / "results.json"
            if not result_file.exists():
                info = {}
                if variant == "ordinary":
                    training, validation = train.images, val.images
                elif variant == "centered":
                    training = F.normalize(train.images - train_mean, dim=1)
                    validation = F.normalize(val.images - train_mean, dim=1)
                else:
                    training, info["train"] = neighbor_descriptors(train, train, args.neighbors)
                    validation, info["val"] = neighbor_descriptors(val, train, args.neighbors)
                head, history = fit(train, training, args, directory)
                with torch.no_grad():
                    projected = head.encode_gallery(validation)

                    def scores(rows):
                        queries = val.queries[rows]
                        return queries @ val.images.T + args.weight * (head.encode_queries(queries) @ projected.T)

                    ranks = []
                    result = score_replay(val, scores, records=ranks)
                write_json(directory / "ranks.json", ranks)
                write_json(result_file, dict(validation=result, delta=deltas(result["metrics"], baseline["metrics"]),
                                             changes=paired_cutoffs(args.dataset, old_ranks, ranks),
                                             train_seconds=sum(row["seconds"] for row in history),
                                             trainable=sum(p.numel() for p in head.parameters()), neighborhood=info))
            summary["variants"][variant] = read_json(result_file)
            print(variant, summary["variants"][variant]["validation"]["metrics"], flush=True)
        scores = {key: value["validation"]["metrics"] for key, value in summary["variants"].items()}
        summary["neighbors_minus_ordinary"] = deltas(scores["neighbors"], scores["ordinary"])
        summary["neighbors_minus_centered"] = deltas(scores["neighbors"], scores["centered"])
        write_json(destination / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["cirr", "fashioniq"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--neighbors", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.rank, args.neighbors, args.epochs, args.batch_size, args.lr, args.weight, args.temperature) <= 0:
        parser.error("Dimensions, learning rate, temperature and correction weight must be positive")
    evaluate(args)
