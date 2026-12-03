"""Learn which gallery-vector factors support each edit token on a fixed SR-LKA score."""

import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import deltas, paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


class TokenEvidence(nn.Module):
    """Both controls have identical weights. Only the slot reduction changes."""

    def __init__(self, hidden, width, slots, reduction, softness):
        super().__init__()
        self.early = nn.Linear(hidden, width, bias=False)
        self.late = nn.Linear(hidden, width, bias=False)
        self.layer_logit = nn.Parameter(torch.zeros(()))
        self.gallery = nn.Linear(hidden, slots * width, bias=False)
        self.slots = slots
        self.width = width
        self.reduction = reduction
        self.softness = softness

    def encode_queries(self, features, rows):
        late, early, mask = features.batch(rows)
        early = self.early(F.normalize(early.float(), dim=-1))
        late = self.late(F.normalize(late.float(), dim=-1))
        tokens = F.normalize(torch.lerp(early, late, self.layer_logit.sigmoid()), dim=-1)
        return tokens, mask

    def encode_gallery(self, images):
        # These are learned factors of a frozen global vector, not image patches.
        return F.normalize(self.gallery(images).unflatten(-1, (self.slots, self.width)), dim=-1)

    def match(self, tokens, mask, gallery, paired):
        # Training has a different gallery per query. Validation shares one block.
        count = mask.sum(1, keepdim=True).clamp_min(1)
        if self.reduction == "pooled":
            query = (tokens * mask[:, :, None]).sum(1) / count
            images = gallery.mean(-2)
            return torch.einsum("bd,bcd->bc", query, images) if paired else query @ images.T
        if paired:
            similarities = torch.einsum("btd,bcsd->btcs", tokens, gallery)
        else:
            similarities = torch.einsum("btd,csd->btcs", tokens, gallery)
        matched = (torch.logsumexp(similarities / self.softness, -1)
                   - math.log(self.slots)) * self.softness
        return (matched * mask[:, :, None]).sum(1) / count


@torch.no_grad()
def candidate_lists(train, hard, uniform):
    """One annotated target, nearest valid negatives, and uniformly sampled other images."""
    objective = train.objective
    rng = torch.Generator(device=train.images.device).manual_seed(42)
    candidates, fixed_scores = [], []
    for rows in tqdm(torch.arange(len(train.queries), device=train.images.device).split(128),
                     desc="Mine training candidates"):
        target = objective.target[rows]
        allowed = objective.allowed[objective.category[rows]]
        blocked = objective.blocked[rows]
        row, slot = torch.where(blocked >= 0)
        allowed[row, blocked[row, slot]] = False
        allowed.scatter_(1, target[:, None], False)
        if (allowed.sum(1) < hard + uniform).any():
            raise ValueError("Too few legal negatives in a training gallery")
        scores = train.queries[rows] @ train.images.T
        nearest = scores.masked_fill(~allowed, -torch.inf).topk(hard, dim=1).indices
        allowed.scatter_(1, nearest, False)
        noise = torch.rand(allowed.shape, device=allowed.device, generator=rng)
        random_ids = noise.masked_fill(~allowed, -torch.inf).topk(uniform, dim=1).indices
        chosen = torch.cat((target[:, None], nearest, random_ids), dim=1)
        candidates.append(chosen)
        fixed_scores.append(scores.gather(1, chosen))
    return torch.cat(candidates), torch.cat(fixed_scores)


def fit(train, candidates, fixed_scores, args, directory, reduction):
    torch.manual_seed(42)
    device = train.images.device
    model = TokenEvidence(train.images.size(1), args.width, args.slots, reduction, args.softness).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(train.queries) / args.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps)
    checkpoint = directory / "checkpoint.pt"
    history = []
    if checkpoint.exists():
        last = load_tensor(checkpoint)
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        schedule.load_state_dict(last["scheduler"])
        history = last["history"]
    for epoch in range(len(history), args.epochs):
        start = time.perf_counter()
        order = torch.randperm(len(train.queries), generator=torch.Generator().manual_seed(42 + epoch))
        total = torch.zeros((), device=device)
        for rows in tqdm(order.split(args.batch_size), desc=f"{reduction} epoch {epoch + 1}", leave=False):
            rows = rows.to(device)
            group = candidates[rows]
            ids, indices = torch.unique(group, return_inverse=True)
            images = train.images[ids]
            projected = model.encode_gallery(images)[indices]
            tokens, mask = model.encode_queries(train.features, rows)
            scores = fixed_scores[rows] + args.weight * model.match(tokens, mask, projected, paired=True)
            loss = F.cross_entropy(scores / args.temperature, torch.zeros_like(rows))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += loss.detach() * len(rows)
        value = float(total / len(order))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite token evidence loss")
        history.append(dict(epoch=epoch+1, loss=value, seconds=time.perf_counter()-start))
        save_tensor(checkpoint, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                     scheduler=schedule.state_dict(), history=history))
        print(reduction, history[-1], flush=True)
    write_json(directory / "history.json", history)
    plot_loss(history, directory / "loss.png")
    return model.eval(), history


@torch.no_grad()
def score_model(val, model, args, ranks):
    gallery = model.encode_gallery(val.images)

    def scores(rows):
        old = val.queries[rows] @ val.images.T
        tokens, mask = model.encode_queries(val.features, rows)
        for start in range(0, gallery.size(0), args.gallery_chunk):
            end = min(start + args.gallery_chunk, gallery.size(0))
            old[:, start:end] += args.weight * model.match(tokens, mask, gallery[start:end], paired=False)
        return old

    return score_replay(val, scores, batch_size=args.eval_batch, records=ranks)


def evaluate(args):
    old = args.runs / args.dataset / "sr_lka_tokens"
    old_metrics = old / "eval/sr_lka/val/all/metrics.json"
    config = {k: v for k, v in vars(args).items() if k not in ("clean", "runs", "data_root")}
    source = Path(__file__)
    config.update(seed=42, protocol=PROTOCOL, adapter=digest_file(old / "train/sr_lka/adapter.pt"),
                  official=digest_file(old_metrics), source=digest_file(source),
                  replay=digest_file(source.with_name("replay.py")))
    destination = args.runs / "_checks/upgrade_tokens" / args.dataset
    with stage_directory(destination, config, args.clean, 0):
        if (destination / "summary.json").is_file():
            print(read_json(destination / "summary.json"), flush=True)
            return
        device = torch.device("cuda:0")
        train = load_replay(args.dataset, "train", args.runs, args.data_root, device, keep_features=True)
        val = load_replay(args.dataset, "val", args.runs, args.data_root, device, keep_features=True)
        official = read_json(old_metrics)
        if (official["scope_sha256"] != scope_signature(val.bench) or official["protocol"] != PROTOCOL
                or official["partial"] or official["queries"] != len(val.queries)):
            raise ValueError("Validation scope differs from published SR-LKA")
        ranks = []
        baseline = score_replay(val, lambda rows: val.queries[rows] @ val.images.T,
                                batch_size=args.eval_batch, records=ranks)
        summary = dict(official=official["metrics"], replay=baseline,
                       replay_minus_official=deltas(baseline["metrics"], official["metrics"]),
                       train_scope=scope_signature(train.bench), val_scope=scope_signature(val.bench), variants={})
        write_json(destination / "baseline.json", summary)
        write_json(destination / "baseline_ranks.json", ranks)
        candidates, fixed_scores = candidate_lists(train, args.hard, args.uniform)
        for reduction in ("pooled", "per_token"):
            directory = destination / reduction
            result_path = directory / "results.json"
            if not result_path.is_file():
                model, history = fit(train, candidates, fixed_scores, args, directory, reduction)
                new_ranks = []
                measured = score_model(val, model, args, new_ranks)
                write_json(directory / "ranks.json", new_ranks)
                write_json(result_path, dict(validation=measured, delta=deltas(measured["metrics"], baseline["metrics"]),
                                             changes=paired_cutoffs(args.dataset, ranks, new_ranks),
                                             trainable=sum(p.numel() for p in model.parameters()),
                                             train_seconds=sum(h["seconds"] for h in history)))
            summary["variants"][reduction] = read_json(result_path)
            print(reduction, summary["variants"][reduction]["validation"]["metrics"], flush=True)
        variants = summary["variants"]
        summary["token_minus_pooled"] = deltas(variants["per_token"]["validation"]["metrics"],
                                               variants["pooled"]["validation"]["metrics"])
        write_json(destination / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--hard", type=int, default=32)
    parser.add_argument("--uniform", type=int, default=32)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--softness", type=float, default=.1)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--gallery-chunk", type=int, default=512)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.slots < 2 or min(args.width, args.hard, args.uniform, args.weight, args.softness, args.temperature,
                             args.epochs, args.lr, args.batch_size, args.eval_batch, args.gallery_chunk) <= 0:
        parser.error("Expected at least two slots and positive training and evaluation settings")
    evaluate(args)
