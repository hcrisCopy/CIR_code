"""Learn the edit directions that distinguish two labeled outcomes of the same reference."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, whiten
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def alternatives(replay):
    # In the two assignments of a 2x2 block, any per-reference or per-candidate bias cancels.
    # Paired image/text setup: https://arxiv.org/abs/2204.03162 ; offsets: https://arxiv.org/abs/2611.30538
    groups = defaultdict(list)
    for i, row in enumerate(replay.bench.queries):
        groups[row.category, row.reference].append(i)
    rows = replay.bench.queries
    captions = [" ".join(q.caption.casefold().split()) for q in rows]
    partners = [[] for _ in rows]
    pairs, weights = [], []
    for members in groups.values():
        use = [(i, j) for i, j in combinations(members, 2)
               if rows[i].target != rows[j].target and captions[i] != captions[j]]
        for i, j in use:
            pairs.append((i, j))
            weights.append(1. / len(use))
            partners[i].append(j)
            partners[j].append(i)
    if not pairs:
        raise ValueError("The training split has no distinct edit alternatives")
    device = replay.refs.device
    padded = pad_sequence([torch.tensor(p, dtype=torch.long) for p in partners],
                          batch_first=True, padding_value=-1).to(device)
    return torch.tensor(pairs, device=device).T, torch.tensor(weights, device=device), padded


def sources(native, dino):
    return (native.text, native.replay.edit), (native.replay.images, dino)


def project(inputs, bases):
    return torch.cat([F.normalize((x - c.to(x)) @ a.to(x), dim=1)
                      for x, (c, a) in zip(inputs, bases, strict=True)], 1)


def inverse_sqrt(x):
    cov = x.T @ x
    damping = .15 * cov.diagonal().mean()
    values, axes = torch.linalg.eigh(cov)
    return (axes * (values + damping).clamp_min(1.e-12).rsqrt()) @ axes.T


def fit_axes(native, dino, pairs, weights, width):
    # Regularized CCA as whitened cross-covariance SVD, with a training reference as the unit of weight.
    # https://proceedings.mlr.press/v28/andrew13.html
    words, images = sources(native, dino)
    wb = [tuple(v.cpu() for v in whiten(x, width)) for x in words]
    ib = [tuple(v.cpu() for v in whiten(x, width)) for x in images]
    h, g = project(words, wb), project(images, ib)
    i, j = pairs
    t = native.replay.objective.target
    w = (weights / weights.sum()).double().sqrt()[:, None]
    dx, dy = (h[i] - h[j]).double() * w, (g[t[i]] - g[t[j]]).double() * w
    left, right = inverse_sqrt(dx), inverse_sqrt(dy)
    u, corr, vh = torch.linalg.svd(left @ (dx.T @ dy) @ right, full_matrices=False)
    gain = corr[:width].clamp(0, 1).sqrt()
    return dict(word_pca=wb, image_pca=ib, query_axes=((left @ u[:, :width]) * gain).float().cpu(),
                image_axes=((right @ vh.T[:, :width]) * gain).float().cpu(), correlations=corr[:width].cpu())


def encode(native, dino, frame):
    words, images = sources(native, dino)
    h = project(words, frame["word_pca"]) @ frame["query_axes"].to(dino)
    g = project(images, frame["image_pca"]) @ frame["image_axes"].to(dino)
    return F.normalize(h, dim=1), F.normalize(g, dim=1)


class AssignmentWeights(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.log_scales = nn.Parameter(torch.zeros(width))

    def forward(self, queries):
        return queries * (.32 * torch.sigmoid(self.log_scales))


class AssignmentObjective:
    def __init__(self, native, h, g, partners):
        self.gallery = native.replay.objective
        self.ref = self.gallery.ref
        self.partners = partners
        self.native, self.h, self.g = native, h, g
        self.coverage = float(partners.ge(0).any(1).float().mean())

    def loss_from_scores(self, state, rows, temperature):
        scores, head = state
        full = self.gallery.loss_from_scores(scores, rows, temperature)
        other = self.partners[rows]
        row, slot = (other >= 0).nonzero(as_tuple=True)
        if len(row) == 0:
            return full
        a, b = rows[row], other[row, slot]
        t = self.gallery.target
        dev = self.native
        # A soft comparison of the two complete assignments leaves the original full-gallery mask intact.
        delta = ((dev.base_query[a] - dev.base_query[b]) *
                 (dev.base_gallery[t[a]] - dev.base_gallery[t[b]])).sum(1)
        delta += ((dev.location[a] - dev.location[b]) * (dev.coords[t[a]] - dev.coords[t[b]])).sum(1)
        delta += (head(self.h[a] - self.h[b]) * (self.g[t[a]] - self.g[t[b]])).sum(1)
        count = other.ge(0).sum(1)[row]
        assignment = ((F.softplus(-delta / (2 * temperature))) / count).sum()
        return full + .5 * assignment / self.coverage


def run(args, rank, world, device):
    dest = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    base = native_stage(args)
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                   adapter=digest_file(base / "adapter.pt"), seed=42, width=args.width, epochs=args.epochs,
                   lr=args.lr, global_batch=args.global_batch, temperature=args.temperature,
                   dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").exists():
            return
        head = AssignmentWeights(args.width).to(device)
        if not (dest / "head.pt").exists():
            train = load_native(args, "train")
            dino = load_dino(args, "train", train.replay)
            pairs, weights, partners = alternatives(train.replay)
            if rank == 0 and not (dest / "axes.pt").exists():
                save_tensor(dest / "axes.pt", fit_axes(train, dino, pairs, weights, args.width))
            synchronize()
            h, g = encode(train, dino, load_tensor(dest / "axes.pt"))
            objective = AssignmentObjective(train, h, g, partners)
            def scores(rows):
                return train.scores(rows) + head(h[rows]) @ g.T, head
            history = fit_phase(head, scores, objective, args, dest, "view", rank, world)
            if rank == 0:
                write_json(dest / "history.json", history)
                plot_loss(history, dest / "loss.png")
                save_tensor(dest / "head.pt", dict(scales=head.state_dict(), training_pairs=pairs.size(1),
                            eligible_queries=int(partners.ge(0).any(1).sum())))
            del objective, train, dino, h, g
        synchronize()
        if rank == 0:
            with torch.inference_mode():
                state = load_tensor(dest / "head.pt")
                head.load_state_dict(state["scales"])
                val = load_native(args, "val")
                official = read_json(base.parents[1] / "eval/sr_lka/val/all/metrics.json")
                if official["partial"] or official["scope_sha256"] != scope_signature(val.replay.bench):
                    raise ValueError("Validation gallery differs from the published one")
                h, g = encode(val, load_dino(args, "val", val.replay), load_tensor(dest / "axes.pt"))
                ranks = []
                result = score_replay(val.replay, lambda ids: val.scores(ids) + head(h[ids]) @ g.T, records=ranks)
                result.update(protocol=PROTOCOL, scope=official["scope_sha256"], training_pairs=state["training_pairs"],
                              eligible_training_queries=state["eligible_queries"])
                write_json(dest / "ranks.json", ranks)
                write_json(dest / "summary.json", result)
                print(args.dataset, result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.epochs, args.global_batch, args.lr, args.temperature) <= 0:
        parser.error("Expected positive optimization parameters")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
