"""Test which reference-image coordinates a composed query needs to retain or replace."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import (digest_file, distributed, read_json, save_tensor, stage_directory,
                     synchronize, write_json)
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.predict import aligned_coordinates
from sr_lka.platonic.transfer import dino_cache, load_native, native_stage, pair_diagnostic
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


class KeepEditHead(nn.Module):
    """Keep a gated reference coordinate or replace it with a language-predicted value."""

    def __init__(self, hidden, width, bottleneck=64):
        super().__init__()
        self.language = nn.Linear(2 * hidden, bottleneck)
        self.reference = nn.Linear(width, bottleneck, bias=False)
        self.keep = nn.Linear(bottleneck, width)
        self.edit = nn.Linear(bottleneck, width)
        nn.init.zeros_(self.keep.weight)
        nn.init.constant_(self.keep.bias, -3.)
        nn.init.zeros_(self.edit.weight)
        nn.init.zeros_(self.edit.bias)

    def forward(self, words, text, reference):
        language = self.language(torch.cat((words, text), dim=1) * math.sqrt(words.size(1)))
        scale = math.sqrt(reference.size(1))
        keep = self.keep(F.gelu(language + self.reference(reference * scale))).sigmoid()
        # Only the explicit keep path can copy the extra encoder's reference coordinates.
        edit = self.edit(F.gelu(language)).tanh() / scale
        state = keep * reference + (1. - keep) * edit
        return state / state.norm(dim=1, keepdim=True).clamp_min(1.)


def shuffled_references(replay):
    """Swap just the extra reference evidence; same category, no fixed points."""
    index = {name: i for i, name in enumerate(replay.names)}
    groups = {}
    for query in replay.bench.queries:
        groups.setdefault(query.category, {})[query.reference] = None
    generator = torch.Generator().manual_seed(42)
    mapping = {}
    for category, group in groups.items():
        if len(group) < 2:
            raise ValueError(f"Too few distinct validation references in {category} to shuffle")
        names = list(group)
        order = [names[i] for i in torch.randperm(len(names), generator=generator).tolist()]
        for name, other in zip(order, order[1:] + order[:1]):
            mapping[category, name] = index[other]
    return torch.tensor([mapping[q.category, q.reference] for q in replay.bench.queries],
                        device=replay.refs.device)


def train_one(args, native, words, gallery, objective, dest, rank, world):
    torch.manual_seed(42)
    head = KeepEditHead(words.size(1), gallery.size(1)).to(words.device)

    def scores(rows):
        ref = gallery[native.replay.refs[rows]]
        state = head(words[rows], native.text[rows], ref)
        return native.scores(rows) + args.weight * (state @ gallery.T)

    history = fit_phase(head, scores, objective, args, dest, "view", rank, world)
    if rank == 0:
        if not all(math.isfinite(row["loss"]) for row in history):
            raise FloatingPointError("Nonfinite keep/edit training loss")
        save_tensor(dest / "head.pt", {k: v.detach().cpu() for k, v in head.state_dict().items()})
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")


@torch.no_grad()
def evaluate(args, output, val, official, rank):
    bench = val.replay.bench
    if (official["partial"] or official["protocol"] != PROTOCOL or official["scope_sha256"] != scope_signature(bench)
            or official["queries"] != len(bench.queries)):
        raise ValueError("Validation replay differs from the current native evaluation")
    ranks = {}
    ranks["native"] = []
    baseline = score_replay(val.replay, val.scores, records=ranks["native"])
    write_json(output / "ranks_native.json", ranks["native"])
    summary = dict(protocol=PROTOCOL, official=official["metrics"], baseline=baseline, arms={})
    dino = F.normalize(aligned_coordinates(args, val, "val", output, rank), dim=1)
    galleries = dict(qwen=F.normalize(val.coords, dim=1), dino=dino)
    words = F.normalize(val.replay.edit, dim=1)
    refs = val.replay.refs
    controls = dict(true=refs, swapped=shuffled_references(val.replay), off=refs)
    all_rows = torch.arange(len(refs), device=words.device)
    for source, gallery in galleries.items():
        head = KeepEditHead(words.size(1), gallery.size(1)).to(words.device).eval()
        head.load_state_dict(load_tensor(output / source / "head.pt"))
        for control, ref_rows in controls.items():
            name = source if control == "true" else f"{source}_{control}"
            weights = []
            for rows in all_rows.split(args.global_batch):
                ref = gallery[ref_rows[rows]]
                if control == "off":
                    ref = torch.zeros_like(ref)
                weights.append(args.weight * head(words[rows], val.text[rows], ref))
            # Preserve the complete upstream score for all extra-reference interventions.
            model = replace(val, base_query=torch.cat((val.base_query, val.location), dim=1),
                            base_gallery=torch.cat((val.base_gallery, val.coords), dim=1),
                            coords=gallery, location=torch.cat(weights))
            ranks[name] = []
            result = score_replay(val.replay, lambda rows: val.scores(rows) + model.location[rows] @ gallery.T,
                                  records=ranks[name])
            result.update(compared_with_native=effects(bench, ranks[name], ranks["native"]),
                          changes=paired_cutoffs(args.dataset, ranks["native"], ranks[name]),
                          paired_edits=pair_diagnostic(model, gallery), trainable=sum(p.numel() for p in head.parameters()))
            if control != "true":
                result["true_minus_intervention"] = effects(bench, ranks[source], ranks[name])
            if name == "dino":
                result["compared_with_qwen"] = effects(bench, ranks[name], ranks["qwen"])
            write_json(output / f"ranks_{name}.json", ranks[name])
            summary["arms"][name] = result
            print(args.dataset, name, result["metrics"], result["compared_with_native"], flush=True)
    return summary


def run(args, rank, world):
    dest = args.runs / "_checks/platonic_keep_edit" / args.dataset
    if args.train_limit:
        dest = dest.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}-queries"
    stage = native_stage(args)
    official = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    config = {}
    if rank == 0:
        config = dict(dataset=args.dataset, train_limit=args.train_limit, epochs=args.epochs, global_batch=args.global_batch,
                      weight=args.weight, lr=args.lr, temperature=args.temperature, seed=42, protocol=PROTOCOL,
                      adapter=digest_file(stage / "adapter.pt"), official=digest_file(official),
                      dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")},
                      source={n: digest_file(Path(__file__).with_name(n)) for n in ("keep_edit.py", "predict.py", "transfer.py")})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        train = load_native(args, "train")
        words = F.normalize(train.replay.edit, dim=1)
        dino = F.normalize(aligned_coordinates(args, train, "train", dest, rank), dim=1)
        objective = train.replay.objective
        if args.train_limit:
            bench = train.replay.bench
            objective = GalleryObjective(bench, bench.queries[:args.train_limit], train.replay.names, train.replay.images)
        train_count = len(objective.ref)
        for name, gallery in (("qwen", F.normalize(train.coords, dim=1)), ("dino", dino)):
            if rank == 0:
                print(f"Training {name} keep/edit branch on {train_count} labeled queries", flush=True)
            train_one(args, train, words, gallery, objective, dest / name, rank, world)
        del train, words, gallery, objective, dino
        synchronize()
        if rank == 0:
            summary = evaluate(args, dest, load_native(args, "val"), read_json(official), rank)
            summary["train_queries"] = train_count
            write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--weight", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.epochs, args.global_batch) < 1 or args.train_limit < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature, args.weight))):
        parser.error("Expected positive training parameters and a nonnegative query limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)
