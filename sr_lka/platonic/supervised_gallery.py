"""Adapt the full DINO gallery transfer using CIR triplets; every query uses the same gallery."""

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, pair_diagnostic
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


FUSION = .20  # Qwen : second encoder = 4 : 1, identical to the fixed full-gallery fusion up to scale.
ARMS = ("dino", "qwen")


@dataclass
class Gallery:
    index: torch.Tensor
    prior: torch.Tensor
    design: torch.Tensor


def prepare(native, dino_unit, maps, basis, arm):
    query, _ = complete_query(native, basis)
    if arm == "dino":
        index = dino_unit - maps["dcenter"]
        prior = (query @ maps["ridge"].T) * maps["ridge_gain"]
    elif arm == "qwen":
        # Same image width as DINO and the same complete native query.
        index = (native.base_gallery - maps["qcenter"]) @ maps["xaxes"]
        prior = query @ maps["xaxes"]
    else:
        raise ValueError(f"Unknown gallery encoder {arm}")
    if index.size(1) != 1024 or prior.size(1) != 1024:
        raise ValueError("Both galleries must expose the full 1024-dimensional readout")
    views = [native.replay.edit, native.text, prior, index[native.replay.refs]]
    design = torch.cat([F.normalize(v, dim=1) * math.sqrt(v.size(1)) for v in views], 1)
    return Gallery(index, prior, design)


class QueryCorrection(nn.Module):
    """Channel rescaling plus a learned edit- and reference-conditioned residual."""

    def __init__(self, train, width):
        super().__init__()
        hidden = train.index.size(1)
        self.in_proj = nn.Linear(train.design.size(1), width)
        self.out_proj = nn.Linear(width, hidden)
        self.channel_delta = nn.Parameter(torch.zeros(hidden))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, design, prior):
        return self.channel_delta * prior + self.out_proj(F.gelu(self.in_proj(design)))


class StandaloneAndFusedObjective:
    """One readout, supervised in both standalone and fixed-fusion score units."""

    def __init__(self, objective, regularization):
        self.objective = objective
        self.ref = objective.ref
        self.regularization = regularization

    def loss_from_scores(self, outputs, rows, temperature):
        standalone, native, penalty = outputs
        fused = (1. - FUSION) * native + FUSION * standalone
        direct_ce = self.objective.loss_from_scores(standalone, rows, temperature)
        fused_ce = self.objective.loss_from_scores(fused, rows, temperature)
        return .5 * (direct_ce + fused_ce) + self.regularization * penalty.sum()


def fit(args, native, data, objective, dest, rank, world):
    device = data.index.device
    torch.manual_seed(42)
    head = QueryCorrection(data, args.width).to(device)
    # A single training-set scale expresses the displacement penalty in units
    # of the starting readout. It introduces no query-dependent mixing weight.
    reference_power = data.prior[:len(objective.ref)].square().sum(1).mean()
    if not torch.isfinite(reference_power) or reference_power <= 0:
        raise ValueError("Invalid training prior norm")

    def scores(rows):
        delta = head(data.design[rows], data.prior[rows])
        output = (data.prior[rows] + delta) @ data.index.T
        return output, native.scores(rows), delta.square().sum(1) / reference_power

    loss = StandaloneAndFusedObjective(objective, args.penalty)
    history = fit_phase(head, scores, loss, args, dest, "view", rank, world)
    if rank == 0:
        if not all(math.isfinite(epoch["loss"]) for epoch in history):
            raise FloatingPointError("The supervised gallery fit produced a nonfinite loss")
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", {key: tensor.detach().cpu() for key, tensor in head.state_dict().items()})


@torch.no_grad()
def evaluate(args, native, data, arm, dest, base_ranks, basis):
    head = QueryCorrection(data, args.width).to(data.index.device).eval()
    head.load_state_dict(load_tensor(dest / "head.pt"))
    rows = torch.arange(len(data.prior), device=data.index.device)
    delta = torch.cat([head(data.design[batch], data.prior[batch]) for batch in rows.split(args.global_batch)])
    query, _ = complete_query(native, basis)
    bench = native.replay.bench
    results = dict(trainable=sum(p.numel() for p in head.parameters()),
                   residual_to_prior_rms=(delta.square().sum() / data.prior.square().sum()).sqrt().item(),
                   arms={})
    initial = {}
    for variant, vector in (("initial", data.prior), ("supervised", data.prior + delta)):
        for deployment, share in (("standalone", 1.), ("fusion", FUSION)):
            # For standalone retrieval even the temporary gallery matrix contains only the second encoder.
            nq = query[:, :0] if share == 1. else (1. - share) * query
            ng = native.base_gallery[:, :0] if share == 1. else native.base_gallery
            factors = replace(native, base_query=nq, base_gallery=ng, location=share * vector, coords=data.index)
            def score(batch):
                extra = factors.location[batch] @ data.index.T
                return extra if share == 1. else nq[batch] @ ng.T + extra
            ranks = []
            stats = score_replay(native.replay, score, records=ranks)
            name = f"{variant}_{deployment}"
            if variant == "initial":
                initial[deployment] = ranks
            stats.update(versus_native=effects(bench, ranks, base_ranks),
                         versus_initial=effects(bench, ranks, initial[deployment]),
                         changes=paired_cutoffs(args.dataset, base_ranks, ranks),
                         paired_edits=pair_diagnostic(factors, data.index),
                         evaluated_queries=len(ranks), gallery_images=len(data.index), gallery_weight=share)
            write_json(dest / f"ranks_{name}.json", ranks)
            results["arms"][name] = stats
            print(arm, name, stats["metrics"], flush=True)
    return results


def run(args, rank, world, device):
    root = args.runs / "_checks/platonic_full_gallery" / args.dataset
    dest = args.runs / "_checks/platonic_supervised_gallery" / args.dataset
    if args.train_limit:
        dest = dest.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}-queries"
    stage = native_stage(args)
    official_path = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    config = {}
    if rank == 0:
        previous = read_json(root / "config.json")
        module = Path(__file__).with_name("full_gallery.py")
        linked = dict(dataset=args.dataset, seed=42, ridge_penalty=.1, protocol=PROTOCOL,
                      source=digest_file(module), adapter=digest_file(stage / "adapter.pt"),
                      dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
        if any(previous[k] != value for k, value in linked.items()):
            raise ValueError("Full-gallery calibration belongs to a different encoder, dataset or protocol")
        config = dict(dataset=args.dataset, seed=42, fusion_dino=FUSION, pure_loss_weight=.5, penalty=args.penalty,
                      epochs=args.epochs, global_batch=args.global_batch, lr=args.lr, temperature=args.temperature,
                      width=args.width, train_limit=args.train_limit, source=digest_file(Path(__file__)),
                      predecessor=digest_file(root / "config.json"), maps=digest_file(root / "maps.pt"),
                      official=digest_file(official_path), protocol=PROTOCOL)
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(f"Completed full-gallery supervision: {dest / 'summary.json'}", flush=True)
            return
        weights = load_tensor(root / "maps.pt")
        maps = {k: weights[k].to(device) for k in ("dcenter", "qcenter", "ridge", "ridge_gain", "xaxes")}
        basis = {k: v.to(device) for k, v in load_tensor(stage / "adapter.pt")["weights"]["basis"].items()}
        train = load_native(args, "train")
        train_scope = scope_signature(train.replay.bench)
        dino = load_dino(args, "train", train.replay)
        objective = train.replay.objective
        if args.train_limit:
            bench = train.replay.bench
            objective = GalleryObjective(bench, bench.queries[:args.train_limit], train.replay.names, train.replay.images)
        count = len(objective.ref)
        for arm in ARMS:
            if rank == 0:
                print(f"Fit {arm} supervised gallery on {count} training triplets", flush=True)
            fit(args, train, prepare(train, dino, maps, basis, arm), objective, dest / arm, rank, world)
        del train, dino, objective
        synchronize()
        if rank == 0:
            val = load_native(args, "val")
            dino = load_dino(args, "val", val.replay)
            official = read_json(official_path)
            val_scope = scope_signature(val.replay.bench)
            if (official["protocol"] != PROTOCOL or official["scope_sha256"] != val_scope or official["partial"]
                    or official["queries"] != len(val.replay.bench.queries)):
                raise ValueError("The raw-image validation scope differs from the supervised replay")
            base_ranks = []
            base = score_replay(val.replay, val.scores, records=base_ranks)
            write_json(dest / "baseline_ranks.json", base_ranks)
            summary = dict(train_scope=train_scope, val_scope=val_scope, train_queries=count,
                           raw=official["metrics"], native=base, arms={})
            for arm in ARMS:
                data = prepare(val, dino, maps, basis, arm)
                result = evaluate(args, val, data, arm, dest / arm, base_ranks, basis)
                summary["arms"][arm] = result
                write_json(dest / arm / "results.json", result)
            summary["dino_minus_matched_qwen"] = {
                mode: effects(val.replay.bench, read_json(dest / "dino" / f"ranks_supervised_{mode}.json"),
                              read_json(dest / "qwen" / f"ranks_supervised_{mode}.json"))
                for mode in ("standalone", "fusion")
            }
            write_json(dest / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--penalty", type=float, default=.03)
    parser.add_argument("--width", type=int, default=128, help="Query MLP width; the gallery always has 1024 channels.")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.epochs, args.global_batch, args.width) <= 0 or args.train_limit < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature, args.penalty))):
        parser.error("Invalid training settings")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)


if __name__ == "__main__":
    main()
