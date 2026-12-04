"""Distill train-only Qwen cross-encoder preferences into the lightweight word-to-region retriever."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.patch_composer import PatchComposer, evaluate, inputs
from sr_lka.platonic.teacher_cache import cache_dir, snapshot_path
from sr_lka.platonic.transfer import native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


class DistillationObjective:
    """Combine mean GT cross-entropy over all rows with mean listwise KL over teacher-scored rows."""

    def __init__(self, refs, labels, teacher_mix):
        self.ref = refs
        self.labels = labels
        self.teacher_mix = teacher_mix

    def loss_from_scores(self, outputs, rows, temperature):
        direct, teacher_list = outputs
        hard = F.cross_entropy(direct / temperature, torch.zeros_like(rows), reduction="sum")
        use = rows < len(self.labels)
        # The multiplier gives KL the declared weight regardless of the cache's coverage.
        p = self.labels[rows[use]]
        soft = F.kl_div(F.log_softmax(teacher_list[use] / temperature, dim=1), p, reduction="sum")
        return (1. - self.teacher_mix) * hard + self.teacher_mix * (len(self.ref) / len(self.labels)) * soft


def teacher_supervision(args, train, device):
    directory = cache_dir(args)
    full = load_tensor(directory / "plan.pt")
    cache = load_tensor(snapshot_path(directory, args.teacher_queries))
    count = args.train_limit or len(full["rows"])
    if count > len(full["rows"]):
        raise ValueError("Training limit exceeds the number of training queries")
    scope = scope_signature(train.replay.bench)
    selected = cache["rows"]
    expected_keys = [train.replay.bench.queries[i].key for i in selected.tolist()]
    objective = train.replay.objective
    if (cache["dataset"] != args.dataset or cache["scope"] != scope or full["scope"] != scope
            or cache["config_sha"] != digest_file(directory / "config.json") or full["names"] != train.replay.names
            or len(selected) != args.teacher_queries or cache["keys"] != expected_keys
            or not torch.equal(selected, full["rows"][:len(selected)])
            or sorted(full["rows"].tolist()) != list(range(len(objective.ref)))
            or not torch.equal(cache["candidate"], full["candidate"][:len(selected)])
            or cache["logits"].shape != (len(selected), 4) or not cache["logits"].isfinite().all()):
        raise ValueError("Teacher candidate scores disagree with the current labeled training split")
    rows = full["rows"][:count].to(device)
    columns = full["candidate"][:count].to(device)
    if not torch.equal(objective.target[rows], columns[:, 0]):
        raise ValueError("The first teacher document must be the annotated training target")
    use = min(count, len(selected))
    labels = (cache["logits"][:use].to(device) / args.teacher_temperature).softmax(1)
    return rows, columns, full["native"][:count].to(device), labels


def train(args, dest, rank, world):
    native, features, patches, patch_basis = inputs(args, "train")
    replay, device = native.replay, patches.device
    rows, four_columns, native_four, labels = teacher_supervision(args, native, device)
    query = torch.cat((native.base_query, native.location), 1)
    gallery = torch.cat((native.base_gallery, native.coords), 1)
    direct_columns, native_direct = candidate_lists(replace(replay, queries=query, images=gallery),
                                                    args.hard, args.uniform)
    direct_columns, native_direct = direct_columns[rows], native_direct[rows]
    columns = torch.cat((direct_columns, four_columns), dim=1)
    scores_native = torch.cat((native_direct, native_four), dim=1)
    direct_count = direct_columns.size(1)
    objective = DistillationObjective(replay.refs[rows], labels, args.teacher_mix)
    torch.manual_seed(42)
    head = PatchComposer(patches.size(-1), args.width, args.slots).to(device)

    def scores(ids):
        query_ids = rows[ids]
        group = torch.cat((replay.refs[query_ids, None], columns[ids]), 1)
        unique, inverse = torch.unique(group, return_inverse=True)
        regions = head.regions(patches[unique])[inverse]
        token, weight = head.words(features, query_ids, regions[:, 0])
        signal = head.match(token, weight, regions[:, 1:], paired=True)
        total = scores_native[ids] + args.weight * signal
        return total[:, :direct_count], total[:, direct_count:]

    history = fit_phase(head, scores, objective, args, dest, "global", rank, world)
    if rank == 0:
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        write_json(dest / "distillation.json", dict(labeled_queries=len(rows), teacher_queries=len(labels),
                   teacher_pairs=4 * len(labels), direct_candidates=direct_count, teacher_mix=args.teacher_mix,
                   teacher_temperature=args.teacher_temperature, student_temperature=args.temperature))
        save_tensor(dest / "head.pt", dict(weights={k: v.cpu() for k, v in head.state_dict().items()},
                                           basis=patch_basis, count=len(rows)))


def run(args, rank, world):
    if args.patch_root is None:
        args.patch_root = args.runs / "_checks/platonic_native_patches"
    dest = args.runs / "_checks/platonic_teacher_distill" / args.dataset / f"teacher-{args.teacher_queries}"
    if args.train_limit:
        dest = dest / f"first-{args.train_limit}"
    config = {}
    if rank == 0:
        snapshot = snapshot_path(cache_dir(args), args.teacher_queries)
        signature = digest_file(snapshot)
        if read_json(snapshot.with_suffix(".json"))["sha256"] != signature:
            raise ValueError("Teacher snapshot does not match its completion record")
        config = {k: v for k, v in vars(args).items() if k not in {"runs", "model_path", "data_root", "patch_root", "clean"}}
        config.update(seed=42, protocol=PROTOCOL, teacher_snapshot=signature, train_plan=digest_file(cache_dir(args) / "plan.pt"),
                      source={file: digest_file(Path(__file__).with_name(file)) for file in ("patch_composer.py", "teacher_distill.py")},
                      adapter=digest_file(native_stage(args) / "adapter.pt"),
                      patches={s: digest_file(args.patch_root / args.dataset / s / "complete.json") for s in ("train", "val")})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        if not (dest / "head.pt").is_file():
            train(args, dest, rank, world)
        synchronize()
        if rank == 0:
            evaluate(args, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--teacher-queries", type=int, default=1024)
    parser.add_argument("--teacher-temperature", type=float, default=1.)
    parser.add_argument("--teacher-mix", type=float, default=.2)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--global-batch", type=int, default=96)
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(width=64, slots=6, hard=16, uniform=8, lr=.0005, temperature=.05,
                        weight=.35, eval_batch=32, gallery_chunk=256)
    args = parser.parse_args()
    if (args.train_limit < 0 or min(args.teacher_queries, args.epochs, args.global_batch) < 1
            or not math.isfinite(args.teacher_temperature) or args.teacher_temperature <= 0 or not 0 < args.teacher_mix < 1):
        parser.error("Invalid sample count, distillation temperature or loss mix")
    with distributed() as (rank, world, _):
        run(args, rank, world)
