"""Adapt the entire lightweight SR-LKA head to labeled alternative edits of the same reference."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.replay import _validation, score_replay
from sr_lka.features import _legacy, load_tensor
from sr_lka.location import TargetLocation
from sr_lka.model import WeightedPlane
from sr_lka.platonic.edit_assignment import AssignmentWeights, alternatives, encode, project
from sr_lka.platonic.transfer import load_dino, load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def inputs(args, native, split):
    root = args.runs / args.dataset
    cfg = read_json(root / "sr_lka_tokens/train/sr_lka/config.json")
    bench, names = native.replay.bench, native.replay.names
    if split == "train":
        features = _legacy(root / "main/cache", bench, names, cfg["inputs"], cfg["base_model"], 0)
        if features is None:
            raise ValueError("Training token archive differs from the SR-LKA checkpoint")
    else:
        ordered, features = _validation(root / "main", bench, cfg["base_model"])
        if ordered != names:
            raise ValueError("Validation image IDs disagree")
    return features.on(native.coords.device)


class JointAssignment(nn.Module):
    def __init__(self, checkpoint, frame, scales):
        super().__init__()
        p = checkpoint["model_args"]
        self.words = WeightedPlane(2048, p["dim"], p["score_width"])
        self.views = TextViewHead(2048, p["rank"])
        self.location = TargetLocation(2048, p["width"])
        self.axes = AssignmentWeights(len(scales["log_scales"]))
        self.beta = p["beta"]
        self.location_weight = p["weight"] / math.sqrt(p["width"])
        for head, name in ((self.words, "global_head"), (self.views, "view_head"),
                           (self.location, "location_head")):
            head.load_state_dict(checkpoint["weights"][name])
        self.axes.load_state_dict(scales)
        self.register_buffer("word_axes", frame["query_axes"])
        for i, (center, proj) in enumerate(frame["word_pca"]):
            self.register_buffer(f"center{i}", center)
            self.register_buffer(f"pca{i}", proj)

    def query(self, n, f, rows, projected):
        ref_rows = n.replay.refs[rows]
        ref, q0, text = n.replay.images[ref_rows], f.query[rows], n.text[rows]
        words = self.words.pool_edit(q0, ref, *f.batch(rows))
        q = F.normalize(self.words.plane(q0, ref, words), dim=1)
        unit = F.normalize(words, dim=1)
        v = self.beta * self.views.weights(unit, text, projected[ref_rows])
        location = self.location(unit, text, n.coords[ref_rows]) * self.location_weight
        c = project((text, words), ((self.center0, self.pca0), (self.center1, self.pca1)))
        assignment = self.axes(F.normalize(c @ self.word_axes, dim=1))
        return torch.cat((q, v, location, assignment), dim=1)

    def gallery(self, n, fixed):
        projected = self.views.visual(n.replay.images)
        return torch.cat((n.replay.images, projected, n.coords, fixed), dim=1), projected


class Objective:
    def __init__(self, native, partners, seed_query, seed_gallery, seed_active):
        self.gallery = native.replay.objective
        self.ref = self.gallery.ref
        self.partners = partners
        self.coverage = float(partners.ge(0).any(1).float().mean())
        self.seed_query, self.seed_gallery = seed_query, seed_gallery
        self.seed_active = seed_active

    def loss_from_scores(self, outputs, rows, temperature):
        query, indexes, gallery = outputs
        scores = query[indexes[:len(rows)]] @ gallery.T
        full = self.gallery.loss_from_scores(scores, rows, temperature)
        other = self.partners[rows]
        row, slot = (other >= 0).nonzero(as_tuple=True)
        if len(row):
            a, b = rows[row], other[row, slot]
            target = self.gallery.target
            direction = query[indexes[:len(rows)][row]] - query[indexes[len(rows):]]
            match = (direction * (gallery[target[a]] - gallery[target[b]])).sum(1)
            full += .5 * (F.softplus(-match / (2 * temperature)) / other.ge(0).sum(1)[row]).sum() / self.coverage
        # Preserve the previous score distribution on legal images while learning these new distinctions.
        allowed = self.gallery.allowed[self.gallery.category[rows]]
        blocked = self.gallery.blocked[rows]
        rr, cc = (blocked >= 0).nonzero(as_tuple=True)
        allowed[rr, blocked[rr, cc]] = False
        with torch.no_grad():
            old = self.seed_active.scores(rows) + self.seed_query[rows] @ self.seed_gallery.T
            teacher = (old / temperature).masked_fill(~allowed, -1e4).softmax(1)
        logprob = (scores / temperature).masked_fill(~allowed, -1e4).log_softmax(1)
        return full + .5 * F.kl_div(logprob, teacher, reduction="sum")


def run(args, rank, world, device):
    parent = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    dest = args.runs / "_checks/platonic_assignment_joint" / args.dataset
    anchor = native_stage(args) / "adapter.pt"
    config = dict(source=digest_file(Path(__file__)), base=digest_file(anchor), frame=digest_file(parent / "axes.pt"),
                  scales=digest_file(parent / "head.pt"), seed=42, lr=args.lr, epochs=args.epochs,
                  global_batch=args.global_batch, temperature=args.temperature, dataset=args.dataset, protocol=PROTOCOL)
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").exists():
            return
        torch.manual_seed(42)
        frame = load_tensor(parent / "axes.pt")
        scales = load_tensor(parent / "head.pt")["scales"]
        head = JointAssignment(load_tensor(anchor), frame, scales).to(device)
        if not (dest / "head.pt").exists():
            train = load_native(args, "train")
            feat = inputs(args, train, "train")
            h, image = encode(train, load_dino(args, "train", train.replay), frame)
            _, _, partners = alternatives(train.replay)
            with torch.no_grad():
                seed_query = head.axes(h)
                gallery, view = head.gallery(train, image)
                rows = torch.arange(8, device=device)
                before = head.query(train, feat, rows, view) @ gallery[:64].T
                seed = train.scores(rows)[:, :64] + seed_query[rows] @ image[:64].T
                if (before - seed).abs().max() > 2e-5:
                    raise ValueError("Initial joint head differs from its published retrieval score")
            objective = Objective(train, partners, seed_query, image, train)
            def scores(rows):
                other = partners[rows]
                all_rows = torch.cat((rows, other[other >= 0]))
                needed, idx = all_rows.unique(return_inverse=True)
                gallery, projected = head.gallery(train, image)
                return head.query(train, feat, needed, projected), idx, gallery
            history = fit_phase(head, scores, objective, args, dest, "global", rank, world)
            if rank == 0:
                save_tensor(dest / "head.pt", head.state_dict())
                write_json(dest / "history.json", history)
                plot_loss(history, dest / "loss.png")
            del objective, train, feat, image, h, gallery, seed_query
        synchronize()
        if rank == 0:
            with torch.inference_mode():
                head.load_state_dict(load_tensor(dest / "head.pt"))
                val = load_native(args, "val")
                feat = inputs(args, val, "val")
                _, image = encode(val, load_dino(args, "val", val.replay), frame)
                gallery, projected = head.gallery(val, image)
                ranks = []
                result = score_replay(val.replay, lambda rows: head.query(val, feat, rows, projected) @ gallery.T,
                                      records=ranks)
                result.update(protocol=PROTOCOL, scope=scope_signature(val.replay.bench))
                write_json(dest / "ranks.json", ranks)
                write_json(dest / "summary.json", result)
                print(args.dataset, result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.lr, args.global_batch, args.temperature) <= 0:
        parser.error("Expected positive optimization parameters")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
