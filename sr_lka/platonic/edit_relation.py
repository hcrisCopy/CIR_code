"""Learn one text-conditioned energy for a directed pair of frozen visual embeddings."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, rotation, whiten
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def fit_frame(native, dino, width):
    # Orthogonal Procrustes on corresponding training images, as in Shang et al.
    qwen = native.replay.images
    qc, qw = whiten(qwen, width)
    dc, dw = whiten(dino, width)
    transform = rotation((dino - dc) @ dw, (qwen - qc) @ qw)
    return {key: value.cpu() for key, value in
            dict(qcenter=qc, qproj=qw, dcenter=dc, dproj=dw @ transform).items()}


def image_coordinates(native, dino, frame):
    q = F.normalize((native.replay.images - frame["qcenter"]) @ frame["qproj"], dim=1)
    d = F.normalize((dino - frame["dcenter"]) @ frame["dproj"], dim=1)
    # Keep agreement and disagreement; this change of basis preserves both image views.
    return torch.cat((q + d, q - d), dim=1) * .5


class EditRelation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edit = nn.Sequential(nn.Linear(2048, 384), nn.GELU(), nn.LayerNorm(384))
        self.axes = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.axes.weight)
        self.parameters_from_text = nn.Linear(384, 3 * width)
        nn.init.zeros_(self.parameters_from_text.weight)
        nn.init.zeros_(self.parameters_from_text.bias)

    def encode_images(self, images):
        return F.normalize(self.axes(images), dim=-1)

    def relation(self, text):
        code = self.edit(text * math.sqrt(text.size(-1)))
        source, target, linear = self.parameters_from_text(code).chunk(3, -1)
        gain, twist = linear.chunk(2, -1)
        unit = math.sqrt(source.size(-1))
        return source.tanh() / unit, target.tanh() / unit, .35 + gain.tanh(), twist.tanh()

    def oriented(self, image, gain, twist):
        # Each 2D subspace has a scale and a signed quarter-turn; the transpose negates that turn.
        x, y = image.reshape(len(image), -1, 2).unbind(-1)
        return torch.stack((gain * x - twist * y, gain * y + twist * x), dim=-1).flatten(1)

    def forward_query(self, ref, relation):
        _, target, gain, twist = relation
        return target + self.oriented(ref, gain, twist)

    def inverse_query(self, target, relation):
        source, _, gain, twist = relation
        return source + self.oriented(target, gain, -twist)


class DirectedObjective:
    def __init__(self, replay):
        # Bi-Blip4CIR trains both directions. We tie them through a score and its transpose.
        swapped = [replace(row, reference=row.target, target=row.reference) for row in replay.bench.queries]
        bench = replace(replay.bench, queries=swapped)
        self.forward = replay.objective
        self.inverse = GalleryObjective(bench, swapped, replay.names, replay.images)
        self.ref = self.forward.ref

    def loss_from_scores(self, scores, rows, temperature):
        forward, inverse = scores
        return (self.forward.loss_from_scores(forward, rows, temperature)
                + .25 * self.inverse.loss_from_scores(inverse, rows, temperature))


def run(args, rank, world):
    path = args.runs / "_checks/platonic_edit_relation" / args.dataset
    stage = native_stage(args)
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset, seed=42, width=args.width, epochs=args.epochs, lr=args.lr,
                   global_batch=args.global_batch, temperature=args.temperature, weight=args.weight,
                   source=digest_file(Path(__file__)), adapter=digest_file(stage / "adapter.pt"),
                   protocol=PROTOCOL, dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
    with stage_directory(path, cfg, args.clean, rank):
        if (path / "summary.json").exists():
            return
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(42)
        head = EditRelation(args.width * 2).to(device)
        if not (path / "head.pt").exists():
            train = load_native(args, "train")
            dino = load_dino(args, "train", train.replay)
            if rank == 0 and not (path / "frame.pt").exists():
                save_tensor(path / "frame.pt", fit_frame(train, dino, args.width))
            synchronize()
            frame = {k: v.to(device) for k, v in load_tensor(path / "frame.pt").items()}
            images = image_coordinates(train, dino, frame)
            objective = DirectedObjective(train.replay)

            def scores(rows):
                gallery = head.encode_images(images)
                relation = head.relation(train.text[rows])
                forward = head.forward_query(gallery[objective.ref[rows]], relation)
                inverse = head.inverse_query(gallery[objective.forward.target[rows]], relation)
                return train.scores(rows) + args.weight * (forward @ gallery.T), inverse @ gallery.T

            history = fit_phase(head, scores, objective, args, path, "view", rank, world)
            if rank == 0:
                save_tensor(path / "head.pt", {k: v.cpu() for k, v in head.state_dict().items()})
                write_json(path / "history.json", history)
                plot_loss(history, path / "loss.png")
            del train, dino, images, objective
        synchronize()
        if rank == 0:
            with torch.inference_mode():
                head.load_state_dict(load_tensor(path / "head.pt"))
                head.eval()
                frame = {k: v.to(device) for k, v in load_tensor(path / "frame.pt").items()}
                val = load_native(args, "val")
                official = read_json(stage.parents[1] / "eval/sr_lka/val/all/metrics.json")
                if official["partial"] or official["scope_sha256"] != scope_signature(val.replay.bench):
                    raise ValueError("Validation scope differs from the published index")
                dino = load_dino(args, "val", val.replay)
                gallery = head.encode_images(image_coordinates(val, dino, frame))
                query = head.forward_query(gallery[val.replay.refs], head.relation(val.text))
                ranks = []
                result = score_replay(val.replay, lambda ids: val.scores(ids) + args.weight * (query[ids] @ gallery.T),
                                      records=ranks)
                result.update(protocol=PROTOCOL, scope=official["scope_sha256"])
                write_json(path / "ranks.json", ranks)
                write_json(path / "summary.json", result)
                print(args.dataset, result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.0004)
    parser.add_argument("--temperature", type=float, default=.04)
    parser.add_argument("--weight", type=float, default=.30)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.global_batch, args.epochs, args.lr, args.temperature, args.weight) <= 0:
        parser.error("Expected positive model and optimization parameters")
    with distributed() as (rank, world, _):
        run(args, rank, world)
