"""Learn one indexable target vector from the edit/image/edit view and paired training images."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import load_split
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.platonic.instruction_first import load_instruction_first
from sr_lka.platonic.native_patches import load_native_patches
from sr_lka.platonic.transfer import load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def view_directory(args, split):
    path = args.view_root / args.dataset
    if args.train_cache_limit and split == "train":
        path = path / f"first-{args.train_cache_limit}"
    return path / split


def inputs(args, split):
    native = load_native(args, split)
    replay, device = native.replay, native.coords.device
    selected = replay.bench
    if split == "train" and args.train_cache_limit:
        selected = load_split(args.data_root, args.dataset, split, limit=args.train_cache_limit, show_progress=False)
    cache = view_directory(args, split)
    config = read_json(cache / "config.json")
    if (config["scope"] != scope_signature(selected) or config["order"] != "edit/image/edit"
            or config["layer"] != 28 or config["dataset"] != args.dataset or config["split"] != split):
        raise ValueError(f"Echoed view disagrees with the {split} queries")
    keys = [q.key for q in selected.queries]
    positions = {q.key: i for i, q in enumerate(replay.bench.queries)}
    rows = torch.tensor([positions[k] for k in keys], device=device)
    regions, terminal = load_instruction_first(cache, keys, device=device)
    patchdir = args.patch_root / args.dataset / split
    patches, basis = load_native_patches(patchdir, replay.names)
    pooled = torch.cat([block.to(device).float().mean(1) for block in patches.split(256)])
    identity = dict(dino_basis=basis, qwen_model=config["model"], projection=config["projection"],
                    order=config["order"], grid=config["grid"], width=config["width"], layer=config["layer"])
    return native, rows, regions, terminal, pooled, identity


def fit_alignment(pooled, coords):
    """Regress paired train-image DINO patch means onto the frozen Qwen gallery axes."""
    xcenter, ycenter = pooled.mean(0), coords.mean(0)
    x = pooled - xcenter
    gram = x.T @ x
    gram.diagonal().add_(.1 * gram.diagonal().mean().clamp_min(1.e-8))
    weights = torch.linalg.solve(gram, x.T @ (coords - ycenter))
    return dict(xcenter=xcenter, ycenter=ycenter, weights=weights)


def gallery_coordinates(native, pooled, alignment):
    projected = (pooled - alignment["xcenter"]) @ alignment["weights"] + alignment["ycenter"]
    return F.normalize(native.coords, dim=-1), F.normalize(projected, dim=-1)


class InstructionReadout(nn.Module):
    def __init__(self, query_dim, patch_dim, axes, width):
        super().__init__()
        self.condition = nn.Linear(query_dim, width, bias=False)
        self.region_key = nn.Linear(patch_dim, width, bias=False)
        self.region_value = nn.Linear(patch_dim, width)
        self.reference = nn.Linear(axes, width, bias=False)
        self.readout = nn.Sequential(nn.LayerNorm(4 * width), nn.Linear(4 * width, width),
                                     nn.GELU(), nn.Linear(width, axes))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.terminal_logit = nn.Parameter(torch.tensor(math.log(.2 / .8) / 4.))
        self.gallery_logits = nn.Parameter(torch.zeros(axes))

    def terminal_weight(self):
        return torch.sigmoid(4. * self.terminal_logit)

    def forward(self, native, rows, regions, terminal, gallery):
        zq, zd = gallery
        refs = native.replay.refs[rows]
        gate = torch.sigmoid(self.gallery_logits)
        # Each gallery axis combines two estimates of the same coordinate; all images share the gate.
        source = (1. - gate) * zq[refs] + gate * zd[refs]
        condition = self.condition(F.layer_norm(terminal - native.replay.images[refs], (terminal.size(1),)))
        regions = F.layer_norm(regions.float(), (regions.size(-1),))
        attention = (self.region_key(regions) * condition[:, None]).sum(-1) / math.sqrt(condition.size(1))
        evidence = (attention.softmax(1)[:, :, None] * self.region_value(regions)).sum(1)
        ref = self.reference(F.layer_norm(source, (source.size(1),)))
        joint = torch.cat((condition, evidence, ref, evidence * ref), 1)
        location = .6 * self.readout(joint).tanh() / math.sqrt(source.size(1))
        # Replace a learned fraction of the first 2048-D dot product only. The two existing
        # correction terms keep their exact deployed scores. The result is still one dot product.
        original = native.base_query[rows]
        width = terminal.size(1)
        global_query = torch.lerp(original[:, :width], terminal, self.terminal_weight())
        query = torch.cat((global_query, original[:, width:]), dim=1)
        return (query @ native.base_gallery.T + native.location[rows] @ native.coords.T
                + (location * (1. - gate)) @ zq.T + (location * gate) @ zd.T)


class TrainingRows:
    def __init__(self, objective, rows):
        self.objective, self.rows = objective, rows
        self.ref = objective.ref[rows]

    def loss_from_scores(self, scores, local, temperature):
        return self.objective.loss_from_scores(scores, self.rows[local], temperature)


def train(args, dest, rank, world):
    native, rows, regions, terminal, pooled, identity = inputs(args, "train")
    alignment = fit_alignment(pooled, native.coords)
    gallery = gallery_coordinates(native, pooled, alignment)
    torch.manual_seed(42)
    spec = dict(query_dim=terminal.size(1), patch_dim=regions.size(-1), axes=native.coords.size(1), width=args.width)
    head = InstructionReadout(**spec).to(rows.device)
    objective = TrainingRows(native.replay.objective, rows)
    def scores(local):
        return head(native, rows[local], regions[local], terminal[local], gallery)
    history = fit_phase(head, scores, objective, args, dest, "global", rank, world)
    if rank == 0:
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", dict(identity=identity, spec=spec, count=len(rows),
                    weights={k: v.cpu() for k, v in head.state_dict().items()},
                    alignment={k: v.cpu() for k, v in alignment.items()}))


@torch.no_grad()
def evaluate(args, dest):
    native, rows, regions, terminal, pooled, identity = inputs(args, "val")
    ckpt = load_tensor(dest / "head.pt")
    replay = native.replay
    if ckpt["identity"] != identity or not torch.equal(rows, torch.arange(len(replay.refs), device=rows.device)):
        raise ValueError("Validation data differ from the training representation or the full query order")
    gallery = gallery_coordinates(native, pooled, {k: v.to(rows.device) for k, v in ckpt["alignment"].items()})
    head = InstructionReadout(**ckpt["spec"]).to(rows.device).eval()
    head.load_state_dict(ckpt["weights"])
    published = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    official = read_json(published / "metrics.json")
    base = [r for p in sorted((published / "rankings").glob("*.json")) for r in read_json(p)]
    if (official["protocol"] != PROTOCOL or official["partial"] or official["scope_sha256"] != scope_signature(replay.bench)
            or [r["key"] for r in base] != [q.key for q in replay.bench.queries]
            or summarize(args.dataset, base)["metrics"] != official["metrics"]):
        raise ValueError("Published reference ranks differ from the validation benchmark")
    def scores(ids):
        return head(native, ids, regions[ids], terminal[ids], gallery)
    ranks = []
    result = score_replay(replay, scores, batch_size=args.eval_batch, records=ranks)
    result.update(versus_native=effects(replay.bench, ranks, base), changes=paired_cutoffs(args.dataset, base, ranks))
    write_json(dest / "ranks_instruction_readout.json", ranks)
    gate = torch.sigmoid(head.gallery_logits)
    write_json(dest / "summary.json", dict(native={"metrics": official["metrics"]}, instruction_readout=result,
               train_queries=ckpt["count"], validation_scope=official["scope_sha256"],
               validation_inputs=cache_signature(args, "val"), terminal_weight=float(head.terminal_weight()),
               dino_weight_mean=float(gate.mean()), dino_weights=gate.tolist(), trainable=sum(p.numel() for p in head.parameters())))
    print(args.dataset, result["metrics"], result["versus_native"], flush=True)


def cache_signature(args, split):
    return dict(echo=digest_file(view_directory(args, split) / "complete.json"),
                dino=digest_file(args.patch_root / args.dataset / split / "complete.json"))


def run(args, rank, world):
    args.view_root = args.view_root or args.runs / "_checks/platonic_instruction_first"
    args.patch_root = args.patch_root or args.runs / "_checks/platonic_native_patches"
    dest = args.runs / "_checks/platonic_instruction_readout" / args.dataset
    if args.train_cache_limit:
        dest = dest / f"first-{args.train_cache_limit}"
    config = {}
    if rank == 0:
        config = {k: getattr(args, k) for k in ("dataset", "train_cache_limit", "width", "temperature", "global_batch", "lr", "epochs")}
        config.update(protocol=PROTOCOL, train_inputs=cache_signature(args, "train"), seed=42,
                      source=digest_file(Path(__file__)), adapter=digest_file(native_stage(args) / "adapter.pt"))
    with stage_directory(dest, config, args.clean, rank):
        if args.phase == "eval" and not (dest / "head.pt").is_file():
            raise FileNotFoundError(f"Train the readout before evaluating: {dest}")
        if not (dest / "head.pt").is_file():
            train(args, dest, rank, world)
        synchronize()
        if args.phase != "train" and rank == 0:
            summary = dest / "summary.json"
            if not summary.exists() or read_json(summary)["validation_inputs"] != cache_signature(args, "val"):
                evaluate(args, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--phase", choices=("train", "eval", "all"), default="all")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--view-root", type=Path)
    parser.add_argument("--train-cache-limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.0008)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.train_cache_limit < 0 or min(args.epochs, args.global_batch, args.width, args.eval_batch) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature))):
        parser.error("Invalid training count, dimensions or schedule")
    with distributed() as (rank, world, _):
        run(args, rank, world)
