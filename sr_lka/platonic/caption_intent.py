"""Calibrate caption and instruction evidence jointly on held-out training references."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F
from tqdm import tqdm

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import atomic_file, digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic import caption_geometry as caption
from sr_lka.platonic import intent_contrast as intent
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.caption_targets import load_caption_targets, snapshot_path
from sr_lka.platonic.edit_assignment import AssignmentWeights, encode
from sr_lka.platonic.kernel_target import group_folds, load_frozen
from sr_lka.platonic.local_assignment import LocalQueryShards
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import cache_dir, selected_indices
from sr_lka.platonic.transfer import load_dino, load_native, native_stage


def fold_predictions(args, dest, frozen, obj, cap_root, cap_data, prompt_root, rank, world, device):
    selected = torch.tensor(selected_indices(frozen.bench, args.train_references), device=device)
    folds = group_folds(obj.ref[selected])
    if len(selected) != args.train_references or len(obj.ref[selected].unique()) != len(selected):
        raise ValueError("Expected 2,048 distinct calibration references")
    config = read_json(cap_root / "config.json")
    settings = SimpleNamespace(width=config["width"], ridge=config["ridge"])
    ids, _, vectors = load_caption_targets(cap_data)
    if set(ids) != {q.target for q in frozen.bench.queries}:
        raise ValueError("Training caption image IDs differ from labeled targets")
    all_captions = vectors.new_zeros((len(frozen.names), vectors.size(1)), device=device)
    positions = {name: i for i, name in enumerate(frozen.names)}
    all_captions[[positions[n] for n in ids]] = vectors.to(device)
    for k in tqdm(range(rank, 3, world), desc="Fit reference-disjoint caption folds", disable=rank != 0):
        path = dest / f"caption-fold-{k}.pt"
        held = selected[folds == k]
        part = load_tensor(prompt_root / f"fold-{k}.pt")
        if not torch.equal(part["rows"], held.cpu()) or not part["predicted"].isfinite().all():
            raise ValueError(f"Instruction evidence does not match the held-out query rows of fold {k}")
        if path.is_file():
            continue
        held_refs = torch.zeros(len(frozen.names), dtype=torch.bool, device=device)
        held_refs[obj.ref[held]] = True
        siblings = held_refs[obj.ref]
        held_targets = torch.zeros_like(held_refs)
        held_targets[obj.target[siblings]] = True
        keep = (~siblings & ~held_targets[obj.target]).nonzero().flatten()
        frame = caption.fit(frozen, obj.target, all_captions, keep, settings)
        h, g = caption.predict(frozen, frame, held)
        save_tensor(path, dict(rows=held.cpu(), query=h.cpu(), gallery=g.cpu(), fit_rows=len(keep),
                               held_references=int(held_refs.sum()), excluded_targets=int(held_targets.sum())))
    synchronize()
    return selected, folds


def solve(batches, count):
    # For full-gallery multinomial likelihood the exact derivative is E_p[feature] - feature(GT).
    # https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html
    def likelihood(x):
        stats = torch.zeros(3, dtype=torch.float64, device=batches[0][0].device)
        for base, cap, prompt, gt in batches:
            a, b = cap.double(), prompt.double()
            scores = base.double() + float(x[0]) * a + float(x[1]) * b
            p = scores.softmax(1)
            stats[0] += (scores.logsumexp(1) - scores.gather(1, gt).flatten()).sum()
            stats[1] += ((p * a).sum(1) - a.gather(1, gt).flatten()).sum()
            stats[2] += ((p * b).sum(1) - b.gather(1, gt).flatten()).sum()
        result = (stats / count).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite out-of-fold full-gallery likelihood or gradient")
        return float(result[0]), result[1:]

    trace = []
    def objective(x):
        loss, grad = likelihood(x)
        trace.append(dict(caption=float(x[0]), intent=float(x[1]), ce=loss, gradient=grad.tolist()))
        return loss, grad

    opt = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                   bounds=[(0, None), (0, None)], options=dict(ftol=1.e-12, gtol=1.e-7, maxiter=100))
    if not opt.success:
        raise ValueError(f"Joint held-out calibration failed: {opt.message}")
    weights = opt.x
    curve = []
    for t in np.linspace(0, 1, 9):
        cap, prompt = weights * t
        curve.append(dict(scale=float(t), both=likelihood((cap, prompt))[0],
                          caption=likelihood((cap, 0.))[0], intent=likelihood((0., prompt))[0]))
    return dict(caption=float(weights[0]), intent=float(weights[1]), parent_ce=trace[0]["ce"],
                joint_ce=float(opt.fun), gradient=opt.jac.tolist(), evaluations=trace, curve=curve)


def train(args, dest, parent, cap_root, cap_data, prompt_root, rank, world, device):
    frozen = load_frozen(args, "train", device)
    native = load_native(args, "train")
    replay, obj = native.replay, native.replay.objective
    if frozen.names != replay.names or not torch.equal(frozen.refs, obj.ref):
        raise ValueError("Parent and caption training galleries or reference row order disagree")
    selected, folds = fold_predictions(args, dest, frozen, obj, cap_root, cap_data, prompt_root, rank, world, device)
    if rank == 0:
        h, g = encode(native, frozen.gallery[1], load_tensor(parent / "axes.pt"))
        head = AssignmentWeights(h.size(1)).to(device)
        head.load_state_dict(load_tensor(parent / "head.pt")["scales"])
        h = head(h)
        batches, counts = [], []
        for k in range(3):
            rows = selected[folds == k]
            cap = load_tensor(dest / f"caption-fold-{k}.pt")
            part = load_tensor(prompt_root / f"fold-{k}.pt")
            if not torch.equal(cap["rows"], rows.cpu()) or not torch.equal(part["rows"], cap["rows"]):
                raise ValueError(f"Cached semantic scores disagree on query order for training fold {k}")
            query, gallery, shift = cap["query"].to(device), cap["gallery"].to(device), part["predicted"].to(device)
            counts.append(dict(held=len(rows), fit=cap["fit_rows"], excluded_target_images=cap["excluded_targets"]))
            for a, b in shards(len(rows), args.batch):
                ix = rows[a:b]
                base = intent.selected_logits(native, h, g, ix, args.temperature)
                batches.append((base, (query[a:b] @ gallery.T) / args.temperature,
                                (shift[a:b] @ replay.images.T) / args.temperature, obj.target[ix, None]))
        fit = solve(batches, len(selected))
        fit.update(queries=len(selected), folds=counts, temperature=args.temperature,
                   parent="Fixed SR-LKA and assignment head fitted on the original training labels")
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
        for key, label in (("both", "Joint"), ("caption", "Caption only"), ("intent", "Instruction only")):
            ax.plot([p["scale"] for p in fit["curve"]], [p[key] for p in fit["curve"]], marker=".", label=label)
        ax.set(xlabel="Fraction of learned coefficients", ylabel="Held-out training cross-entropy")
        ax.legend()
        with atomic_file(dest / "calibration.png", "wb") as f:
            fig.savefig(f, format="png", dpi=150)
        plt.close(fig)
        write_json(dest / "calibration.json", fit)
        print(args.dataset, "held-out CE", fit["parent_ce"], fit["joint_ce"],
              "caption", fit["caption"], "intent", fit["intent"], flush=True)
    synchronize()


class JointQueries(LocalQueryShards):
    def __init__(self, *args, native_width):
        super().__init__(*args)
        self.native_width = native_width

    def encode_query(self, paths, edits):
        joined = super().encode_query(paths, edits)
        stop = joined.size(1) - self.local.size(1)
        d = self.native_width
        original = joined[:, :stop].clone()
        original[:, :d] += joined[:, stop:stop+d]
        return torch.cat((original, joined[:, stop+d:]), 1)


def validate(args, dest, parent, cap_root, prompt_root, deployed, rank, world, device):
    val = load_frozen(args, "val", device)
    bench, names = val.bench, val.names
    official_dir = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    official = read_json(official_dir / "config.json")
    published = read_json(deployed / "config.json")
    if (published["scope"] != scope_signature(bench) or published["protocol"] != PROTOCOL
            or published["official"] != digest_file(official_dir / "config.json")
            or published["query_source"] != "cached pooled edits" or names != list(bench.image_paths)
            or published["head"] != digest_file(parent / "head.pt") or published["axes"] != digest_file(parent / "axes.pt")):
        raise ValueError("Cached formal assignment parent has a different scope, encoder or gallery")
    axes = load_tensor(parent / "axes.pt")
    width = axes["image_pca"][0][0].numel()
    params = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
    gallery = official_gallery(bench, official_dir.parent / "gallery_cache", official, width + params["rank"] + 1)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, images=gallery, names=names))
    native = F.normalize(gallery[:, :width], dim=1)
    extra = assignment_coordinates((native, dino), axes, "image", device)
    parent_gallery = torch.cat((gallery, extra.cpu()), 1)
    val.gallery = (native.to(device), dino.to(device))
    ids = torch.arange(len(bench.queries), device=device)
    cap_h, cap_g = caption.predict(val, load_tensor(cap_root / "head.pt"), ids)
    delta = intent.prompt_delta(args, bench, list(range(len(ids))), device)
    shift = intent.apply_delta(delta, load_tensor(prompt_root / "head.pt"))
    fit = read_json(dest / "calibration.json")
    if not (cap_g.norm(dim=1) - 1).abs().lt(2.e-5).all():
        raise ValueError("Caption gallery must have constant unit norm")
    pos = {name: i for i, name in enumerate(names)}
    cols = {c: [pos[n] for n in pairs] for c, pairs in bench.galleries.items()}
    batch, cache = official["batch_size"], deployed / "query_features"
    def rank_with(matrix, model, path):
        tables = {c: normalized_features(matrix[ix]) for c, ix in cols.items()}
        return query_rankings(bench, model, tables, path, batch, rank, world)

    old_path = dest / "parent_rankings"
    baseline = rank_with(parent_gallery, QueryShards(bench, cache, old_path, batch, rank, world, True), old_path)
    if rank == 0:
        published_rows = [row for a, b in shards(len(ids), batch)
                          for row in read_json(shard_file(deployed / "rankings", a, b, "json"))]
        if baseline != published_rows or summarize(bench.dataset, baseline)["metrics"] != read_json(deployed / "metrics.json")["metrics"]:
            raise ValueError("Original validation ordering or metrics differ from the cached assignment parent")
    synchronize()
    new_path = dest / "rankings"
    if fit["caption"] == 0 and fit["intent"] == 0:
        trained = rank_with(parent_gallery, QueryShards(bench, cache, new_path, batch, rank, world, True), new_path)
    else:
        side = [(fit["intent"] * shift).cpu()]
        matrix = parent_gallery
        if fit["caption"] != 0:
            side.append((fit["caption"] * cap_h).cpu())
            matrix = torch.cat((matrix, cap_g.cpu()), 1)
        model = JointQueries(bench, cache, new_path, batch, rank, world, torch.cat(side, 1), native_width=width)
        trained = rank_with(matrix, model, new_path)
    if rank == 0:
        result = dict(dataset=bench.dataset, queries=len(trained), protocol=PROTOCOL, scope=published["scope"],
                      parent_source="cached", parent_parity=True, caption_weight=fit["caption"], intent_weight=fit["intent"],
                      metrics=summarize(bench.dataset, trained)["metrics"], parent=summarize(bench.dataset, baseline)["metrics"],
                      paired=effects(bench, trained, baseline), cutoffs=paired_cutoffs(bench.dataset, baseline, trained))
        write_json(dest / "summary.json", result)
        print(result, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    checks = args.runs / "_checks"
    parent = checks / "platonic_edit_assignment" / args.dataset
    cap_root = checks / "platonic_caption_geometry/dqu" / args.dataset
    cap_data = checks / "platonic_caption_targets/dqu" / args.dataset / "train"
    prompt_root = checks / "platonic_intent_contrast" / args.dataset / "references-2048"
    deployed = intent.parent_path(args, args.dataset, "cached")
    dest = checks / "platonic_caption_intent" / args.dataset
    cfg = {}
    if rank == 0:
        ci, pi = read_json(cap_root / "config.json"), read_json(prompt_root / "config.json")
        receipt = snapshot_path(cap_data, read_json(cap_data / "config.json")["total_targets"]).with_suffix(".json")
        if (ci["parent_axes"] != pi["parent_axes"] or ci["parent_axes"] != digest_file(parent / "axes.pt")
                or ci["parent_head"] != pi["parent"] or pi["parent"] != digest_file(parent / "head.pt")
                or pi["native"] != digest_file(native_stage(args) / "adapter.pt")
                or ci["caption_receipt"] != digest_file(receipt) or ci["temperature"] != pi["temperature"]
                or pi["prompt"] != digest_file(cache_dir(args, "train") / "complete.json")
                or pi["temperature"] != args.temperature or ci["parent_eval"] != digest_file(deployed / "complete.json")):
            raise ValueError("The fitted semantic heads disagree in training data, captions, temperature or parent")
        cfg = dict(dataset=args.dataset, protocol=PROTOCOL, seed=42, temperature=args.temperature, batch=args.batch,
                   code=digest_file(Path(__file__)), caption_fit=digest_file(cap_root / "head.pt"),
                   intent_fit=digest_file(prompt_root / "head.pt"), parent=ci["parent_head"], axes=ci["parent_axes"],
                   caption_config=digest_file(cap_root / "config.json"), intent_config=digest_file(prompt_root / "config.json"),
                   prompt_folds=[digest_file(prompt_root / f"fold-{k}.pt") for k in range(3)],
                   val_prompt=digest_file(cache_dir(args, "val") / "complete.json"), parent_eval=ci["parent_eval"])
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        if not (dest / "calibration.json").is_file():
            train(args, dest, parent, cap_root, cap_data, prompt_root, rank, world, device)
        validate(args, dest, parent, cap_root, prompt_root, deployed, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(temperature=.05, train_references=2048)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    with distributed() as runtime:
        run(args, *runtime)
