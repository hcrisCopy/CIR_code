"""Transfer the centered difference of two frozen Qwen instructions to the parent image index."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import atomic_file, digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.text_view import native_terminals
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.edit_assignment import AssignmentWeights, encode
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.local_assignment import LocalQueryShards
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import PROMPT, cache_dir, read_vectors, selected_indices
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage


def prompt_delta(args, bench, selected, device, replay=None):
    path = cache_dir(args, bench.split)
    config = read_json(path / "config.json")
    base = read_json(native_stage(args) / "config.json")
    expected = selected if bench.split == "train" else "all"
    if (config["dataset"] != bench.dataset or config["split"] != bench.split or config["selection"] != expected
            or config["prompt"] != PROMPT or config["scope"] != scope_signature(bench)
            or config["model"] != base["base_model"]
            or config["official_wrapper"] != digest_file(args.model_path / "scripts/qwen3_vl_embedding.py")):
        raise ValueError("The target-intent query archive differs in model, prompt, scope, or identities")
    task = read_vectors(path, bench, selected).to(device)
    raw = native_terminals(args.runs / args.dataset, replay or SimpleNamespace(bench=bench, queries=task))
    if not torch.isfinite(task).all() or not ((task.norm(dim=1)-1).abs() < 1e-5).all():
        raise ValueError("Expected finite unit query vectors for both instructions")
    return task - raw[selected]


def fit_delta(delta, target_residual, width):
    # Tikhonov regression around the identity. With no evidence for a correction,
    # generalized cross-validation can select the identity itself (zero fitted coefficients).
    # Standard GCV: Golub, Heath & Wahba (1979), doi:10.1080/00401706.1979.10489751.
    center = delta.mean(0)
    x = (delta - center).double()
    y = target_residual.double() - x
    vals, v = torch.linalg.eigh(x.T @ x)
    if len(x) <= width or vals[-width] <= 1e-12:
        raise ValueError("Selected training rows do not span the requested correction rank")
    vals, v = vals[-width:], v[:, -width:]
    xy = (x @ v).T @ y
    power, n = xy.square().sum(1), len(x)
    prior = y.square().sum()
    best, selected, w = float(prior / n ** 2), None, torch.zeros_like(xy)
    for ratio in (.01, .03, .1, .3, 1., 3., 10., 30., 100.):
        inv = (vals + ratio * vals.mean()).reciprocal()
        error = prior - ((2*inv - vals*inv.square()) * power).sum()
        criterion = float(error / (n - (vals * inv).sum()).square())
        if criterion < best:
            best, selected, w = criterion, ratio, inv[:, None] * xy
    return dict(center=center.cpu(), axes=v.float().cpu(), weights=w.float().cpu(),
                gcv=best, ridge_ratio=selected, rows=n)


def apply_delta(delta, frame):
    z = delta - frame["center"].to(delta)
    return z + (z @ frame["axes"].to(z)) @ frame["weights"].to(z)


def selected_logits(native, h, g, rows, temperature):
    obj = native.replay.objective
    allowed = obj.allowed[obj.category[rows]]
    blocked = obj.blocked[rows]
    i, j = (blocked >= 0).nonzero(as_tuple=True)
    allowed[i, blocked[i, j]] = False
    parent = native.scores(rows) + h[rows] @ g.T
    return (parent / temperature).masked_fill(~allowed, -torch.inf)


def calibrate(batches, n, world, device):
    def at(weight):
        stats = torch.zeros(2, device=device, dtype=torch.float64)
        for base, change, gt in batches:
            logits = base + weight * change
            stats[0] += (logits.logsumexp(1) - logits.gather(1, gt).flatten()).sum(dtype=torch.float64)
            stats[1] += ((logits.softmax(1) * change).sum(1) - change.gather(1, gt).flatten()).sum(dtype=torch.float64)
        if world > 1:
            dist.all_reduce(stats)
        loss, grad = (stats / n).tolist()
        if not math.isfinite(loss + grad):
            raise ValueError("Nonfinite held-out parent retrieval likelihood")
        trace.append(dict(weight=weight, loss=loss, derivative=grad))
        return grad

    trace = []
    gradient = at(0.)
    weight = 0.
    if gradient < 0.:
        left, right = 0., 1.
        while at(right) < 0.:
            left, right = right, 2 * right
            if right > 65536:
                raise ValueError("No finite nonnegative calibration optimum found")
        for _ in range(16):
            mid = .5 * (left + right)
            if at(mid) > 0.:
                right = mid
            else:
                left = mid
        weight = .5 * (left + right)
        at(weight)
    return dict(weight=weight, parent_ce=trace[0]["loss"], calibrated_ce=trace[-1]["loss"],
                trace=trace, rows=n, folds=3,
                parent="fixed pretrained SR-LKA + edit_assignment; exposed to original training labels")


def train(args, root, parent, rank, world, device):
    parent_cfg = read_json(parent / "config.json")
    if (parent_cfg["dataset"] != args.dataset or parent_cfg["protocol"] != PROTOCOL
            or parent_cfg["adapter"] != digest_file(native_stage(args) / "adapter.pt")
            or parent_cfg["dino"]["train"] != read_json(dino_cache(args, "train").parent / "complete.json")["sha256"]):
        raise ValueError("The deployed assignment head was fitted with different native or DINO features")
    native = load_native(args, "train")
    obj = native.replay.objective
    bench = native.replay.bench
    selected = selected_indices(bench, args.train_references)
    rows = torch.tensor(selected, device=device)
    delta = prompt_delta(args, bench, selected, device, native.replay)
    images = native.replay.images
    dino = load_dino(args, "train", native.replay)
    axes = load_tensor(parent / "axes.pt")
    h, g = encode(native, dino, axes)
    head = AssignmentWeights(h.size(1)).to(device)
    head.load_state_dict(load_tensor(parent / "head.pt")["scales"])
    h = head(h)
    if obj.ref[rows].unique().numel() != len(rows):
        raise ValueError("Training prompt sample must contain one query per reference")
    # (target - reference) - E_parent[image - reference] is the parent's remaining
    # target displacement. This is also the image-direction gradient of retrieval log likelihood.
    resid = torch.empty_like(delta)
    for a, b in tqdm(list(shards(len(rows), args.batch)), desc="Measure parent residuals", disable=rank != 0):
        ix = rows[a:b]
        logits = selected_logits(native, h, g, ix, args.temperature)
        resid[a:b] = images[obj.target[ix]] - logits.softmax(1) @ images
    folds = group_folds(obj.ref[rows])
    for k in tqdm(range(rank, 4, world), desc="Fit grouped prompt readouts", disable=rank != 0):
        path = root / ("head.pt" if k == 3 else f"fold-{k}.pt")
        if path.exists():
            continue
        if k == 3:
            save_tensor(path, fit_delta(delta, resid, args.width))
        else:
            mask = folds != k
            model = fit_delta(delta[mask], resid[mask], args.width)
            save_tensor(path, dict(rows=rows[~mask].cpu(), predicted=apply_delta(delta[~mask], model).cpu(),
                                   ridge_ratio=model["ridge_ratio"]))
    synchronize()
    oof = torch.empty_like(delta)
    ratios = []
    for k in range(3):
        part = load_tensor(root / f"fold-{k}.pt")
        if not torch.equal(part["rows"], rows[folds == k].cpu()):
            raise ValueError("Stored calibration queries differ from the reference-disjoint fold")
        oof[folds == k] = part["predicted"].to(device)
        ratios.append(part["ridge_ratio"])
    batches = []
    ix = torch.arange(rank, len(rows), world, device=device)
    for s in ix.split(args.batch):
        if not len(s):
            continue
        rel = rows[s]
        batches.append((selected_logits(native, h, g, rel, args.temperature),
                        (oof[s] @ images.T) / args.temperature, obj.target[rel, None]))
    fit = calibrate(batches, len(rows), world, device)
    if rank == 0:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
        curve = sorted(fit["trace"], key=lambda s: s["weight"])
        ax.plot([p["weight"] for p in curve], [p["loss"] for p in curve], ".-")
        ax.set(xlabel="Prompt correction weight", ylabel="Held-out parent retrieval loss")
        with atomic_file(root / "calibration.png", "wb") as f:
            fig.savefig(f, format="png", dpi=140)
        plt.close(fig)
        fit.update(ridge_ratios=ratios, temperature=args.temperature)
        write_json(root / "calibration.json", fit)
        print(args.dataset, "held-out CE", fit["parent_ce"], fit["calibrated_ce"], "weight", fit["weight"], flush=True)
    synchronize()


class ShiftedQueries(LocalQueryShards):
    def encode_query(self, paths, edits):
        joined = super().encode_query(paths, edits)
        dim = self.local.size(1)
        old = joined[:, :-dim].contiguous()
        old[:, :dim] += joined[:, -dim:]
        return old


def parent_path(args, dataset, source):
    run = "sr_lka_edit_assignment" if source == "raw" else "sr_lka_edit_assignment_cached"
    return args.runs / dataset / run / "eval/sr_lka/val/all"


def validate(args, root, parent, rank, world, device):
    source = args.parent_source
    if source == "auto":
        choice = [None]
        if rank == 0:
            ready = all((parent_path(args, d, "raw") / "complete.json").is_file() for d in ("fashioniq", "cirr"))
            choice[0] = "raw" if ready else "cached"
        if world > 1:
            dist.broadcast_object_list(choice, src=0, device=device)
        source = choice[0]
    deployed = parent_path(args, args.dataset, source)
    formal = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    original, official = read_json(deployed / "config.json"), read_json(formal / "config.json")
    bench = load_split(args.data_root, args.dataset, "val", show_progress=rank == 0)
    if (original["protocol"] != PROTOCOL or original["scope"] != scope_signature(bench)
            or original["query_source"] != ("raw images" if source == "raw" else "cached pooled edits")
            or original["official"] != digest_file(formal / "config.json")
            or original["axes"] != digest_file(parent / "axes.pt") or original["head"] != digest_file(parent / "head.pt")):
        raise ValueError("Parent validation scope, raw image configuration or assignment head differs")
    dest = root / f"val-{source}"
    cfg = dict(parent=digest_file(deployed / "complete.json"), prompt=digest_file(cache_dir(args,"val") / "complete.json"),
               model=digest_file(root / "head.pt"), calibration=digest_file(root / "calibration.json"))
    with stage_directory(dest, cfg, False, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest/"summary.json"), flush=True)
            return
        idx = list(range(len(bench.queries)))
        update = apply_delta(prompt_delta(args, bench, idx, device), load_tensor(root/"head.pt"))
        alpha = read_json(root/"calibration.json")["weight"]
        update = (update * alpha).cpu()
        axes = load_tensor(parent / "axes.pt")
        width = axes["image_pca"][0][0].numel()
        p = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
        gallery = official_gallery(bench, formal.parent / "gallery_cache", official, width + p["rank"] + 1)
        names = list(bench.image_paths)
        dino = load_dino(args,"val", SimpleNamespace(bench=bench, images=gallery, names=names))
        extras = assignment_coordinates((F.normalize(gallery[:, :width], dim=1), dino), axes, "image", device)
        merged = torch.cat((gallery, extras.cpu()), dim=1)
        order = {n:i for i,n in enumerate(names)}
        tables = {c: normalized_features(merged[[order[n] for n in cols]]) for c,cols in bench.galleries.items()}
        batch, cache = official["batch_size"], deployed / "query_features"
        old_dir, new_dir = dest / "parent_rankings", dest / "rankings"
        base_query = QueryShards(bench,cache,old_dir,batch,rank,world,True)
        old = query_rankings(bench,base_query,tables,old_dir,batch,rank,world)
        if rank == 0:
            archive = [r for a,b in shards(len(idx),batch)
                       for r in read_json(shard_file(deployed / "rankings",a,b,"json"))]
            if old != archive or summarize(bench.dataset,old)["metrics"] != read_json(deployed/"metrics.json")["metrics"]:
                raise ValueError("Parent CE calibration baseline failed official validation parity")
        synchronize()
        model = ShiftedQueries(bench,cache,new_dir,batch,rank,world,update)
        new = query_rankings(bench,model,tables,new_dir,batch,rank,world)
        if rank == 0:
            info = dict(protocol=PROTOCOL, scope=original["scope"], parent_source=source, parent_parity=True,
                        weight=alpha, parent=summarize(bench.dataset,old)["metrics"],
                        metrics=summarize(bench.dataset,new)["metrics"], paired=effects(bench,new,old),
                        cutoffs=paired_cutoffs(bench.dataset,old,new))
            write_json(dest/"summary.json",info)
            print(args.dataset, info, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    parent = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    root = args.runs / "_checks/platonic_intent_contrast" / args.dataset / f"references-{args.train_references}"
    cfg = {}
    if rank == 0:
        cfg = dict(seed=42, dataset=args.dataset, protocol=PROTOCOL, rank=args.width, temperature=args.temperature,
                   source=digest_file(Path(__file__)), prompt=digest_file(cache_dir(args,"train")/"complete.json"),
                   parent_axes=digest_file(parent/"axes.pt"), parent=digest_file(parent/"head.pt"),
                   native=digest_file(native_stage(args)/"adapter.pt"), parent_config=digest_file(parent/"config.json"))
    with stage_directory(root, cfg, args.clean, rank):
        if not (root/"calibration.json").is_file():
            train(args,root,parent,rank,world,device)
        validate(args,root,parent,rank,world,device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq","cirr"), required=True)
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--train-references", type=int, default=2048)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--temperature", type=float, default=.05)
    p.add_argument("--parent-source", choices=("auto","raw","cached"), default="auto")
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    if min(args.width, args.batch, args.temperature, args.train_references) <= 0:
        p.error("Expected positive sample size, readout rank, batch size and temperature")
    with distributed() as runtime:
        run(args,*runtime)
