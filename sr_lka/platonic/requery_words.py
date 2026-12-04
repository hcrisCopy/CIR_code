"""Read the original full-width edit tokens again, using the task-instruction query as context."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tqdm import tqdm

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation
from sr_lka.model import WeightedPlane
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.assignment_joint import JointAssignment, inputs
from sr_lka.platonic.edit_assignment import AssignmentObjective, AssignmentWeights, alternatives, encode, fit_axes, project
from sr_lka.platonic.intent_composer import ComposerQueries
from sr_lka.platonic.intent_contrast import parent_path
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import PROMPT, cache_dir, read_vectors, selected_indices
from sr_lka.platonic.transfer import NativeInputs, dino_cache, load_dino, load_native, native_stage, whiten
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def prompt(args, bench, rows, device):
    folder = cache_dir(args, bench.split)
    cfg = read_json(folder / "config.json")
    if (cfg["prompt"] != PROMPT or cfg["dataset"] != args.dataset or cfg["split"] != bench.split
            or cfg["model"] != read_json(native_stage(args) / "config.json")["base_model"]
            or cfg["official_wrapper"] != digest_file(args.model_path / "scripts/qwen3_vl_embedding.py")
            or cfg["scope"] != scope_signature(bench) or cfg["selection"] != (rows if bench.split == "train" else "all")):
        raise ValueError("Task-prompt vectors do not match the frozen model and benchmark")
    q = read_vectors(folder, bench, rows).to(device)
    if not (q.norm(dim=1) - 1).abs().lt(1e-5).all():
        raise ValueError("Expected finite unit task-query vectors")
    return q


def train_stage(head, score, objective, directory, schedule, rank, world, assignment=False):
    opt = SimpleNamespace(epochs=6 if assignment else 12, lr=.003 if assignment else .0003,
                          global_batch=128 if assignment else 256, temperature=.05)
    history = fit_phase(head, score, objective, opt, directory, schedule, rank, world)
    if rank == 0:
        write_json(directory / "history.json", history)
        plot_loss(history, directory / "loss.png")


def shadow(args, dest, data, f, rows, p, rank, world, device):
    """Fit all four supervised components exclusively on references outside the pilot."""
    packed = dest / "adapter.pt"
    if (dest / "head.pt").is_file() and packed.is_file():
        return
    image, dino = data.gallery
    selected = [data.bench.queries[i] for i in rows.tolist()]
    obj = GalleryObjective(data.bench, selected, data.names, image)
    text = data.keys[1][rows]
    torch.manual_seed(42)
    words = WeightedPlane(2048, p["dim"], p["score_width"]).to(device)
    def global_scores(ix):
        ids = rows[ix]
        return words(f.query[ids], image[obj.ref[ix]], *f.batch(ids)) @ image.T
    train_stage(words, global_scores, obj, dest / "word", "global", rank, world)
    with torch.no_grad():
        pooled, qs = [], []
        for ids in rows.split(128):
            r = image[data.refs[ids]]
            w = words.pool_edit(f.query[ids], r, *f.batch(ids))
            pooled.append(w)
            qs.append(F.normalize(words.plane(f.query[ids], r, w), dim=1))
        edit, q = torch.cat(pooled), torch.cat(qs)
        unit = F.normalize(edit, dim=1)
    torch.manual_seed(42)
    view = TextViewHead(2048, p["rank"]).to(device)
    def view_scores(ix):
        g = view.visual(image)
        v = p["beta"] * view.weights(unit[ix], text[ix], g[obj.ref[ix]])
        return q[ix] @ image.T + v @ g.T
    train_stage(view, view_scores, obj, dest / "view", "view", rank, world)
    with torch.no_grad():
        g = view.visual(image)
        v = p["beta"] * view.weights(unit, text, g[obj.ref])
        base_query, base_gallery = torch.cat((q, v), 1), torch.cat((image, g), 1)
        center, axes = whiten(image, p["width"])
        basis = dict(native=axes, offset=-center @ axes)
        coords = image @ axes + basis["offset"]
    torch.manual_seed(42)
    location = TargetLocation(2048, p["width"]).to(device)
    coefficient = p["weight"] / math.sqrt(p["width"])
    def location_scores(ix):
        z = coefficient * location(unit[ix], text[ix], coords[obj.ref[ix]])
        return base_query[ix] @ base_gallery.T + z @ coords.T
    train_stage(location, location_scores, obj, dest / "location", "view", rank, world)
    with torch.no_grad():
        z = coefficient * location(unit, text, coords[obj.ref])
        replay = SimpleNamespace(refs=obj.ref, bench=SimpleNamespace(queries=selected), images=image,
                                 edit=edit, objective=obj)
        native = NativeInputs(replay, text, coords, base_query, base_gallery, z)
        pairs, weights, partners = alternatives(replay)
        if rank == 0 and not (dest / "axes.pt").is_file():
            save_tensor(dest / "axes.pt", fit_axes(native, dino, pairs, weights, p["width"]))
        synchronize()
        h, g = encode(native, dino, load_tensor(dest / "axes.pt"))
    torch.manual_seed(42)
    assignment = AssignmentWeights(h.size(1)).to(device)
    paired = AssignmentObjective(native, h, g, partners)
    def assignment_scores(ix):
        return native.scores(ix) + assignment(h[ix]) @ g.T, assignment
    train_stage(assignment, assignment_scores, paired, dest / "assignment", "view", rank, world, True)
    if rank == 0:
        heads = dict(global_head=words.state_dict(), view_head=view.state_dict(), location_head=location.state_dict(), basis=basis)
        save_tensor(packed, dict(model_args=p, weights=heads, fit_rows=rows.cpu()))
        save_tensor(dest / "head.pt", dict(scales=assignment.state_dict(), training_pairs=pairs.size(1)))
    synchronize()


@torch.no_grad()
def readout(head, anchor, ref, ref_view, ref_coords, text, batch, override=None):
    # Capture the original scorer's scalar per-word logits without duplicating its definition.
    capture = []
    hook = head.words.score.register_forward_hook(lambda _, __, y: capture.append(y.squeeze(-1)))
    try:
        words = head.words.pool_edit(anchor, ref, *batch)
    finally:
        hook.remove()
    mask = batch[2]
    weights = capture[0].masked_fill(~mask, torch.finfo(capture[0].dtype).min).softmax(1) * mask
    if override is not None:
        words = override
    q = F.normalize(head.words.plane(anchor, ref, words), dim=1)
    unit = F.normalize(words, dim=1)
    v = head.beta * head.views.weights(unit, text, ref_view)
    location = head.location_weight * head.location(unit, text, ref_coords)
    combined = project((text, words), ((head.center0, head.pca0), (head.center1, head.pca1)))
    extra = head.axes(F.normalize(combined @ head.word_axes, dim=1))
    return (q, v, location, extra), words, weights


def packed(channels, basis):
    q, view, location, assignment = channels
    return torch.cat((q + location @ basis.T, view, torch.zeros_like(view[:, :1]), assignment), 1)


@torch.no_grad()
def compare(head, f, images, refs, text, basis, indices, task, native=None):
    views = head.views.visual(images)
    axes, bias = basis["native"].to(images), basis["offset"].to(images)
    coords = images @ axes + bias
    old, new, fixed, variation = [], [], [], []
    for a, b in shards(len(indices), 128):
        ids = indices[a:b]
        r = refs[ids]
        values = images[r], views[r], coords[r], text[ids], f.batch(ids)
        c0, w0, p0 = readout(head, f.query[ids], *values)
        ct, _, pt = readout(head, task[a:b], *values)
        cf, _, _ = readout(head, task[a:b], *values, override=w0)
        if native is not None:
            # Reproduce all three original components and the full-width pooled edit.
            for left, right in ((c0[0], native.replay.queries[ids]), (c0[1], native.base_query[ids, 2048:]),
                                (c0[2], native.location[ids]), (w0, native.replay.edit[ids])):
                if not torch.allclose(left, right, atol=2e-4, rtol=1e-4):
                    raise ValueError("Default-prompt token replay differs from the original query component")
        old.append(packed(c0, axes))
        new.append(packed(ct, axes))
        fixed.append(packed(cf, axes))
        variation.append(.5 * (pt - p0).abs().sum(1))
    return tuple(torch.cat(v) for v in (old, new, fixed, variation))


def combined_gallery(head, images, dino, axes):
    view = head.views.visual(images)
    padding = (1 - view.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
    extra = assignment_coordinates((images, dino), axes, "image", images.device)
    return torch.cat((images, view, padding, extra), 1)


def calibrate(args, root, rank, world, device):
    data = load_frozen(args, "train", device)
    pilot = selected_indices(data.bench, 2048)
    held = torch.tensor(pilot, device=device)
    task = prompt(args, data.bench, pilot, device)
    held_refs = data.refs[held]
    keep = (~torch.isin(data.refs, held_refs)).nonzero().flatten()
    if len(held) != 2048 or held_refs.unique().numel() != len(held) or torch.isin(data.refs[keep], held_refs).any():
        raise ValueError("Expected 2048 unique training calibration references disjoint from the fit")
    stub = SimpleNamespace(replay=SimpleNamespace(bench=data.bench, names=data.names), coords=data.refs)
    f = inputs(args, stub, "train")
    directory = root / "shadow"
    architecture = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
    shadow(args, directory, data, f, keep, architecture, rank, world, device)
    if rank == 0:
        adapter, axes = load_tensor(directory / "adapter.pt"), load_tensor(directory / "axes.pt")
        if not torch.equal(adapter["fit_rows"], keep.cpu()):
            raise ValueError("Shadow training references differ from this holdout")
        model = JointAssignment(adapter, axes, load_tensor(directory / "head.pt")["scales"]).to(device).eval()
        with torch.no_grad():
            old, new, fixed, tv = compare(model, f, data.gallery[0], data.refs, data.keys[1],
                                          adapter["weights"]["basis"], held, task)
            g = combined_gallery(model, *data.gallery, axes)
            obj = GalleryObjective(data.bench, [data.bench.queries[i] for i in pilot], data.names, data.gallery[0])
            grid = (0., .25, .5, .75, 1.)
            gains = [[] for _ in grid]
            frozen = []
            for a, b in tqdm(list(shards(len(held), 64)), desc="Rank unseen training references"):
                ix = torch.arange(a, b, device=device)
                allowed = obj.allowed[obj.category[ix]]
                blocked = obj.blocked[ix]
                rr, cc = torch.where(blocked >= 0)
                allowed[rr, blocked[rr, cc]] = False
                gt = obj.target[ix, None]
                if not allowed.gather(1, gt).all():
                    raise ValueError("Shadow holdout excludes a positive image")
                allowed.scatter_(1, gt, False)
                base, step = old[ix] @ g.T, (new[ix] - old[ix]) @ g.T
                def utility(s):
                    target = s.gather(1, gt)
                    r = 1 + ((s > target) & allowed).sum(1) + .5 * ((s == target) & allowed).sum(1)
                    return ((r <= 50) / torch.log2(1 + r)).cpu()
                for k, alpha in enumerate(grid):
                    gains[k].append(utility(base + alpha * step))
                frozen.append(utility(fixed[ix] @ g.T))
            values = torch.stack([torch.cat(parts) for parts in gains])
            delta = values - values[0]
            lower = delta.mean(1) - delta.std(1) / math.sqrt(len(held))
            alpha = grid[int(lower.argmax())]
            write_json(root / "calibration.json", dict(alpha=alpha, fit_queries=len(keep), held_references=len(held),
                       split="all sibling edits excluded; every supervised head refitted from initialization",
                       criterion="whole legal training gallery nDCG@50 mean paired gain minus one SE",
                       grid=grid, ndcg=values.mean(1).tolist(), gain_minus_se=lower.tolist(),
                       task_with_default_words_ndcg=float(torch.cat(frozen).mean()), mean_token_tv=float(tv.mean())))
    synchronize()


@torch.inference_mode()
def validate(args, root, source, rank, world, device):
    base = native_stage(args)
    parent = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    deployed = parent_path(args, args.dataset, source)
    formal = base.parents[1] / "eval/sr_lka/val/all"
    published, cfg = read_json(deployed / "config.json"), read_json(formal / "config.json")
    adapter, axes = load_tensor(base / "adapter.pt"), load_tensor(parent / "axes.pt")
    scales = load_tensor(parent / "head.pt")["scales"]
    native = load_native(args, "val")
    replay = native.replay
    bench = replay.bench
    batch = cfg["batch_size"]
    if (published["scope"] != scope_signature(bench) or published["protocol"] != PROTOCOL
            or published["official"] != digest_file(formal / "config.json")
            or published["query_source"] != ("raw images" if source == "raw" else "cached pooled edits")
            or published["head"] != digest_file(parent / "head.pt") or published["axes"] != digest_file(parent / "axes.pt")
            or published["dino"] != read_json(dino_cache(args, "val").parent / "complete.json")["sha256"]
            or cfg["adapter_sha256"] != digest_file(base / "adapter.pt")):
        raise ValueError("Published parent weights, candidate or query inputs differ from this run")
    dest = root / f"val-{source}"
    val_cfg = dict(source=source, official=digest_file(formal / "config.json"), parent=digest_file(deployed / "complete.json"),
                   calibration=digest_file(root / "calibration.json"), prompt=digest_file(cache_dir(args, "val") / "complete.json"))
    with stage_directory(dest, val_cfg, False, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        original = official_gallery(bench, formal.parent / "gallery_cache", cfg, 2048 + adapter["model_args"]["rank"] + 1)
        dino = load_dino(args, "val", replay)
        extra = assignment_coordinates((F.normalize(original[:, :2048], dim=1), dino), axes, "image", device)
        gallery = torch.cat((original, extra.cpu()), dim=1)
        if not (gallery.norm(dim=1) - math.sqrt(3)).abs().lt(3e-5).all():
            raise ValueError("The merged parent gallery must have constant row norm")
        lookup = {k:i for i, k in enumerate(replay.names)}
        pools = {c: normalized_features(gallery[[lookup[k] for k in names]]) for c, names in bench.galleries.items()}
        def rank_with(name, vectors=None):
            folder = dest / name
            encoder = (QueryShards(bench, deployed / "query_features", folder, batch, rank, world, True)
                       if vectors is None else ComposerQueries(bench, vectors, folder, batch, rank, world))
            return query_rankings(bench, encoder, pools, folder, batch, rank, world)
        base_ranks = rank_with("parent_rankings")
        if rank == 0:
            original_rows = [r for a, b in shards(len(bench.queries), batch)
                             for r in read_json(shard_file(deployed / "rankings", a, b, "json"))]
            if base_ranks != original_rows or summarize(args.dataset, base_ranks)["metrics"] != read_json(deployed / "metrics.json")["metrics"]:
                raise ValueError("Original parent validation rankings failed exact replay")
        synchronize()
        f = inputs(args, native, "val")
        ids = torch.arange(len(bench.queries), device=device)
        task = prompt(args, bench, ids.tolist(), device)
        head = JointAssignment(adapter, axes, scales).to(device).eval()
        old, new, fixed, tv = compare(head, f, replay.images, replay.refs, native.text, adapter["weights"]["basis"], ids, task, native)
        # Check the fourth (DINO assignment) component independently, using the original code path.
        h, _ = encode(native, dino, axes)
        independent = head.axes(h)
        if not torch.allclose(old[:, -independent.size(1):], independent, atol=2e-5, rtol=1e-4):
            raise ValueError("Default-prompt edit-assignment replay differs from its original component")
        cache_original = rank_with("cached_default_rankings", old.cpu())
        cache_requeried = rank_with("cached_task_rankings", new.cpu())
        parts = []
        for a, b in shards(len(bench.queries), batch):
            part = load_tensor(shard_file(deployed / "query_features", a, b, "pt"))
            if part["ids"] != [q.key for q in bench.queries[a:b]]:
                raise ValueError("Published parent query identity changed")
            parts.append(torch.cat((part["features"], part["extra"]), dim=1))
        anchor = torch.cat(parts)
        change = (new - old).cpu()
        switched = rank_with("task_rankings", anchor + change)
        fixed_rank = rank_with("task_fixed_word_rankings", anchor + (fixed - old).cpu())
        alpha = read_json(root / "calibration.json")["alpha"]
        result = rank_with("rankings", anchor + alpha * change)
        if rank == 0:
            if (alpha == 0 and result != base_ranks) or (alpha == 1 and result != switched):
                raise ValueError("The selected interpolation endpoint changed the parent or task ranks")
            records = {"parent":base_ranks, "cached_default":cache_original, "cached_task":cache_requeried,
                       "task":switched, "task_fixed_words":fixed_rank, "selected":result}
            report = dict(protocol=PROTOCOL, scope=published["scope"], parent_source=source, alpha=alpha,
                          query_count=len(result), parent_parity=True, mean_word_weight_tv=float(tv.mean()),
                          positive_word_tv_fraction=float((tv > .01).float().mean()),
                          cached_vs_parent_different_rows=sum(x != y for x,y in zip(cache_original,base_ranks,strict=True)),
                          max_cached_vs_parent_coordinate_difference=float((old.cpu() - anchor).abs().max()),
                          metrics={k:summarize(args.dataset,v)["metrics"] for k,v in records.items()},
                          selected_vs_parent=paired_cutoffs(args.dataset,base_ranks,result),
                          word_reallocation_only=paired_cutoffs(args.dataset,fixed_rank,switched))
            write_json(dest / "summary.json", report)
            print(args.dataset, report, flush=True)


def run(args, rank, world, device):
    source = args.parent_source
    if source == "auto":
        source = "raw" if all((parent_path(args, d, "raw") / "complete.json").is_file()
                              for d in ("fashioniq", "cirr")) else "cached"
    root = args.runs / "_checks/platonic_requery_words" / args.dataset / ("fixed" if args.fixed else "reference-holdout")
    parent = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset, protocol=PROTOCOL, source=digest_file(Path(__file__)), seed=42,
                   calibration="prespecified alpha 1" if args.fixed else "2048 reference-disjoint shadow",
                   native=digest_file(native_stage(args) / "adapter.pt"), trained_axes=digest_file(parent / "axes.pt"),
                   trained_head=digest_file(parent / "head.pt"))
        if not args.fixed:
            cfg.update(pilot=digest_file(cache_dir(args, "train") / "complete.json"),
                       frozen_inputs=read_json(native_stage(args) / "config.json")["inputs"],
                       dino=read_json(dino_cache(args, "train").parent / "complete.json")["sha256"])
    with stage_directory(root, cfg, args.clean, rank):
        if not (root / "calibration.json").is_file():
            if args.fixed:
                if rank == 0:
                    write_json(root / "calibration.json", dict(alpha=1., fit_queries=0,
                               criterion="full switch prespecified before validation; no calibration targets"))
                synchronize()
            else:
                calibrate(args, root, rank, world, device)
        validate(args, root, source, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--parent-source", choices=("auto", "raw", "cached"), default="auto")
    parser.add_argument("--fixed", action="store_true", help="Test the full requery without any fitting or train prompt cache.")
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(train_references=2048)
    args = parser.parse_args()
    with distributed() as setup:
        run(args, *setup)
