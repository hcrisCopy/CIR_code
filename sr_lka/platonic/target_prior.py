"""Train the original word, view, location and assignment heads using the empirical training target distribution."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation
from sr_lka.model import WeightedPlane
from sr_lka.platonic import assignment_inference
from sr_lka.platonic.assignment_inference import QueryShards, prepare_native, stage_queries
from sr_lka.platonic.assignment_joint import JointAssignment, inputs
from sr_lka.platonic.edit_assignment import AssignmentObjective, AssignmentWeights, alternatives, encode, fit_axes
from sr_lka.platonic.intent_composer import ComposerQueries
from sr_lka.platonic.intent_contrast import parent_path
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.requery_words import combined_gallery, packed, train_stage
from sr_lka.platonic.transfer import NativeInputs, dino_cache, load_dino, native_stage, whiten


class TargetObjective(GalleryObjective):
    """Add log c(category,image) to each legal training logit, including the positive."""

    def __init__(self, bench, selected, names, images):
        super().__init__(bench, selected, names, images)
        categories, n = self.allowed.shape
        self.counts = torch.bincount(self.category * n + self.target, minlength=categories*n).reshape(categories,n)
        if self.counts.sum() != len(selected) or not self.counts[self.category, self.target].gt(0).all():
            raise ValueError("Training target counts do not cover every selected positive")
        # log(0) is deliberate: an image never observed as a target contributes zero
        # probability mass to this TRAINING denominator. No table is consulted at inference.
        self.log_count = self.counts.float().log()

    def loss_from_scores(self, scores, local, temperature):
        # The parent applies the unchanged reference/known-positive/category exclusions and
        # divides by temperature. Add T*log(c) to express exp(s/T)*c in the same score units.
        return super().loss_from_scores(scores + temperature * self.log_count[self.category[local]], local, temperature)


def token_inputs(args, data, split):
    if getattr(args, "dual_inputs", None) is not None:
        return args.dual_inputs.training_tokens(data, split)
    stub = SimpleNamespace(replay=SimpleNamespace(bench=data.bench, names=data.names), coords=data.refs)
    return inputs(args, stub, split)


def train(args, root, rank, world, device):
    data = load_frozen(args, "train", device)
    feat = token_inputs(args, data, "train")
    image, dino = data.gallery
    n = len(data.refs) if not args.train_limit else min(args.train_limit, len(data.refs))
    rows = data.bench.queries[:n]
    obj = TargetObjective(data.bench, rows, data.names, image)
    if not torch.equal(obj.ref, data.refs[:n]):
        raise ValueError("Target objective and token cache disagree about training references")
    if rank == 0:
        stats = {}
        for k, name in enumerate(data.bench.galleries):
            c = obj.counts[k][obj.allowed[k]]
            stats[name] = dict(rows=int(c.sum()), cached_images=len(c), seen_as_target=int((c>0).sum()),
                               zero_mass=int((c==0).sum()), multiple_occurrences=int((c>1).sum()), max_count=int(c.max()))
        write_json(root / "target_frequency.json", stats)
    text = data.keys[1][:n]
    official = load_tensor(native_stage(args) / "adapter.pt")
    p = official["model_args"]
    torch.manual_seed(42)
    words = WeightedPlane(2048, p["dim"], p["score_width"]).to(device)
    def word_scores(ix):
        return words(feat.query[ix], image[obj.ref[ix]], *feat.batch(ix)) @ image.T
    train_stage(words, word_scores, obj, root / "word", "global", rank, world)
    with torch.no_grad():
        pooled, queries = [], []
        for ix in torch.arange(n, device=device).split(128):
            r = image[obj.ref[ix]]
            w = words.pool_edit(feat.query[ix], r, *feat.batch(ix))
            pooled.append(w)
            queries.append(F.normalize(words.plane(feat.query[ix], r, w), dim=1))
        edit, q = torch.cat(pooled), torch.cat(queries)
        unit = F.normalize(edit, dim=1)
    torch.manual_seed(42)
    view = TextViewHead(2048, p["rank"]).to(device)
    def view_scores(ix):
        g = view.visual(image)
        w = p["beta"] * view.weights(unit[ix], text[ix], g[obj.ref[ix]])
        return q[ix] @ image.T + w @ g.T
    train_stage(view, view_scores, obj, root / "view", "view", rank, world)
    with torch.no_grad():
        g = view.visual(image)
        v = p["beta"] * view.weights(unit, text, g[obj.ref])
        qbase, gbase = torch.cat((q,v),1), torch.cat((image,g),1)
        center, basis = whiten(image, p["width"])
        offset = -center @ basis
        z = image @ basis + offset
    torch.manual_seed(42)
    loc = TargetLocation(2048, p["width"]).to(device)
    scale = p["weight"] / math.sqrt(p["width"])
    def location_scores(ix):
        return qbase[ix] @ gbase.T + (scale * loc(unit[ix], text[ix], z[obj.ref[ix]])) @ z.T
    train_stage(loc, location_scores, obj, root / "location", "view", rank, world)
    with torch.no_grad():
        replay = SimpleNamespace(refs=obj.ref, bench=SimpleNamespace(queries=rows), images=image, edit=edit, objective=obj)
        native = NativeInputs(replay, text, z, qbase, gbase, scale * loc(unit, text, z[obj.ref]))
        pairs, weights, partners = alternatives(replay)
        if rank == 0 and not (root / "axes.pt").is_file():
            save_tensor(root / "axes.pt", fit_axes(native, dino, pairs, weights, p["width"]))
        synchronize()
        h, g = encode(native, dino, load_tensor(root / "axes.pt"))
    torch.manual_seed(42)
    a = AssignmentWeights(h.size(1)).to(device)
    paired = AssignmentObjective(native, h, g, partners)
    def assignment_scores(ix):
        return native.scores(ix) + a(h[ix]) @ g.T, a
    train_stage(a, assignment_scores, paired, root / "assignment", "view", rank, world, True)
    if rank == 0:
        weights = dict(global_head=words.state_dict(), view_head=view.state_dict(), location_head=loc.state_dict(),
                       basis=dict(native=basis, offset=offset))
        save_tensor(root / "adapter.pt", dict(dataset=args.dataset, base_model=official["base_model"], model_args=p, weights=weights))
        save_tensor(root / "head.pt", dict(scales=a.state_dict(), training_pairs=pairs.size(1)))
        write_json(root / "fit.json", dict(rows=n, train_scope=scope_signature(data.bench), pairs=pairs.size(1),
                   schedule="12/12/12/6 epochs", loss="all eligible training logits adjusted by log category target count",
                   hashes={f:digest_file(root/f) for f in ("adapter.pt","head.pt","axes.pt")}))
    synchronize()


def weights_from(adapter_dir, assignment_dir, device):
    adapter, axes = load_tensor(adapter_dir / "adapter.pt"), load_tensor(assignment_dir / "axes.pt")
    head = JointAssignment(adapter, axes, load_tensor(assignment_dir / "head.pt")["scales"]).to(device).eval()
    return adapter, axes, head


def cached_queries(head, adapter, axes, feat, data):
    x = data.gallery[0]
    b = adapter["weights"]["basis"]
    basis = b["native"].to(x)
    native = SimpleNamespace(replay=SimpleNamespace(images=x, refs=data.refs), text=data.keys[1],
                             coords=x @ basis + b["offset"].to(x))
    g = head.views.visual(x)
    widths = [2048, g.size(1), basis.size(1), axes["query_axes"].size(1)]
    out = []
    for ix in torch.arange(len(data.refs), device=x.device).split(128):
        channels = head.query(native, feat, ix, g).split(widths, dim=1)
        out.append(packed(channels, basis).cpu())
    return torch.cat(out)


@torch.inference_mode()
def validate(args, root, raw, rank, world, device):
    kind = "raw" if raw else "cached"
    receipt = read_json(root / "fit.json")
    if receipt["hashes"] != {f:digest_file(root/f) for f in ("adapter.pt","head.pt","axes.pt")}:
        raise ValueError("New model files differ from the completed training receipt")
    data = load_frozen(args, "val", device)
    bench = data.bench
    base = native_stage(args)
    parent = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    formal, cfg, context = prepare_native(args, bench, base, rank, world, device)
    deployed = parent_path(args, args.dataset, "raw")
    parent_cfg = {}
    if raw:
        if not (deployed / "complete.json").is_file():
            assignment_inference.run(SimpleNamespace(**{**vars(args), "clean":False}), rank, world, device)
        parent_cfg = read_json(deployed / "config.json")
        if (parent_cfg["query_source"] != "raw images" or parent_cfg["scope"] != context["scope_sha256"]
                or parent_cfg["protocol"] != PROTOCOL or parent_cfg["official"] != digest_file(formal/"config.json")
                or parent_cfg["axes"] != digest_file(parent/"axes.pt") or parent_cfg["head"] != digest_file(parent/"head.pt")
                or parent_cfg["dino"] != read_json(dino_cache(args, "val").parent/"complete.json")["sha256"]):
            raise ValueError("Published original-image parent differs from the current protocol or sources")
    dest = root / f"val-{kind}"
    eval_cfg = dict(protocol=PROTOCOL, scope=context["scope_sha256"], query_source=kind, new=receipt["hashes"],
                    parent_adapter=digest_file(base/"adapter.pt"), parent_head=digest_file(parent/"head.pt"),
                    parent_axes=digest_file(parent/"axes.pt"), official=digest_file(formal/"config.json"),
                    dino=digest_file(dino_cache(args,"val").parent/"complete.json"))
    if raw:
        eval_cfg["published_parent"] = digest_file(deployed/"complete.json")
    with stage_directory(dest, eval_cfg, False, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(args.dataset, kind, read_json(dest/"summary.json"), flush=True)
            return
        old_adapter, old_axes, old = weights_from(base, parent, device)
        adapter, axes, new = weights_from(root, root, device)
        original = official_gallery(bench, formal.parent/"gallery_cache", cfg, 2048 + old_adapter["model_args"]["rank"] + 1)
        # The first 2048 columns are the original-image frozen Qwen vector. Every learned
        # candidate channel below is recalculated with the corresponding head.
        x = original[:, :2048].to(device).contiguous()
        data.gallery = (x, data.gallery[1])
        new_gallery = combined_gallery(new, x, data.gallery[1], axes).cpu()
        batch = cfg["batch_size"]
        ids = {s:i for i,s in enumerate(data.names)}
        cols = {c:[ids[s] for s in names] for c,names in bench.galleries.items()}
        def ranks(gallery, name, queries=None, archive=None):
            folder = dest / name
            if not (gallery.norm(dim=1) - math.sqrt(3)).abs().lt(3e-5).all():
                raise ValueError("Candidate rows must have equal norm")
            encoder = (QueryShards(bench,archive,folder,batch,rank,world,True) if archive is not None
                       else ComposerQueries(bench,queries,folder,batch,rank,world))
            return query_rankings(bench, encoder, {c:normalized_features(gallery[ix]) for c,ix in cols.items()},
                                  folder, batch, rank, world)
        if raw:
            # Match the original parent's CPU normalization before projecting both
            # candidate branches on GPU, including roundoff at tied recall cutoffs.
            old_dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=data.names, images=original))
            original_extra = assignment_inference.assignment_coordinates(
                (F.normalize(original[:, :2048], dim=1), old_dino), old_axes, "image", device)
            parent_gallery = torch.cat((original, original_extra.cpu()), 1)
            baseline = ranks(parent_gallery, "parent_rankings", archive=deployed/"query_features")
            if rank == 0:
                archive = [r for a,b in shards(len(bench.queries),batch)
                           for r in read_json(shard_file(deployed/"rankings",a,b,"json"))]
                if baseline != archive or summarize(args.dataset,baseline)["metrics"] != read_json(deployed/"metrics.json")["metrics"]:
                    raise ValueError("Raw parent failed per-query parity with the published original-image run")
            synchronize()
            cache = dest / "query_features"
            stage_queries(args, bench, cfg, root, cache, axes, new.axes, rank, world, device)
            synchronize()
            result = ranks(new_gallery, "rankings", archive=cache)
        else:
            f = token_inputs(args, data, "val")
            # Both arms use exactly the same archived tokens, Qwen image vectors and DINO image index.
            parent_gallery = combined_gallery(old, x, data.gallery[1], old_axes).cpu()
            baseline = ranks(parent_gallery, "parent_rankings", cached_queries(old,old_adapter,old_axes,f,data))
            result = ranks(new_gallery, "rankings", cached_queries(new,adapter,axes,f,data))
        if rank == 0:
            report = dict(protocol=PROTOCOL, scope=context["scope_sha256"], queries=len(result), training_rows=receipt["rows"],
                          source="new raw-image encoder" if raw else "new head on archived full-width default-prompt edit tokens",
                          parent_source="published raw parent" if raw else "parent head on the same archived full-width edit tokens",
                          raw_parent_parity=raw, training_prior_at_inference=False,
                          metrics=summarize(args.dataset,result)["metrics"], parent=summarize(args.dataset,baseline)["metrics"],
                          paired=effects(bench,result,baseline), cutoffs=paired_cutoffs(args.dataset,baseline,result))
            write_json(dest/"summary.json",report)
            print(args.dataset, kind, report, flush=True)


def run(args, rank, world, device):
    root = args.runs / "_checks/platonic_target_prior" / args.dataset
    if args.train_limit:
        root = root / f"first-{args.train_limit}"
    cfg = {}
    if rank == 0:
        native = native_stage(args)
        cfg = dict(dataset=args.dataset, protocol=PROTOCOL, training_limit=args.train_limit, seed=42,
                   objective="all-class log target count per training category, unsmoothed",
                   schedule="word/view/location: 12 x 256, lr 0.0003; assignment: 6 x 128, lr 0.003; T=0.05",
                   implementation={f:digest_file(Path(__file__).with_name(f)) for f in
                                   ("target_prior.py","requery_words.py","edit_assignment.py","assignment_joint.py")},
                   objective_source=digest_file(Path(__file__).parents[1]/"gallery_objective.py"),
                   optimizer_source=digest_file(Path(__file__).parents[1]/"train_dual_view.py"),
                   base_config=digest_file(native/"config.json"), architecture=load_tensor(native/"adapter.pt")["model_args"],
                   training_gallery=digest_file(dino_cache(args,"train").parent/"complete.json"))
    with stage_directory(root, cfg, args.clean, rank):
        if not (root/"fit.json").is_file():
            train(args, root, rank, world, device)
        synchronize()
        for kind in (("cached","raw") if args.phase == "all" else (args.phase,)):
            validate(args, root, kind == "raw", rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq","cirr"))
    parser.add_argument("--phase", choices=("all","cached","raw"), default="all")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--train-limit", type=int, default=0, help="Training query prefix used only for smoke runs.")
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(split="val", cached_edits=False, workers=4)
    args = parser.parse_args()
    if args.train_limit < 0:
        parser.error("--train-limit must be nonnegative")
    with distributed() as setup:
        run(args, *setup)
