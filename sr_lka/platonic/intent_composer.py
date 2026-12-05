"""Train one relative-target readout on frozen Qwen instructions and paired Qwen/DINO image changes."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.assignment_inference import QueryShards, prepare_native
from sr_lka.platonic.edit_assignment import alternatives, inverse_sqrt
from sr_lka.platonic.intent_examples import check_vectors, read_train_intent, train_directory
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.target_intent import PROMPT, cache_dir, read_vectors
from sr_lka.platonic.transfer import dino_cache, native_stage, whiten
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def intent(args, data, device):
    training = data.bench.split == "train"
    folder = train_directory(args.runs, args.dataset) if training else cache_dir(args, "val")
    cfg = read_json(folder / "config.json")
    if (cfg["selection"] != "all" or cfg["prompt"] != PROMPT or cfg["split"] != data.bench.split
            or cfg["dataset"] != args.dataset or cfg["scope"] != scope_signature(data.bench)
            or cfg["model"] != read_json(native_stage(args) / "config.json")["base_model"]
            or cfg["official_wrapper"] != digest_file(args.model_path / "scripts/qwen3_vl_embedding.py")):
        raise ValueError("The prompted queries must match the full official split and the frozen Qwen model")
    values = (read_train_intent(args.runs, data.bench) if training else
              read_vectors(folder, data.bench, list(range(len(data.refs)))))
    check_vectors(values, len(data.refs), folder)
    return values.to(device)


def transform(x, frame):
    mean, axes = frame
    return (x - mean.to(x)) @ axes.to(x)


def cpu_pca(x, width):
    return tuple(v.cpu() for v in whiten(x, width))


@torch.no_grad()
def fit_frame(data, task, objective, width):
    # Regularized CCA of paired edit displacements (whitened cross-covariance SVD).
    # The two sides observe the same annotated change. Weight each reference image equally.
    # https://proceedings.mlr.press/v28/andrew13.html
    ref, target = objective.ref, objective.target
    views = [cpu_pca(x, width) for x in data.gallery]
    weight = ref.bincount(minlength=len(data.names))[ref].double().reciprocal()
    weight = weight / weight.sum()
    changes = []
    for x, axes in zip(data.gallery, views, strict=True):
        z = transform(x, axes)
        diff = (z[target] - z[ref]).double()
        changes.append((diff - weight @ diff) * weight.sqrt()[:, None])
    x, y = changes
    left, right = inverse_sqrt(x), inverse_sqrt(y)
    u, corr, vh = torch.linalg.svd(left @ (x.T @ y) @ right, full_matrices=False)
    rot = [(left @ u).float().cpu(), (right @ vh.T).float().cpu()]
    n = len(ref)
    q0, text = data.keys[:2]
    return dict(image_pca=views, canonical=rot, correlations=corr.clamp(0, 1).float().cpu(),
                task_change_mean=(task[:n] - data.gallery[0][ref]).mean(0).cpu(),
                prompt=cpu_pca(task[:n] - q0[:n], width), edit=cpu_pca(text[:n], width))


def inputs(data, task, frame, n):
    q0, text = data.keys[:2]
    x, _ = data.gallery
    ref = data.refs[:n]
    u, v = [transform(image, pca) @ rotation.to(image) for image, pca, rotation in
            zip(data.gallery, frame["image_pca"], frame["canonical"], strict=True)]
    # The leading half of axes use consensus. Keep each model's own coordinates on the
    # remaining axes, where edit displacements agree less. These are not independent factors.
    k = u.size(1) // 2
    corr = frame["correlations"][:k].to(u)
    shared = (u[:, :k] + v[:, :k]) / (2 * (1 + corr)).sqrt()
    z = F.normalize(torch.cat((shared, u[:, k:], v[:, k:]), 1), dim=1)
    signal = (task[:n] - x[ref] - frame["task_change_mean"].to(x)) @ frame["image_pca"][0][1].to(x)
    instruction = transform(task[:n] - q0[:n], frame["prompt"])
    text = transform(text[:n], frame["edit"])
    condition = torch.cat([F.normalize(part, dim=1) for part in (signal, instruction, text)] + [z[ref]], 1)
    if not torch.isfinite(condition).all() or not (z.norm(dim=1) - 1).abs().lt(2e-5).all():
        raise ValueError("Nonfinite query condition or zero-norm image location")
    return condition, z


class RelativeTarget(nn.Module):
    def __init__(self, condition_dim, location_dim, hidden):
        super().__init__()
        self.change = nn.Sequential(nn.LayerNorm(condition_dim), nn.Linear(condition_dim, hidden),
                                    nn.GELU(), nn.Linear(hidden, location_dim))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, task, condition, reference):
        target = F.normalize(reference + self.change(condition), dim=1)
        # One learned global score scale. At initialization the ranking equals q_task @ x.T.
        return torch.cat((task, 4 * self.gain * target), 1)


class RetrievalObjective:
    def __init__(self, gallery, partners):
        self.gallery, self.ref, self.partners = gallery, gallery.ref, partners
        self.coverage = float(partners.ge(0).any(1).float().mean())

    def loss_from_scores(self, state, rows, temperature):
        query, inverse, images = state
        selected = query[inverse[:len(rows)]]
        loss = self.gallery.loss_from_scores(selected @ images.T, rows, temperature)
        other = self.partners[rows]
        row, slot = torch.where(other >= 0)
        if len(row):
            target = self.gallery.target
            qdiff = selected[row] - query[inverse[len(rows):]]
            idiff = images[target[rows[row]]] - images[target[other[row, slot]]]
            # Same edit_assignment 2x2 assignment loss; neither image is an unconditional negative.
            margin = (qdiff * idiff).sum(1)
            pair_loss = F.softplus(-margin / (2 * temperature)) / (other >= 0).sum(1)[row]
            loss = loss + .5 * pair_loss.sum() / self.coverage
        return loss


def train(args, dest, rank, world, device):
    data = load_frozen(args, "train", device)
    task = intent(args, data, device)
    rows = data.bench.queries[:args.train_limit or len(data.refs)]
    gallery = GalleryObjective(data.bench, rows, data.names, data.gallery[0])
    if not torch.equal(data.refs[:len(rows)], gallery.ref):
        raise ValueError("Training references do not match the original image order")
    pair_inputs = SimpleNamespace(bench=SimpleNamespace(queries=rows), refs=gallery.ref)
    pairs, _, partners = alternatives(pair_inputs)
    axes = dest / "axes.pt"
    if rank == 0 and not axes.is_file():
        save_tensor(axes, fit_frame(data, task, gallery, args.width))
    synchronize()
    condition, z = inputs(data, task, load_tensor(axes), len(rows))
    images = torch.cat((data.gallery[0], z), 1)
    dimensions = (condition.size(1), z.size(1), args.hidden)
    torch.manual_seed(42)
    head = RelativeTarget(*dimensions).to(device)
    objective = RetrievalObjective(gallery, partners)

    def scores(ix):
        other = partners[ix]
        needed, inverse = torch.cat((ix, other[other >= 0])).unique(return_inverse=True)
        return head(task[needed], condition[needed], z[gallery.ref[needed]]), inverse, images

    history = fit_phase(head, scores, objective, args, dest, "global", rank, world)
    if rank == 0:
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", dict(dimensions=dimensions, weights=head.state_dict(), queries=len(rows),
                                           pairs=pairs.size(1), train_scope=scope_signature(data.bench)))


class ComposerQueries(QueryShards):
    def __init__(self, bench, vectors, folder, batch, rank, world):
        super().__init__(bench, None, folder, batch, rank, world, False)
        self.vectors = vectors

    def encode_query(self, paths, edits):
        a, b = next(self.pending)
        rows = self.bench.queries[a:b]
        if paths != [self.bench.image_paths[q.reference] for q in rows] or edits != [q.caption for q in rows]:
            raise ValueError("The validation query order has changed")
        return self.vectors[a:b]


@torch.inference_mode()
def evaluate(args, dest, rank, world, device):
    data = load_frozen(args, "val", device)
    bench = data.bench
    base = native_stage(args)
    formal, cfg, context = prepare_native(args, bench, base, rank, world, device)
    native_dir = args.runs / "../assets/qwen/native_queries" / args.dataset / "queries"
    query_cache(args, bench, cfg, base / "adapter.pt", native_dir, rank, world, device)
    native_width = load_tensor(base / "adapter.pt")["model_args"]["rank"]
    original = official_gallery(bench, formal.parent / "gallery_cache", cfg, 2048 + native_width + 1)
    positions = {name: i for i, name in enumerate(data.names)}
    columns = {c: [positions[n] for n in names] for c, names in bench.galleries.items()}
    batch = cfg["batch_size"]

    def rank_with(matrix, encoder, directory):
        pools = {c: normalized_features(matrix[ix]) for c, ix in columns.items()}
        return query_rankings(bench, encoder, pools, directory, batch, rank, world)

    native_rows = dest / "native_rankings"
    reference = rank_with(original, QueryShards(bench, native_dir, native_rows, batch, rank, world, False), native_rows)
    if rank == 0:
        published = [r for a, b in shards(len(bench.queries), batch)
                     for r in read_json(shard_file(formal / "rankings", a, b, "json"))]
        if (reference != published or
                summarize(bench.dataset, reference)["metrics"] != read_json(formal / "metrics.json")["metrics"]):
            raise ValueError("Direct native re-evaluation did not reproduce the complete original rankings")
    synchronize()
    data.gallery = (F.normalize(original[:, :2048].to(device), dim=1), data.gallery[1])
    task = intent(args, data, device)
    condition, z = inputs(data, task, load_tensor(dest / "axes.pt"), len(data.refs))
    ckpt = load_tensor(dest / "head.pt")
    head = RelativeTarget(*ckpt["dimensions"]).to(device).eval()
    head.load_state_dict(ckpt["weights"])
    vectors = head(task, condition, z[data.refs]).cpu()
    images = torch.cat((data.gallery[0], z), dim=1).cpu()
    if not (images.norm(dim=1) - math.sqrt(2)).abs().lt(2e-5).all():
        raise ValueError("The official cosine rank would alter the trained inner-product ordering")
    folder = dest / "rankings"
    results = rank_with(images, ComposerQueries(bench, vectors, folder, batch, rank, world), folder)
    if rank == 0:
        summary = dict(protocol=PROTOCOL, scope=context["scope_sha256"], training_queries=ckpt["queries"],
                       training_pairs=ckpt["pairs"], queries=len(results), native_parity=True,
                       native=summarize(bench.dataset, reference)["metrics"], metrics=summarize(bench.dataset, results)["metrics"],
                       cutoffs=paired_cutoffs(bench.dataset, reference, results), location_scale=float(4 * head.gain),
                       parameters=sum(p.numel() for p in head.parameters()))
        write_json(dest / "summary.json", summary)
        print(args.dataset, summary, flush=True)


def run(args, rank, world, device):
    dest = args.runs / "_checks/platonic_intent_composer" / args.dataset
    if args.train_limit:
        dest = dest / f"first-{args.train_limit}"
    cfg = {}
    if rank == 0:
        cfg = {k: getattr(args, k) for k in ("dataset", "width", "hidden", "lr", "epochs", "temperature",
                                              "global_batch", "train_limit")}
        cfg.update(protocol=PROTOCOL, seed=42, source=digest_file(Path(__file__)),
                   adapter=digest_file(native_stage(args) / "adapter.pt"),
                   instruction={s: digest_file(p / "complete.json") for s, p in (
                       ("train", train_directory(args.runs, args.dataset)), ("val", cache_dir(args, "val")))},
                   dino={s: digest_file(dino_cache(args, s).parent / "complete.json") for s in ("train", "val")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(args.dataset, read_json(dest / "summary.json"), flush=True)
            return
        if not (dest / "head.pt").is_file():
            train(args, dest, rank, world, device)
        synchronize()
        evaluate(args, dest, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--train-limit", type=int, default=0, help="Training query prefix for a smoke run; 0 uses all.")
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(split="val", clean_queries=False)
    args = parser.parse_args()
    if (min(args.hidden, args.epochs, args.lr, args.global_batch, args.temperature) <= 0 or args.width < 2
            or args.train_limit < 0 or (args.train_limit and args.train_limit <= args.width)):
        parser.error("Expected positive training parameters and more training queries than canonical dimensions")
    with distributed() as setup:
        run(args, *setup)
