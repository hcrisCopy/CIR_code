"""Learn bounded edit-token corrections to Qwen's direct task-instruction retrieval."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.assignment_inference import QueryShards, prepare_native
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.intent_composer import ComposerQueries, RetrievalObjective, cpu_pca, intent, transform
from sr_lka.platonic.intent_examples import train_directory
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.target_intent import cache_dir
from sr_lka.platonic.task_edit_tokens import load_task_edit_tokens
from sr_lka.platonic.transfer import dino_cache, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def token_path(args, split):
    return args.runs / "../assets/qwen/edit_tokens" / args.dataset / split


def load_inputs(args, split, device):
    data = load_frozen(args, split, device)
    task = intent(args, data, device)
    directory = token_path(args, split)
    cfg = read_json(directory / "config.json")
    if (cfg["dataset"] != args.dataset or cfg["split"] != split or cfg["limit"] or
            cfg["scope"] != scope_signature(data.bench) or cfg["queries"] != len(data.refs)
            or cfg["model"] != read_json(native_stage(args) / "config.json")["base_model"]):
        raise ValueError("Task edit-token cache differs from the complete split or Qwen checkpoint")
    tokens = load_task_edit_tokens(directory, [q.key for q in data.bench.queries], device=device)
    if (tokens.terminal.shape != task.shape or (tokens.terminal * task).sum(1).min() < .9999
            or (tokens.terminal - task).abs().max() > .012):
        raise ValueError("Edit-token rows must reproduce the published task-instruction terminal")
    return data, task, tokens


def locations(images, frame):
    # Each offline image has one vote from each frozen backbone, independent of its norm or dataset.
    blocks = [F.normalize(transform(image, pca), dim=1) for image, pca in zip(images, frame, strict=True)]
    result = torch.cat(blocks, dim=1) / math.sqrt(len(blocks))
    if not (result.norm(dim=1) - 1).abs().lt(2e-5).all():
        raise ValueError("Invalid joint gallery coordinates")
    return result


def bounded(v):
    return v / (1 + v.norm(dim=1, keepdim=True))


class EditReadout(nn.Module):
    def __init__(self, token_dim, location_dim, width):
        super().__init__()
        self.word = nn.Linear(token_dim, width, bias=False)
        self.task = nn.Linear(2048, width, bias=False)
        self.reference = nn.Linear(location_dim, width, bias=False)
        self.context_norm = nn.LayerNorm(width)
        self.fuse = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU())
        self.qwen = nn.Linear(width, 2048, bias=False)
        self.position = nn.Linear(width, location_dim + 1, bias=False)
        for layer in (self.qwen, self.position):
            nn.init.zeros_(layer.weight)

    def forward(self, task, ref_image, ref_location, late, early, mask):
        # Identical word transform and symmetric average: interchanging the two layers changes no score.
        scale = math.sqrt(self.word.in_features)
        words = .5 * (F.gelu(self.word(scale * late.float())) + F.gelu(self.word(scale * early.float())))
        context = self.context_norm(self.task(task - ref_image) + self.reference(ref_location))
        logits = (words * context[:, None]).sum(-1) / math.sqrt(words.size(-1))
        prob = logits.masked_fill(~mask, -1e4).softmax(1) * mask
        pooled = (prob[:, :, None] * words).sum(1)
        features = self.fuse(torch.cat((pooled, pooled * context), 1))
        # A blank edit contributes exactly zero even after the biases have been trained.
        features = features * mask.any(1, keepdim=True)
        raw = self.qwen(features)
        direction = bounded(raw - (raw * task).sum(1, keepdim=True) * task)
        pos = self.position(features)
        displaced = F.normalize(ref_location + pos[:, :-1], dim=1)
        offset = bounded(displaced - F.normalize(ref_location, dim=1) + pos[:, -1:].tanh() * ref_location)
        return direction, offset


def correction(head, task, tokens, data, coords, rows):
    late, early, mask = tokens.batch(rows)
    ref = data.refs[rows]
    return head(task[rows], data.gallery[0][ref], coords[ref], late, early, mask)


def holdout(refs):
    names = refs.unique()
    n = min(2048, max(1, len(names) // 5))
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(42)).to(refs.device)
    held = torch.isin(refs, names[order[:n]])
    return torch.where(~held)[0], torch.where(held)[0]


def fit(args, directory, data, task, tokens, coords, rows, rank, world):
    # Keep local pair indices within the active fit. A held-out reference can never supply a partner.
    bench_rows = [data.bench.queries[i] for i in rows.tolist()]
    objective = GalleryObjective(data.bench, bench_rows, data.names, data.gallery[0],
                                 siblings=args.siblings)
    if not torch.equal(data.refs[rows], objective.ref):
        raise ValueError("Misaligned active training references")
    _, _, partners = alternatives(SimpleNamespace(bench=SimpleNamespace(queries=bench_rows), refs=objective.ref))
    paired = RetrievalObjective(objective, partners)
    spec = (tokens.early.size(1), coords.size(1), args.hidden)
    torch.manual_seed(42)
    head = EditReadout(*spec).to(rows.device)
    checkpoint = directory / "head.pt"
    if not checkpoint.is_file():
        images = torch.cat((data.gallery[0], coords), 1)
        with torch.no_grad():
            start = correction(head, task, tokens, data, coords, rows[:8])
            if any(x.count_nonzero() for x in start):
                raise ValueError("The untrained readout must exactly reproduce task-instruction scores")
        def score(local):
            other = partners[local]
            needed, inverse = torch.cat((local, other[other >= 0])).unique(return_inverse=True)
            idx = rows[needed]
            dq, dz = correction(head, task, tokens, data, coords, idx)
            # Candidate-independent reference terms in delta dot (candidate - reference) cancel.
            return torch.cat((task[idx] + dq, dz), 1), inverse, images
        history = fit_phase(head, score, paired, args, directory, "global", rank, world)
        if rank == 0:
            save_tensor(checkpoint, dict(spec=spec, weights=head.state_dict(), rows=rows.cpu()))
            write_json(directory / "history.json", history)
            plot_loss(history, directory / "loss.png")
    synchronize()
    state = load_tensor(checkpoint)
    if tuple(state["spec"]) != spec or not torch.equal(state["rows"], rows.cpu()):
        raise ValueError("Saved edit readout belongs to another training partition")
    head.load_state_dict(state["weights"])
    return head.eval()


@torch.no_grad()
def calibrate(args, data, task, tokens, coords, head, objective, held, dest, rank, world):
    # For every weight pair measure the annotated target's rank against ALL legal training
    # candidates. Discounted gain gives the highest weight to correcting near-top mistakes.
    grid = (0., .125, .25, .5, .75, 1.)
    weights = sorted(((a, b) for a in grid for b in grid if a + b <= 1), key=lambda p: (sum(p), *p))
    refs, inverse = objective.ref[held].unique(return_inverse=True)
    counts = inverse.bincount(minlength=len(refs))
    gains = torch.zeros(len(weights), len(refs), device=held.device, dtype=torch.float64)
    for a, b in tqdm(list(shards(len(held), 64, rank, world)), desc="Rank held-out training edits", disable=rank != 0):
        ix = held[a:b]
        gt = objective.target[ix, None]
        dq, dz = correction(head, task, tokens, data, coords, ix)
        base = task[ix] @ data.gallery[0].T
        qpart, zpart = dq @ data.gallery[0].T, dz @ coords.T
        legal = objective.allowed[objective.category[ix]]
        block = objective.blocked[ix]
        rr, cc = torch.where(block >= 0)
        legal[rr, block[rr, cc]] = False
        if not legal.gather(1, gt).all():
            raise ValueError("Held-out annotated target is not an eligible training candidate")
        legal.scatter_(1, gt, False)
        for k, (alpha, beta) in enumerate(weights):
            score = base + alpha * qpart + beta * zpart
            target = score.gather(1, gt)
            # Average tied ranks for this training statistic. Official evaluation uses rank_query.
            r = 1 + ((score > target) & legal).sum(1) + .5 * ((score == target) & legal).sum(1)
            utility = ((r <= 50) / torch.log2(1 + r)).double()
            gains[k].index_add_(0, inverse[a:b], utility)
    if world > 1:
        dist.all_reduce(gains)
    if rank == 0:
        means = gains / counts
        delta = means - means[0]
        lower = delta.mean(1) - delta.std(1, unbiased=False) / math.sqrt(len(refs))
        best = int(lower.argmax())
        write_json(dest, dict(qwen=weights[best][0], location=weights[best][1], references=len(refs),
                   queries=len(held), statistic="training nDCG@50, reference-equal, paired gain minus one standard error",
                   candidates="full legal train gallery", scores=[dict(qwen=a, location=b, ndcg=float(means[k].mean()),
                   gain_minus_se=float(lower[k])) for k, (a, b) in enumerate(weights)]))
    synchronize()


def training(args, dest, rank, world, device):
    data, task, tokens = load_inputs(args, "train", device)
    n = min(len(data.refs), args.train_limit or len(data.refs))
    rows = torch.arange(n, device=device)
    keep, held = holdout(data.refs[:n])
    objective = GalleryObjective(data.bench, data.bench.queries[:n], data.names, data.gallery[0],
                                 siblings=args.siblings)
    path = dest / "gallery.pt"
    if rank == 0 and not path.is_file():
        seen = torch.cat((objective.ref[keep], objective.target[keep])).unique()
        seen = seen[~torch.isin(seen, objective.ref[held].unique())]
        save_tensor(path, dict(pca=[cpu_pca(v[seen], args.width) for v in data.gallery], fit_images=seen.cpu(),
                               held_rows=held.cpu(), projection=tokens.projection_sha256))
    synchronize()
    frame = load_tensor(path)
    if not torch.equal(frame["held_rows"], held.cpu()) or frame["projection"] != tokens.projection_sha256:
        raise ValueError("The saved gallery geometry uses another token projection or holdout split")
    coords = locations(data.gallery, frame["pca"])
    path = dest / "calibration.json"
    if not path.is_file():
        preview = fit(args, dest / "calibration_fit", data, task, tokens, coords, keep, rank, world)
        calibrate(args, data, task, tokens, coords, preview, objective, held, path, rank, world)
    fit(args, dest / "full_fit", data, task, tokens, coords, rows, rank, world)


@torch.inference_mode()
def validate(args, dest, rank, world, device):
    data, task, tokens = load_inputs(args, "val", device)
    bench, base = data.bench, native_stage(args)
    formal, cfg, context = prepare_native(args, bench, base, rank, world, device)
    native_dir = args.runs / "../assets/qwen/native_queries" / args.dataset / "queries"
    query_cache(args, bench, cfg, base / "adapter.pt", native_dir, rank, world, device)
    width = load_tensor(base / "adapter.pt")["model_args"]["rank"]
    original = official_gallery(bench, formal.parent / "gallery_cache", cfg, 2048 + width + 1)
    positions = {name: i for i, name in enumerate(data.names)}
    columns = {c: [positions[n] for n in names] for c, names in bench.galleries.items()}
    batch = cfg["batch_size"]
    def rank_with(name, images, queries=None):
        path = dest / name
        encoder = (QueryShards(bench, native_dir, path, batch, rank, world, False) if queries is None
                   else ComposerQueries(bench, queries, path, batch, rank, world))
        pools = {c: normalized_features(images[ix]) for c, ix in columns.items()}
        return query_rankings(bench, encoder, pools, path, batch, rank, world)
    native = rank_with("native_rankings", original)
    if rank == 0:
        published = [r for a, b in shards(len(bench.queries), batch)
                     for r in read_json(shard_file(formal / "rankings", a, b, "json"))]
        if native != published or summarize(bench.dataset, native)["metrics"] != read_json(formal / "metrics.json")["metrics"]:
            raise ValueError("Mismatch with the published official native rankings")
    synchronize()
    x = original[:, :2048]
    baseline = rank_with("task_rankings", x, task.cpu())
    data.gallery = (F.normalize(x.to(device), dim=1), data.gallery[1])
    frame = load_tensor(dest / "gallery.pt")
    if frame["projection"] != tokens.projection_sha256:
        raise ValueError("Train and val edit tokens use different projection coordinates")
    coords = locations(data.gallery, frame["pca"])
    ckpt = load_tensor(dest / "full_fit/head.pt")
    head = EditReadout(*ckpt["spec"]).to(device)
    head.load_state_dict(ckpt["weights"])
    head.eval()
    scales = read_json(dest / "calibration.json")
    qw, zw = scales["qwen"], scales["location"]
    if qw == 0 and zw == 0:
        result = rank_with("rankings", x, task.cpu())
    else:
        predictions = []
        for chunk in torch.arange(len(task), device=device).split(128):
            dq, dz = correction(head, task, tokens, data, coords, chunk)
            predictions.append(torch.cat((task[chunk] + qw * dq, zw * dz), dim=1).cpu())
        # Both gallery blocks have unit norm: cosine and the training dot product order coincide.
        images = torch.cat((data.gallery[0], coords), 1).cpu()
        result = rank_with("rankings", images, torch.cat(predictions))
    if rank == 0:
        if qw == 0 and zw == 0 and result != baseline:
            raise ValueError("Zero corrections changed the original task-instruction rankings")
        report = dict(protocol=PROTOCOL, scope=context["scope_sha256"], queries=len(result), native_parity=True,
                      native=summarize(bench.dataset, native)["metrics"], task_direct=summarize(bench.dataset, baseline)["metrics"],
                      metrics=summarize(bench.dataset, result)["metrics"], weights=dict(qwen=qw, location=zw),
                      versus_task=paired_cutoffs(bench.dataset, baseline, result),
                      versus_native=paired_cutoffs(bench.dataset, native, result))
        write_json(dest / "summary.json", report)
        print(args.dataset, report, flush=True)


def run(args, rank, world, device):
    dest = args.runs / "_checks/platonic_task_edit_head" / args.dataset
    if args.train_limit:
        dest = dest / f"first-{args.train_limit}"
    # A different sibling treatment is a different reading of the same supervision, so it is
    # written beside the published archive instead of over it.
    if args.siblings != "blocked":
        dest = dest.with_name(dest.name + f"-siblings-{args.siblings}")
    if args.tag:
        dest = dest.with_name(f"{dest.name}-{args.tag}")
    cfg = {}
    if rank == 0:
        cfg = {k: getattr(args, k) for k in ("dataset", "width", "hidden", "epochs", "lr", "global_batch",
                                             "temperature", "train_limit", "siblings")}
        cfg.update(source=digest_file(Path(__file__)), protocol=PROTOCOL, seed=42, native=digest_file(native_stage(args)/"adapter.pt"),
                   task={s: digest_file(p/"complete.json") for s, p in (("train", train_directory(args.runs, args.dataset)),
                                   ("val", cache_dir(args, "val")))},
                   inputs={s: [digest_file(p/"complete.json") for p in (token_path(args, s), dino_cache(args, s).parent)]
                           for s in ("train", "val")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        if not (dest / "full_fit/head.pt").is_file():
            training(args, dest, rank, world, device)
        synchronize()
        validate(args, dest, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--tag", default="", help="Suffix for a parallel run of the same recipe")
    parser.add_argument("--siblings", default="blocked", choices=("blocked", "negative"),
                        help="Whether the other targets of a reference are false negatives "
                             "or the candidates the same-reference metric ranks over")
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(split="val", clean_queries=False)
    args = parser.parse_args()
    if min(args.width, args.hidden, args.epochs, args.lr, args.global_batch, args.temperature) <= 0 or args.train_limit < 0:
        parser.error("Expected positive optimization parameters and a nonnegative training limit")
    with distributed() as setup:
        run(args, *setup)
