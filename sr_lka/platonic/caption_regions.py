"""Ground concepts from training image captions in frozen DINO regions for composed retrieval."""

import argparse
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor

from data import load_split
from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import (digest_file, distributed, inputs_signature, read_json, save_tensor, stage_directory,
                     synchronize, write_json)
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.caption_targets import DQU_REVISION, training_captions
from sr_lka.platonic.edit_assignment import encode
from sr_lka.platonic.edit_lexicon import phrases
from sr_lka.platonic.local_assignment import LocalQueryShards, patch_index, word_features
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import load_dino, load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


STOP = frozenset("""a an the and or is are was were be been being has have had to on in of at
for from as it its that this there they their them but than into by her his he she""".split())


def concepts(text):
    return {p for p in phrases(text) if not STOP.intersection(p.split())}


def inventory(bench, selected, args):
    rows = [bench.queries[i] for i in selected]
    # Read both ends from the same four published train files, by original image ID.
    endpoints = rows + [replace(q, target=q.reference) for q in rows]
    raw, files = training_captions(args.dqu_root, replace(bench, queries=endpoints))
    bags = {name: set.union(*(concepts(s) for s in captions)) for name, captions in raw.items()}
    edits = [concepts(q.caption) for q in rows]
    frequency = Counter(t for bag in bags.values() for t in bag)
    changed = Counter(t for q, edit in zip(rows, edits) for t in edit & (bags[q.target] ^ bags[q.reference]))
    # The vocabulary favors verifiable edits, while filtering boilerplate shared across images.
    available = [p for p in changed if frequency[p] >= args.min_images and frequency[p] < .75 * len(bags)]
    terms = sorted(available, key=lambda p: (-changed[p] * math.log1p(len(bags) / frequency[p]), p))[:args.vocab]
    if not terms:
        raise ValueError("No recurring caption concept overlaps an edit; increase --train-limit")
    active = set(terms)
    eligible = [i for i, (q, e) in enumerate(zip(rows, edits)) if active & e & (bags[q.target] ^ bags[q.reference])]
    # 'selected' is already a fixed seed-42 random permutation.
    pilot = eligible[:args.teacher_pairs]
    names = list(dict.fromkeys(n for i in pilot for n in (rows[i].reference, rows[i].target)))
    return rows, terms, bags, names, files


def incidence(bags, terms, device):
    lookup = {t: i for i, t in enumerate(terms)}
    out = torch.zeros(len(bags), len(terms), dtype=torch.bool)
    for i, bag in enumerate(bags):
        out[i, [lookup[t] for t in bag if t in lookup]] = True
    return out.to(device)


def quadrants(path, processor):
    # Run the exact DINO spatial transform before splitting; different input aspect ratios stay registered.
    with Image.open(path) as im:
        grid = processor(images=im.convert("RGB"), do_normalize=False, do_rescale=False,
                         return_tensors="pt").pixel_values[0]
    if grid.shape != (3, 224, 224) or grid.min() < 0 or grid.max() > 255:
        raise ValueError(f"Expected DINO's unnormalized 224x224 image at {path}")
    view = grid.to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return [Image.fromarray(view[y:y+112, x:x+112]) for y in (0, 112) for x in (0, 112)]


@torch.inference_mode()
def cache_teacher(args, dest, bench, names, terms, rank, world):
    # Qwen's official embedding wrapper accepts PIL RGB images and plain text in the same space.
    model = None
    processor = None
    for kind, items, size in (("phrases", terms, 64), ("crops", names, args.crop_batch)):
        for a, b in tqdm(shards(len(items), size, rank, world), desc=f"Training teacher {kind}", disable=rank != 0):
            path = shard_file(dest / kind, a, b, "pt")
            if path.exists():
                continue
            if model is None:
                cls = runpy.run_path(str(args.model_path / "scripts/qwen3_vl_embedding.py"))["Qwen3VLEmbedder"]
                model = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
            if kind == "phrases":
                inputs = [{"text": p} for p in items[a:b]]
            else:
                if processor is None:
                    processor = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True, use_fast=True)
                inputs = [{"image": crop} for n in items[a:b] for crop in quadrants(bench.image_paths[n], processor)]
            x = F.normalize(model.process(inputs, normalize=True).float(), dim=-1).cpu()
            save_tensor(path, dict(ids=items[a:b], unit=x.reshape(b-a, -1, 2048)))
    synchronize()


def read_teacher(dest, items, size, views):
    vectors = []
    for a, b in shards(len(items), size):
        path = shard_file(dest, a, b, "pt")
        data = load_tensor(path)
        x = data["unit"]
        if (data["ids"] != items[a:b] or x.shape != (b-a, views, 2048)
                or not (x.norm(dim=-1) - 1).abs().lt(2e-5).all()):
            raise ValueError(f"Wrong teacher cache at {path}")
        vectors.append(x)
    return torch.cat(vectors)


def quad_mean(x):
    return x.reshape(-1, 2, 7, 2, 7, x.size(-1)).mean((2, 4)).flatten(1, 2)


@torch.no_grad()
def ground(table, order, names, tags, teacher_names, teacher_scores, device):
    pos = {n: i for i, n in enumerate(names)}
    selected = torch.tensor([pos[n] for n in teacher_names])
    x = torch.cat([quad_mean(table[order[ids]].to(device).float()) for ids in selected.split(96)])
    y = teacher_scores.to(device)
    # Within-image contrasts teach location even if the whole-image category explains most caption variance.
    center = x.mean((0, 1))
    x = torch.cat(((x - center).flatten(0, 1), (x - x.mean(1, keepdim=True)).flatten(0, 1)))
    y = torch.cat(((y - y.mean((0, 1))).flatten(0, 1), (y - y.mean(1, keepdim=True)).flatten(0, 1)))
    gram = x.T @ x
    gram.diagonal().add_(.2 * gram.diagonal().mean())
    prior = F.normalize(torch.linalg.solve(gram, x.T @ y), dim=0)
    # Multiple-instance grounding: only explicitly named concepts contribute a localized positive
    # prototype. Caption omissions never contribute negative visual labels. Align2Ground, ICCV 2019.
    sums = torch.zeros_like(prior.T)
    counts = torch.zeros(prior.size(1), device=device)
    for ix in tqdm(torch.arange(len(names)).split(96), desc="Ground caption positives in native patches"):
        img, term = tags[ix.to(device)].nonzero(as_tuple=True)
        if not len(img):
            continue
        patches = table[order[ix]].to(device).float()
        scores = (patches @ prior).transpose(1, 2)[img, term]
        top = scores.topk(12, dim=1).indices
        support = patches[img[:, None], top].mean(1) - patches.mean(1)[img]
        sums.index_add_(0, term, support)
        counts.index_add_(0, term, torch.ones_like(term, dtype=torch.float))
    gain = .5 * counts / (counts + 32.)
    axes = F.normalize(prior + F.normalize(sums.T, dim=0) * gain, dim=0)
    return {"axes": axes.cpu(), "teacher_prior": prior.cpu(), "positive_counts": counts.cpu()}


def raw_evidence(table, order, frame, device):
    axes = frame["axes"].to(device)
    parts = []
    for ix in tqdm(order.split(96), desc="Index per-concept patch evidence"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = table[ix].to(device) @ axes
        parts.append(scores.topk(12, dim=1).values.float().mean(1).cpu())
    return torch.cat(parts)


def bounded_evidence(raw, frame):
    return ((raw - frame["mean"]) / (2 * frame["std"])).tanh()


class ConceptQuery(nn.Module):
    def __init__(self, dim, terms):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 2 * terms))
        self.ref_gain = nn.Parameter(torch.tensor(0.))
        self.strength = nn.Parameter(torch.tensor(-1.1))

    def forward(self, words, mentions, ref):
        plus, minus = self.net(words).chunk(2, 1)
        bias = 2 * mentions.float()
        # A visible concept in the reference helps resolve sign; the edit remains available to both channels.
        prior = self.ref_gain.tanh() * ref
        logits = torch.cat((plus + bias - prior, minus + bias + prior), 1)
        want, avoid = logits.softmax(1).chunk(2, 1)
        return .35 * self.strength.sigmoid() * (want - avoid), logits


class ConceptObjective:
    def __init__(self, gallery, selected, targets):
        self.gallery, self.selected, self.targets = gallery, selected, targets
        self.ref = gallery.ref[selected]

    def loss_from_scores(self, state, ids, temperature):
        scores, language = state
        retrieval = self.gallery.loss_from_scores(scores, self.selected[ids], temperature)
        # This distribution models edit salience and direction, never binary visual absence.
        aux = -(self.targets[ids] * language.log_softmax(1)).sum()
        return retrieval + .35 * aux


def training_targets(tags, mentors, selected, gallery, mentions, teacher_ids, crop_scores):
    ref, target = gallery.ref[selected], gallery.target[selected]
    delta = mentors[target] - mentors[ref]
    by_image = torch.full((len(tags),), -1, dtype=torch.long, device=tags.device)
    by_image[teacher_ids] = torch.arange(len(teacher_ids), device=tags.device)
    direct = (by_image[target] >= 0) & (by_image[ref] >= 0)
    # Prefer independent teacher evidence where both endpoint crops were actually encoded.
    witness = crop_scores.to(tags.device).amax(1)
    scale = witness.std(0).clamp_min(.015)
    delta[direct] = ((witness[by_image[target[direct]]] - witness[by_image[ref[direct]]]) / scale).tanh()
    def supported(a, b, change):
        return (mentions & tags[a] & ~tags[b]).float() * (change - .1).clamp_min(0)
    weight = torch.cat((supported(target, ref, delta), supported(ref, target, -delta)), 1)
    sums = weight.sum(1, keepdim=True)
    return weight / sums.clamp_min(1e-9), {"direct_teacher_pairs": int(direct.sum()),
             "eligible_queries": int((sums > 0).sum()), "direct_eligible": int(((sums[:, 0] > 0) & direct).sum()),
             "target_side": int(weight[:, :tags.size(1)].sum(1).gt(0).sum()),
             "reference_side": int(weight[:, tags.size(1):].sum(1).gt(0).sum())}


def train(args, dest, patch_root, selected, rows, terms, bags, teacher_names, parent, scale, rank, world, device):
    native = load_native(args, "train")
    replay = native.replay
    if [replay.bench.queries[i].key for i in selected] != [q.key for q in rows]:
        raise ValueError("Training feature and caption triples disagree")
    names = replay.names
    pos = {n: i for i, n in enumerate(names)}
    if bags.keys() - pos.keys():
        raise ValueError("A captioned training endpoint is missing from the DINO index")
    tags = incidence([bags.get(n, ()) for n in names], terms, device)
    teacher_ids = torch.tensor([pos[n] for n in teacher_names], device=device)
    phrase = read_teacher(dest / "phrases", terms, 64, 1)[:, 0]
    crops = read_teacher(dest / "crops", teacher_names, args.crop_batch, 4)
    teacher_scores = (crops.to(device) @ phrase.to(device).T).cpu()
    frame_path, index_path = dest / "grounder.pt", dest / "training_index.pt"
    if rank == 0 and not (frame_path.exists() and index_path.exists()):
        table, order, basis = patch_index(patch_root, "train", names)
        frame = ground(table, order, names, tags, teacher_names, teacher_scores, device)
        raw = raw_evidence(table, order, frame, device)
        # In a limited run, calibration statistics also use only supervised training endpoints.
        subset = raw[[pos[n] for n in sorted(bags)]]
        frame.update(mean=subset.mean(0), std=subset.std(0).clamp_min(.015), patch_basis=basis, terms=terms)
        save_tensor(frame_path, frame)
        save_tensor(index_path, dict(ids=names, bounded=bounded_evidence(raw, frame)))
    synchronize()
    frame = load_tensor(frame_path)
    index = load_tensor(index_path)
    if frame["terms"] != terms or index["ids"] != names:
        raise ValueError("Mismatched grounded concepts or training images")
    visual = index["bounded"].to(device)
    selected = torch.tensor(selected, device=device)
    mentions = incidence([concepts(q.caption) for q in rows], terms, device)
    labels, coverage = training_targets(tags, visual, selected, replay.objective, mentions, teacher_ids, teacher_scores)
    if not coverage["direct_eligible"]:
        raise ValueError("No direct crop-verified changes; inspect the training teacher")
    words = word_features(native, parent)
    qparent, gparent = encode(native, load_dino(args, "train", replay), parent)
    qparent = qparent * scale.to(device)
    torch.manual_seed(42)
    model = ConceptQuery(words.size(1), len(terms)).to(device)
    objective = ConceptObjective(replay.objective, selected, labels)

    def scores(ids):
        ix = selected[ids]
        add, logits = model(words[ix], mentions[ids], visual[replay.refs[ix]])
        return native.scores(ix) + qparent[ix] @ gparent.T + add @ visual.T, logits

    history = fit_phase(model, scores, objective, args, dest, "global", rank, world)
    if rank == 0:
        write_json(dest / "training.json", dict(coverage, train_queries=len(rows), teacher_images=len(teacher_names),
                   concepts=len(terms), strength=float(.35 * model.strength.sigmoid()), history=history))
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", {"weights": {k: v.cpu() for k, v in model.state_dict().items()},
                    "word_dim": words.size(1), "terms": terms})


@torch.inference_mode()
def validate(args, dest, patch_root, parent_dir, deployed, axes, rank, world, device):
    val = load_native(args, "val")
    bench, names = val.replay.bench, list(val.replay.bench.image_paths)
    formal = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    configuration, official = read_json(deployed / "config.json"), read_json(formal / "config.json")
    if (configuration["protocol"] != PROTOCOL or configuration["scope"] != scope_signature(bench)
            or configuration["official"] != digest_file(formal / "config.json")
            or configuration["head"] != digest_file(parent_dir / "head.pt")
            or configuration["axes"] != digest_file(parent_dir / "axes.pt")
            or configuration["query_source"] != "cached pooled edits" or names != val.replay.names):
        raise ValueError("Original edit-assignment protocol, image order or weights differ")
    width = axes["image_pca"][0][0].numel()
    model_args = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
    gallery = official_gallery(bench, formal.parent / "gallery_cache", official, width + model_args["rank"] + 1)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=names, images=gallery))
    coords = assignment_coordinates((F.normalize(gallery[:, :width], dim=1), dino), axes, "image", device)
    gallery = torch.cat((gallery, coords.cpu()), 1)
    frame, head = load_tensor(dest / "grounder.pt"), load_tensor(dest / "head.pt")
    if frame["terms"] != head["terms"]:
        raise ValueError("Query head and visual grounder use different concept vocabularies")
    cache = dest / "validation_index.pt"
    if rank == 0 and not cache.is_file():
        table, order, basis = patch_index(patch_root, "val", names)
        if basis != frame["patch_basis"]:
            raise ValueError("Train and validation native patches use different PCA coordinates")
        raw = raw_evidence(table, order, frame, device)
        save_tensor(cache, dict(ids=names, bounded=bounded_evidence(raw, frame)))
    synchronize()
    record = load_tensor(cache)
    if record["ids"] != names:
        raise ValueError("Validation image identities differ from the formal index")
    visual = record["bounded"].to(device)
    terms = head["terms"]
    model = ConceptQuery(head["word_dim"], len(terms)).to(device).eval()
    model.load_state_dict(head["weights"])
    edit = incidence([concepts(q.caption) for q in bench.queries], terms, device)
    add, _ = model(word_features(val, axes), edit, visual[val.replay.refs])
    # Equal-norm gallery augmentation exactly preserves the training inner product under official cosine.
    local = visual.cpu() / math.sqrt(len(terms))
    pad = (1 - local.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
    local = torch.cat((local, pad), 1)
    if not (local.norm(dim=1) - 1).abs().lt(2e-5).all():
        raise ValueError("Local index must contribute a constant norm to each gallery vector")
    extra = F.pad(add.cpu() * math.sqrt(len(terms)), (0, 1))
    pos = {v: i for i, v in enumerate(names)}
    cols = {c: [pos[n] for n in group] for c, group in bench.galleries.items()}
    files, batch = deployed / "query_features", official["batch_size"]
    def rank_with(matrix, encoder, folder):
        return query_rankings(bench, encoder, {c: normalized_features(matrix[ix]) for c, ix in cols.items()},
                              folder, batch, rank, world)
    previous, current = dest / "parent_rankings", dest / "rankings"
    old = rank_with(gallery, QueryShards(bench, files, previous, batch, rank, world, True), previous)
    if rank == 0:
        archive = [r for a, b in shards(len(bench.queries), batch)
                   for r in read_json(shard_file(deployed / "rankings", a, b, "json"))]
        if old != archive:
            raise ValueError("Formal parent rankings differ from the original published queries")
    synchronize()
    result = rank_with(torch.cat((gallery, local), 1),
                       LocalQueryShards(bench, files, current, batch, rank, world, extra), current)
    if rank == 0:
        summary = dict(protocol=PROTOCOL, scope=configuration["scope"], queries=len(result), parent_parity=True,
                       parent=summarize(args.dataset, old)["metrics"], metrics=summarize(args.dataset, result)["metrics"],
                       paired=effects(bench, result, old), cutoffs=paired_cutoffs(args.dataset, old, result))
        write_json(dest / "summary.json", summary)
        print(args.dataset, summary, flush=True)


def run(args, rank, world, device):
    checks = args.runs / "_checks"
    dest = checks / "platonic_caption_regions" / args.dataset
    if args.train_limit:
        dest = dest / f"train-{args.train_limit}"
    parent = checks / "platonic_edit_assignment" / args.dataset
    deployed = args.runs / args.dataset / "sr_lka_edit_assignment_cached/eval/sr_lka/val/all"
    patches = checks / "platonic_native_patches" / args.dataset
    bench = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    if args.train_limit > len(bench.queries):
        raise ValueError("Requested more training triples than exist")
    selected = torch.randperm(len(bench.queries), generator=torch.Generator().manual_seed(42))[:args.train_limit or None].tolist()
    rows, terms, bags, names, files = inventory(bench, selected, args)
    cfg = {}
    if rank == 0:
        cache_cfg = read_json(patches / "train/config.json")
        dino_processor = "preprocessor_config.json"
        if (cache_cfg["inputs"] != inputs_signature(args, bench) or cache_cfg["model"][dino_processor]
                != digest_file(args.dino_model / dino_processor)):
            raise ValueError("Teacher geometry or training pixels disagree with native DINO patches")
        cfg = {k: v for k, v in vars(args).items() if k in ("dataset", "epochs", "lr", "global_batch", "temperature",
               "train_limit", "min_images", "vocab", "teacher_pairs", "crop_batch")}
        cfg.update(seed=42, source=digest_file(Path(__file__)), protocol=PROTOCOL, dqu_revision=DQU_REVISION,
                   caption_files=files, scope=scope_signature(bench), dino_processor=cache_cfg["model"][dino_processor],
                   qwen_model=read_json(native_stage(args) / "config.json")["base_model"],
                   wrapper=digest_file(args.model_path / "scripts/qwen3_vl_embedding.py"),
                   parent_eval=digest_file(deployed / "complete.json"), parent_head=digest_file(parent / "head.pt"),
                   parent_axes=digest_file(parent / "axes.pt"),
                   patches={s: digest_file(patches / s / "complete.json") for s in ("train", "val")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(args.dataset, read_json(dest / "summary.json")["metrics"], flush=True)
            return
        axes = load_tensor(parent / "axes.pt")
        if not (dest / "head.pt").is_file():
            cache_teacher(args, dest, bench, names, terms, rank, world)
            scales = .32 * load_tensor(parent / "head.pt")["scales"]["log_scales"].sigmoid()
            train(args, dest, patches, selected, rows, terms, bags, names, axes, scales, rank, world, device)
        synchronize()
        validate(args, dest, patches, parent, deployed, axes, rank, world, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--dqu-root", type=Path, default=Path("../CIR_data/auxiliary/dqu_train_image_captions"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    cli.add_argument("--train-limit", type=int, default=0, help="Seeded subset of training triples; 0 uses all")
    cli.add_argument("--teacher-pairs", type=int, default=1024, help="Eligible training triples for region teachers")
    cli.add_argument("--crop-batch", type=int, default=8, help="Training images per batch; four crops per image")
    cli.add_argument("--min-images", type=int, default=5)
    cli.add_argument("--vocab", type=int, default=384)
    cli.add_argument("--global-batch", type=int, default=128)
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--lr", type=float, default=.001)
    cli.add_argument("--temperature", type=float, default=.05)
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if (args.train_limit < 0 or min(args.teacher_pairs, args.crop_batch, args.min_images, args.vocab,
            args.global_batch, args.epochs) < 1 or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature))):
        cli.error("Expected a nonnegative training limit and positive crop, vocabulary and optimization settings")
    with distributed() as runtime:
        run(args, *runtime)
