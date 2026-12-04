"""Learn to match individual edit tokens to offline DINO regions on top of frozen SR-LKA."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, inputs_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import _validation, score_replay
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import _legacy, load_tensor
from sr_lka.platonic.local_match import SampledObjective
from sr_lka.platonic.native_patches import load_native_patches
from sr_lka.platonic.transfer import load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


class PatchComposer(nn.Module):
    """Compress native patches independently of the query, then read them with each edit token."""

    def __init__(self, visual_dim, width, slots):
        super().__init__()
        self.anchors = nn.Parameter(torch.randn(slots, visual_dim))
        self.visual = nn.Linear(visual_dim, width, bias=False)
        self.early = nn.Linear(2048, width, bias=False)
        self.late = nn.Linear(2048, width, bias=False)
        self.layer_mix = nn.Parameter(torch.zeros(()))
        self.compose = nn.Linear(2 * width, width, bias=False)
        nn.init.zeros_(self.compose.weight)
        self.word_weight = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.word_weight.weight)

    def regions(self, patches):
        # Every learned anchor pools all 196 native positions. Project after pooling to keep indexing cheap.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            affinity = F.normalize(self.anchors, dim=-1) @ patches.transpose(-2, -1)
            weights = (affinity.float() / .08).softmax(-1).to(torch.bfloat16)
            pooled = weights @ patches
            projected = self.visual(pooled)
        return F.normalize(projected.float(), dim=-1)

    def words(self, features, rows, reference):
        late, early, valid = features.batch(rows)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.early(F.normalize(early.float(), dim=-1))
            b = self.late(F.normalize(late.float(), dim=-1))
        token = F.normalize(torch.lerp(a.float(), b.float(), self.layer_mix.sigmoid()), dim=-1)
        source = ((token @ reference.transpose(1, 2)) / .12).softmax(-1) @ reference
        # The reference changes the direction in which the candidate will be examined for this word.
        correction = self.compose(torch.cat((source, math.sqrt(token.size(-1)) * source * token), -1))
        token = F.normalize(token + correction, dim=-1)
        salience = self.word_weight(token).squeeze(-1) * math.sqrt(token.size(-1))
        salience = salience.masked_fill(~valid, torch.finfo(salience.dtype).min).softmax(-1)
        return token, salience * valid

    def match(self, tokens, weights, gallery, *, paired):
        # Training has a different list per query; validation scans the full gallery with the same scorer.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if paired:
                scores = torch.einsum("btd,bcsd->btcs", tokens, gallery)
            else:
                scores = torch.einsum("btd,csd->btcs", tokens, gallery)
        scores = scores.float()
        evidence = .08 * (torch.logsumexp(scores / .08, -1) - math.log(gallery.size(-2)))
        return (weights[:, :, None] * evidence).sum(1)


def inputs(args, split):
    native = load_native(args, split)
    replay = native.replay
    main = args.runs / args.dataset / "main"
    cfg = read_json(main.parent / "sr_lka_tokens/train/sr_lka/config.json")
    if split == "train":
        feats = _legacy(main / "cache", replay.bench, replay.names, cfg["inputs"], cfg["base_model"], 0)
        if feats is None:
            raise FileNotFoundError(f"Missing frozen edit-token cache under {main}")
    else:
        names, feats = _validation(main, replay.bench, cfg["base_model"])
        if names != replay.names:
            raise ValueError("Image order differs between the token cache and the scorer")
    directory = args.patch_root / args.dataset / split
    manifest = read_json(directory / "config.json")
    if (manifest["dataset"] != args.dataset or manifest["split"] != split or manifest["limit_images"]
            or manifest["inputs"] != inputs_signature(args, replay.bench) or manifest["rows"] != len(replay.names)):
        raise ValueError(f"DINO and Qwen caches use different image or annotation inputs in {directory}")
    patches, basis = load_native_patches(directory, replay.names, device=replay.images.device)
    if patches.shape != (len(replay.names), 196, 192):
        raise ValueError(f"Expected native 14-by-14 patches in training PCA coordinates, got {patches.shape}")
    return native, feats.on(replay.images.device), patches, basis


def train(args, dest, rank, world):
    native, features, patches, basis = inputs(args, "train")
    replay = native.replay
    query = torch.cat((native.base_query, native.location), 1)
    image = torch.cat((native.base_gallery, native.coords), 1)
    if args.train_limit:
        query = query[:args.train_limit]
    candidates, fixed = candidate_lists(replace(replay, queries=query, images=image), args.hard, args.uniform)
    torch.manual_seed(42)
    model = PatchComposer(patches.size(-1), args.width, args.slots).to(patches.device)

    def scores(ids):
        group = torch.cat((replay.refs[ids, None], candidates[ids]), 1)
        unique, inverse = torch.unique(group, return_inverse=True)
        regions = model.regions(patches[unique])[inverse]
        tokens, weights = model.words(features, ids, regions[:, 0])
        return fixed[ids] + args.weight * model.match(tokens, weights, regions[:, 1:], paired=True)

    history = fit_phase(model, scores, SampledObjective(replay.refs[:len(query)]), args, dest, "global",
                        rank, world)
    if rank == 0:
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", dict(weights={k: v.cpu() for k, v in model.state_dict().items()},
                                           basis=basis, count=len(query)))


@torch.no_grad()
def evaluate(args, dest):
    native, features, patches, basis = inputs(args, "val")
    replay = native.replay
    ckpt = load_tensor(dest / "head.pt")
    if ckpt["basis"] != basis:
        raise ValueError("Training and validation DINO patches use different fitted coordinates")
    published = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    official = read_json(published / "metrics.json")
    if (official["protocol"] != PROTOCOL or official["partial"] or official["queries"] != len(replay.refs)
            or official["scope_sha256"] != scope_signature(replay.bench)):
        raise ValueError("Validation gallery or annotation scope differs from the published protocol")
    base_ranks = [row for path in sorted((published / "rankings").glob("*.json")) for row in read_json(path)]
    if ([(r["key"], r["category"]) for r in base_ranks] != [(q.key, q.category) for q in replay.bench.queries]
            or summarize(args.dataset, base_ranks)["metrics"] != official["metrics"]):
        raise ValueError("Published baseline ranks disagree with the validation queries or recorded metrics")
    model = PatchComposer(patches.size(-1), args.width, args.slots).to(patches.device).eval()
    model.load_state_dict(ckpt["weights"])
    index = torch.cat([model.regions(batch) for batch in tqdm(patches.split(256), desc="Index validation regions")])
    del patches
    def scores(ids):
        token, weight = model.words(features, ids, index[replay.refs[ids]])
        total = native.scores(ids)
        for start in range(0, len(index), args.gallery_chunk):
            stop = min(start + args.gallery_chunk, len(index))
            delta = model.match(token, weight, index[start:stop], paired=False)
            total[:, start:stop] += args.weight * delta
        return total

    ranks = []
    result = score_replay(replay, scores, batch_size=args.eval_batch, records=ranks)
    result.update(versus_native=effects(replay.bench, ranks, base_ranks),
                  changes=paired_cutoffs(args.dataset, base_ranks, ranks))
    write_json(dest / "ranks_word_region.json", ranks)
    write_json(dest / "summary.json", dict(native={"metrics": official["metrics"]}, word_region=result,
               train_queries=ckpt["count"], patch_basis=basis, validation_scope=official["scope_sha256"],
               trainable=sum(p.numel() for p in model.parameters())))
    print(args.dataset, result["metrics"], result["versus_native"], flush=True)


def run(args, rank, world):
    if args.patch_root is None:
        args.patch_root = args.runs / "_checks/platonic_native_patches"
    dest = args.runs / "_checks/platonic_patch_composer" / args.run / args.dataset
    if args.train_limit:
        dest = dest / f"first-{args.train_limit}"
    config = {}
    if rank == 0:
        config = {k: v for k, v in vars(args).items() if k not in {"runs", "patch_root", "model_path", "data_root", "clean"}}
        config.update(seed=42, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                      adapter=digest_file(native_stage(args) / "adapter.pt"),
                      patches={s: {file: digest_file(args.patch_root / args.dataset / s / file)
                                   for file in ("config.json", "complete.json")} for s in ("train", "val")})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").exists():
            return
        if not (dest / "head.pt").exists():
            train(args, dest, rank, world)
        synchronize()
        if rank == 0:
            evaluate(args, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--run", default="native_tokens")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--slots", type=int, default=6)
    parser.add_argument("--hard", type=int, default=16)
    parser.add_argument("--uniform", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--global-batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--weight", type=float, default=.35)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--gallery-chunk", type=int, default=256)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.train_limit < 0 or args.slots < 2 or min(args.width, args.hard, args.uniform, args.epochs,
            args.global_batch, args.eval_batch, args.gallery_chunk) < 1 or
            not all(math.isfinite(x) and x > 0 for x in (args.weight, args.lr, args.temperature)) or
            args.run in ("", ".", "..") or Path(args.run).name != args.run):
        parser.error("Invalid experiment name, retrieval dimensions or training settings")
    with distributed() as (rank, world, _):
        run(args, rank, world)
