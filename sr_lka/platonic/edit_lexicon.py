"""Learn which edit phrases are likely for an ordered pair of frozen image representations."""

import argparse
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def phrases(caption):
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", caption.casefold())
    return sorted(set(words) | {a + " " + b for a, b in zip(words, words[1:])})


def learn_vocabulary(rows, minimum, limit):
    freq = Counter(term for row in rows for term in phrases(row.caption))
    terms = [term for term, n in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])) if n >= minimum][:limit]
    if not terms:
        raise ValueError("Training captions contain no term above the minimum frequency")
    idf = torch.tensor([math.log1p(len(rows) / freq[t]) for t in terms])
    return terms, idf


def encode_captions(rows, terms, idf, device):
    by_name = {word: i for i, word in enumerate(terms)}
    bags = [[by_name[t] for t in phrases(q.caption) if t in by_name] for q in rows]
    width = max(1, max(map(len, bags)))
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    for i, bag in enumerate(bags):
        if bag:
            ids[i, :len(bag)] = torch.tensor(bag)
            coeff = idf[bag]
            weights[i, :len(bag)] = coeff / coeff.sum()
    return ids.to(device), weights.to(device)


class EditLexicon(nn.Module):
    """Classify a term from a true pair against that same term drawn from corpus background."""

    def __init__(self, terms, width):
        super().__init__()
        self.qwen = nn.Linear(2048, width, bias=False)
        self.dino = nn.Linear(1024, width, bias=False)
        self.term = nn.Embedding(terms, 4 * width)
        self.bias = nn.Parameter(torch.zeros(terms))
        self.gate = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.term.weight, std=.01 / math.sqrt(width))
        self.width = width

    def image(self, qwen, dino):
        return math.sqrt(self.width) * torch.cat((F.normalize(self.qwen(qwen), dim=-1),
                                                 F.normalize(self.dino(dino), dim=-1)), dim=-1)

    def query(self, reference, ids, weights):
        delta, shared = (self.term(ids) * weights.unsqueeze(-1)).sum(1).chunk(2, dim=-1)
        # w_d*(candidate-ref) + w_s*(candidate*ref) is linear in the candidate.
        # Dropping the query-only baseline (bias - dot(w_d, ref)) preserves the ranking.
        return delta + shared * reference

    def word_loss(self, ref, target, ids, weights, background):
        # Paired contrastive density estimation with equal class priors. The optimal logit is
        # log P(term | ordered pair) - log P(term). Sum over the exact training noise distribution.
        # This matrix exists only for annotated training pairs, never gallery candidates.
        pair = torch.cat((target - ref, target * ref), dim=-1)
        logits = F.linear(pair, self.term.weight, self.bias)
        pos = (F.softplus(-logits.gather(1, ids)) * weights).sum(1)
        neg = F.softplus(logits) @ background
        return .5 * (pos + neg) * weights.sum(1).gt(0)


class RowObjective:
    """The language and ranking losses are both available per example before distributed reduction."""

    def __init__(self, ref):
        self.ref = ref

    def loss_from_scores(self, rows_loss, rows, temperature):
        return rows_loss.sum()


def train(args, folder, device, rank, world):
    native = load_native(args, "train")
    replay = native.replay
    dino = load_dino(args, "train", replay)
    selection = torch.randperm(len(replay.bench.queries), generator=torch.Generator().manual_seed(42))
    selection = selection[:args.limit or None].tolist()
    rows = [replay.bench.queries[i] for i in selection]
    terms, idf = learn_vocabulary(rows, args.min_df, args.vocab_size)
    term_ids, term_weights = encode_captions(rows, terms, idf, device)
    background = torch.zeros(len(terms), device=device)
    # Compute the corpus distribution deterministically on CPU outside the training loop.
    mass = torch.zeros(len(terms)).scatter_add_(0, term_ids.cpu().flatten(), term_weights.cpu().flatten())
    background.copy_(mass / mass.sum())
    basis = {k: v.to(device) for k, v in load_tensor(native_stage(args) / "adapter.pt")["weights"]["basis"].items()}
    mine = folder / "training_candidates.pt"
    if rank == 0 and not mine.exists():
        with torch.no_grad():
            q, _ = complete_query(native, basis)
            # Raw native retrieval pads the query with zero and all gallery vectors have norm sqrt(2).
            probe = replace(replay, queries=F.normalize(q, dim=1), images=native.base_gallery / math.sqrt(2))
            ids, fixed = candidate_lists(probe, args.hard, args.uniform)
            save_tensor(mine, dict(keys=[r.key for r in rows], ids=ids[selection].cpu(), fixed=fixed[selection].cpu()))
    synchronize()
    mined = load_tensor(mine)
    if mined["keys"] != [r.key for r in rows]:
        raise ValueError("Mined candidates and lexical training captions disagree")
    candidates, fixed = mined["ids"].to(device), mined["fixed"].to(device)
    refs = replay.refs[selection]
    if not torch.equal(candidates[:, 0], replay.objective.target[selection]):
        raise ValueError("Expected the annotated training target in candidate column zero")
    torch.manual_seed(42)
    head = EditLexicon(len(terms), args.width).to(device)
    def losses(idx):
        refs_i, choices = refs[idx], candidates[idx]
        ref = head.image(replay.images[refs_i], dino[refs_i])
        enc = head.image(replay.images[choices], dino[choices])
        tokens, weights = term_ids[idx], term_weights[idx]
        reverse = head.word_loss(ref, enc[:, 0], tokens, weights, background)
        key = head.query(ref, tokens, weights)
        extra = torch.einsum("bd,bcd->bc", key, enc)
        logits = fixed[idx] / args.temperature + head.gate.sigmoid() * extra
        ranking = F.cross_entropy(logits, torch.zeros_like(idx), reduction="none")
        return reverse + ranking
    history = fit_phase(head, losses, RowObjective(refs), args, folder, "view", rank, world)
    if rank == 0:
        plot_loss(history, folder / "loss.png")
        save_tensor(folder / "head.pt", dict(weights={k: v.cpu() for k, v in head.state_dict().items()},
                    terms=terms, idf=idf, background=background.cpu(), width=args.width, train_count=len(rows),
                    temperature=args.temperature, train_scope=scope_signature(replay.bench)))


@torch.inference_mode()
def validate(args, folder, device):
    ds = args.dataset
    bench = load_split(args.data_root, ds, "val")
    raw = args.runs / "../assets/qwen/native_queries" / ds
    run = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    official = read_json(run / "config.json")
    published = read_json(run / "metrics.json")
    raw_cfg = read_json(raw / "queries/config.json")
    if (published["scope_sha256"] != scope_signature(bench) or published["protocol"] != PROTOCOL or published["partial"]
            or published["queries"] != len(bench.queries) or raw_cfg["inputs"] != official["inputs"]
            or raw_cfg["adapter"] != digest_file(native_stage(args) / "adapter.pt")
            or raw_cfg["adapter"] != official["adapter_sha256"] or raw_cfg["base_model"] != official["base_model"]):
        raise ValueError("Raw validation scope or adapter differs from the published model")
    ck = load_tensor(folder / "head.pt")
    head = EditLexicon(len(ck["terms"]), ck["width"]).to(device).eval()
    head.load_state_dict(ck["weights"])
    ids, weights = encode_captions(bench.queries, ck["terms"], ck["idf"], device)
    names = list(bench.image_paths)
    position = {k: i for i, k in enumerate(names)}
    indices = {cat: {k: i for i, k in enumerate(keys)} for cat, keys in bench.galleries.items()}
    batch = official["batch_size"]
    hidden = load_tensor(shard_file(raw / "queries", 0, min(batch, len(bench.queries)), "pt"))["features"].size(1)
    native = official_gallery(bench, run.parent / "gallery_cache", official, hidden)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=names, images=native))
    images = head.image(F.normalize(native[:, :2048].to(device), dim=1), dino.to(device))
    refs = torch.tensor([position[q.reference] for q in bench.queries], device=device)
    query_keys = head.query(images[refs], ids, weights)
    tables = {}
    for cat, keys in bench.galleries.items():
        ix = [position[k] for k in keys]
        tables[cat] = normalized_features(native[ix]), images[ix]
    coeff = float(head.gate.sigmoid()) * ck["temperature"]
    baseline, corrected, official_rows = [], [], []
    for a, b in tqdm(shards(len(bench.queries), batch), desc="Rank validation by image-pair edit evidence"):
        path = shard_file(folder / "ranks", a, b, "json")
        rows = bench.queries[a:b]
        if not path.exists():
            part = load_tensor(shard_file(raw / "queries", a, b, "pt"))
            if part["ids"] != [q.key for q in rows] or part["features"].shape != (len(rows), hidden):
                raise ValueError(f"Wrong raw query identities at {a}")
            vec = normalized_features(part["features"])
            old, new = [None] * len(rows), [None] * len(rows)
            for cat in dict.fromkeys(q.category for q in rows):
                which = [i for i, q in enumerate(rows) if q.category == cat]
                gallery, visual = tables[cat]
                s = vec[which] @ gallery.T
                adjustment = (query_keys[[a+i for i in which]] @ visual.T).cpu().numpy()
                for j, i in enumerate(which):
                    old[i] = rank_query(rows[i], bench.galleries[cat], s[j], indices[cat])
                    new[i] = rank_query(rows[i], bench.galleries[cat], s[j] + coeff * adjustment[j], indices[cat])
            write_json(path, dict(native=old, lexical=new))
        part = read_json(path)
        saved = read_json(shard_file(run / "rankings", a, b, "json"))
        if any([r["key"] for r in data] != [q.key for q in rows] for data in (part["native"], part["lexical"], saved)):
            raise ValueError(f"Ranking IDs differ from the benchmark at {a}")
        baseline.extend(part["native"])
        corrected.extend(part["lexical"])
        official_rows.extend(saved)
    mismatches = [dict(official=x, recomputed=y) for x, y in zip(official_rows, baseline, strict=True) if x != y]
    write_json(folder / "parity_differences.json", mismatches)
    result = dict(protocol=PROTOCOL, official=published["metrics"], native=summarize(ds, baseline),
                  edit_lexicon=summarize(ds, corrected), paired=effects(bench, corrected, baseline),
                  cutoffs=paired_cutoffs(ds, baseline, corrected), parity_mismatches=len(mismatches),
                  unseen_queries=int(weights.sum(1).eq(0).sum()), vocabulary=len(ck["terms"]),
                  coefficient=coeff, train_queries=ck["train_count"])
    write_json(folder / "summary.json", result)
    print(result, flush=True)


def run(args, rank, world, device):
    folder = args.runs / "_checks/platonic_edit_lexicon" / args.dataset
    if args.limit:
        folder = folder / f"train-{args.limit}"
    config = {}
    if rank == 0:
        config = {k: getattr(args, k) for k in ("dataset", "epochs", "width", "vocab_size", "min_df", "hard",
                                                 "uniform", "global_batch", "temperature", "lr", "limit")}
        config.update(seed=42, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                      adapter=digest_file(native_stage(args) / "adapter.pt"),
                      dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")},
                      raw_queries=digest_file(args.runs / "../assets/qwen/native_queries" / args.dataset / "queries/config.json"),
                      official=digest_file(native_stage(args).parents[1] / "eval/sr_lka/val/all/metrics.json"))
    with stage_directory(folder, config, args.clean, rank):
        if not (folder / "head.pt").exists():
            train(args, folder, device, rank, world)
        synchronize()
        if rank == 0:
            if not (folder / "summary.json").exists():
                validate(args, folder, device)
            else:
                print(read_json(folder / "summary.json"), flush=True)


if __name__ == "__main__":
    # Ordered image-pair to language supervision: Park et al., Robust Change Captioning, ICCV 2019.
    # https://openaccess.thecvf.com/content_ICCV_2019/html/Park_Robust_Change_Captioning_ICCV_2019_paper.html
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--width", type=int, default=64, help="Learned image coordinates per frozen backbone.")
    parser.add_argument("--min-df", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--hard", type=int, default=16)
    parser.add_argument("--uniform", type=int, default=16)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--limit", type=int, default=0, help="Seeded number of training queries; validation stays complete.")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.epochs, args.width, args.min_df, args.vocab_size, args.hard, args.uniform, args.global_batch,
            args.temperature, args.lr) <= 0 or args.limit < 0):
        parser.error("Expected positive training settings and a nonnegative query limit")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
