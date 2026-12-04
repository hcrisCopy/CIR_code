"""Train-only test of named contextual edit tokens as visual word detectors.

LatentLens uses text-only contextual references. Its revised Fig. 5 standardizes each modality
on held-out inputs to suppress hub neighbors (https://arxiv.org/html/2602.00462v6#S4.F5).
Here each reference is a *real image-conditioned edit token*, tagged with the literal
word and sampled from other training images. No centroids or learned classifier.
The two-image association test does not equate caption omission with visual absence.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.caption_regions import STOP
from sr_lka.platonic.caption_targets import DQU_REVISION, training_captions
from sr_lka.platonic.prompt_agreement import selection


CONTEXTS, PILOT, MIN_SUPPORT = 8, 64, 24
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
NEGATED = re.compile(r"\b(?:no|not|without|never|neither|nor)\b|n't\b", re.I)
FUNCTION_WORDS = STOP | frozenset(
    "with without not no same similar different more less also both instead much very looks looking "
    "image images photo photograph picture pictured shows showing please should would make".split())


def words(text):
    return [m for m in WORD.finditer(text) if len(m.group()) > 1 and m.group().lower() not in FUNCTION_WORDS]


def mentioned(captions):
    # A negated clause cannot provide a positive witness. Missing words stay unknown.
    return {m.group().lower() for text in captions for clause in re.split(r"[.;!?]", text)
            if not NEGATED.search(clause) for m in words(clause)}


def make_lexicon(bench, tokenizer, offsets, show_progress):
    """Index the last BPE of each complete word; it has seen all earlier subwords."""
    lexicon = []
    for a, b in tqdm(shards(len(bench.queries), 512), desc="Align named words to cached native edit tokens",
                     disable=not show_progress):
        texts = [q.caption for q in bench.queries[a:b]]
        encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        with_boundaries = tokenizer(["<|vision_end|>" + t + "<|im_end|>" for t in texts], add_special_tokens=False)
        left, right = tokenizer.convert_tokens_to_ids(["<|vision_end|>", "<|im_end|>"])
        for i, (text, spans, ids, framed) in enumerate(zip(texts, encoded["offset_mapping"], encoded["input_ids"],
                                                          with_boundaries["input_ids"], strict=True), a):
            if framed != [left, *ids, right] or len(spans) != int(offsets[i + 1] - offsets[i]):
                raise ValueError(f"Edit-token alignment differs for {bench.queries[i].key}")
            named = {}
            for m in words(text):
                parts = [(j, lo, hi) for j, (lo, hi) in enumerate(spans) if lo < m.end() and hi > m.start()]
                if not parts or parts[0][1] > m.start() or parts[-1][2] < m.end():
                    continue
                if text[parts[0][1]:m.start()].strip() or text[m.end():parts[-1][2]].strip():
                    continue
                named.setdefault(m.group().lower(), int(offsets[i]) + parts[-1][0])
            lexicon.append(named)
    return lexicon


def word_bank(rows, lexicon, excluded):
    bank, seen = defaultdict(list), defaultdict(set)
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42)).tolist()
    for i in order:
        q = rows[i]
        if q.reference in excluded or q.target in excluded:
            continue
        for word, token in lexicon[i].items():
            if len(bank[word]) < CONTEXTS and q.reference not in seen[word]:
                bank[word].append([i, token])
                seen[word].add(q.reference)
    return {word: entries for word, entries in bank.items() if len(entries) == CONTEXTS}


def read_plan(bench, root):
    base = root / "_checks/platonic_gallery_instruction" / bench.dataset / "train-256"
    path = base / "plan.pt"
    if not path.is_file():
        path = base / "paired/plan.pt"
    cfg = read_json(path.parent / "config.json")
    rows, take = selection(bench, 256)
    rows = [rows[i] for i in take]
    p = load_tensor(path)
    queries = [bench.queries[i] for i in rows]
    names = p["ids"]
    if (cfg["scope"] != scope_signature(bench) or cfg["rows"] != rows or cfg["hard"] != 4
            or p["keys"] != [q.key for q in queries] or p["references"] != [q.reference for q in queries]
            or len(set(p["references"])) != 256 or p["candidates"].shape != (256, 5)
            or p["targets"] != [q.target for q in queries] or p["folds"].shape != (256,)
            or set(p["folds"].tolist()) != {0, 1, 2}):
        raise ValueError("Expected the original 256-reference training candidate plan and reference folds")
    images = [[q.reference] + [names[j] for j in ix] for q, ix in zip(queries, p["candidates"].tolist(), strict=True)]
    targets = defaultdict(set)
    for q in bench.queries:
        targets[q.reference].add(q.target)
    for q, ids in zip(queries, images, strict=True):
        if q.target != ids[1] or len(set(ids)) != 6 or targets[q.reference].intersection(ids[2:]):
            raise ValueError(f"Wrong training candidate identities for {q.key}")
    return rows, images, p["folds"].tolist(), digest_file(path)


def read_inputs(args, bench):
    cache = args.runs / args.dataset / "main/cache"
    raw = cache / "sr_lka/layer-28/all"
    edits = cache / "math-edit-tokens/layer-28/train"
    native = read_json(raw / "config.json")
    cfg = read_json(edits / "config.json")
    verified = read_json(edits / "verified.json")
    packed = load_tensor(edits / "packed.pt")
    ids = [q.key for q in bench.queries]
    tokens, offsets = packed["tokens"], packed["offsets"]
    if (native["kind"] != "sr_lka_raw" or native["layer"] != 28 or cfg["scope_sha256"] != scope_signature(bench)
            or cfg["source_manifest"] != digest_file(raw / "config.json")
            or verified["config_sha256"] != digest_file(edits / "config.json")
            or verified["packed_sha256"] != digest_file(edits / "packed.pt") or packed["ids"] != ids
            or offsets.dtype != torch.long or offsets.shape != (len(ids) + 1,) or int(offsets[0]) != 0
            or int(offsets[-1]) != len(tokens) or offsets.diff().min() < 0 or tokens.dtype != torch.bfloat16
            or tokens.shape != (len(tokens), 2048)):
        raise ValueError("Native image/tokens, training split or edit-token archive identity changed")
    tok_hash = digest_file(args.model_path / "tokenizer.json")
    if native["base_model"]["tokenizer.json"] != tok_hash:
        raise ValueError("Tokenizer does not belong to the cached native model")
    return raw, native["batch_size"], tokens, offsets, verified["packed_sha256"], tok_hash


def stable_word(key, side, choices):
    return min(choices, key=lambda w: sha256(f"42/{key}/{side}/{w}".encode()).digest()) if choices else None


def visual_rows(raw, width, names, requested, show_progress):
    indices = {n: i for i, n in enumerate(names)}
    locations = defaultdict(list)
    for name in requested:
        i = indices[name]
        block = i // 32 * 32
        a = block + (i - block) // width * width
        locations[(a, min(a + width, block + 32, len(names)))].append(i)
    for (a, b), selected in tqdm(sorted(locations.items()), desc="Read cached gallery patches", leave=False,
                                 disable=not show_progress):
        part = load_tensor(shard_file(raw / "raw/images", a, b, "pt"))
        hs, off = part["visual"], part["visual_offsets"]
        if (part["ids"] != names[a:b] or hs.shape != (len(hs), 2048) or hs.dtype != torch.bfloat16
                or off.dtype != torch.long or off.shape != (b-a+1,) or off[0] != 0
                or off[-1] != len(hs) or off.diff().min() < 1 or part["q0"].shape != (b-a, 2048)):
            raise ValueError(f"Invalid training gallery archive at {a}")
        for i in selected:
            j = i-a
            yield names[i], hs[int(off[j]):int(off[j+1])], part["q0"][j]


def calibrate(data, rows, lexicon, excluded):
    raw, width, names, tokens = data
    rng = torch.Generator().manual_seed(42)
    gallery = [n for n in names if n not in excluded]
    gallery = [gallery[i] for i in torch.randperm(len(gallery), generator=rng)[:256].tolist()]
    visual, terminals = [], []
    for _, patches, terminal in visual_rows(raw, width, names, gallery, True):
        ids = torch.randperm(len(patches), generator=rng)[:32]
        visual.append(patches[ids].float())
        terminals.append(terminal.clone())
    positions, seen = [], set()
    for i in torch.randperm(len(rows), generator=rng).tolist():
        q = rows[i]
        if q.reference in excluded or q.target in excluded or q.reference in seen or not lexicon[i]:
            continue
        terms = sorted(lexicon[i])
        choice = int(torch.randint(len(terms), (), generator=rng))
        positions.append(lexicon[i][terms[choice]])
        seen.add(q.reference)
        if len(positions) == 4096:
            break
    if len(gallery) != 256 or len(positions) != 4096:
        raise ValueError("The independent training-only standardization pool is too small")
    calibration = dict(gallery_ids=gallery, edit_token_positions=positions)
    for key, matrix in (("visual", torch.cat(visual)), ("whole", torch.stack(terminals)), ("text", tokens[positions].float())):
        sd, mean = torch.std_mean(matrix, dim=0, correction=0)
        if not (sd.isfinite().all() and mean.isfinite().all()):
            raise ValueError("Invalid calibration sample")
        calibration[key] = torch.stack([mean, sd.clamp_min(1e-6)])
    return calibration


def zunit(x, stats):
    return F.normalize((x.float() - stats[0]) / stats[1], dim=-1)


def patch_scores(data, requests, bank, scale, device, show_progress):
    """Max over eight named contexts, then mean over the best 5% of patches."""
    raw, width, names, cached_tokens = data
    result = {}
    for name, hs, terminal in visual_rows(raw, width, names, [n for n in requests if requests[n]], show_progress):
        terms = sorted(requests[name])
        x = zunit(hs.to(device), scale["visual"])
        global_vector = zunit(terminal.to(device), scale["whole"])
        idx = [entry[1] for w in terms for entry in bank[w]]
        contexts = zunit(cached_tokens[idx].to(device), scale["text"])
        similarity = (x @ contexts.T).reshape(len(x), len(terms), CONTEXTS).amax(2)
        patch = similarity.topk(math.ceil(.05 * len(x)), dim=0).values.mean(0)
        whole = (global_vector @ contexts.T).reshape(len(terms), CONTEXTS).amax(1)
        values = torch.stack([patch, whole], 1)
        if not values.isfinite().all():
            raise ValueError(f"Nonfinite association on {name}")
        result[name] = dict(zip(terms, values.cpu().tolist(), strict=True))
    return result


def evaluate_fold(stage, fold, indices, rows, images, bench, bags, lexicon, bank, data, scale, device, show_progress):
    requests, records = defaultdict(set), []
    for i in indices:
        q, ids = bench.queries[rows[i]], images[i]
        ref, target = ids[:2]
        r, t = bags[ref], bags[target]
        edit = set(lexicon[rows[i]])
        record = dict(key=q.key, fold=fold, images=ids, edit=q.caption)
        if stage == "screen":
            # Select one word per positive caption independently of any image or token score.
            pair = [stable_word(q.key, side, (left - right) & bank.keys())
                    for side, left, right in [(0, r, t), (1, t, r)]]
            record["pair"] = pair
            if all(pair):
                for name in ids[:2]:
                    requests[name].update(pair)
        else:
            record["caption_words"] = {name: sorted(edit & bags[name]) for name in ids}
            record["edit_words"] = sorted(edit)
            record["lost_alignment"] = sorted({m.group().lower() for m in words(q.caption)} - edit)
            record["in_bank"] = sorted(edit & bank.keys())
            for name in ids:
                requests[name].update(record["in_bank"])
        records.append(record)
    score = patch_scores(data, requests, bank, scale, device, show_progress)
    for rec in records:
        terms = rec.get("in_bank", rec.get("pair", []))
        ids = rec["images"] if stage == "direction" else rec["images"][:2]
        rec["score"] = {name: {w: score[name][w] for w in terms if w in score.get(name, {})} for name in ids}
    return records


def half_win(margin):
    return float(margin > 0) + .5 * (margin == 0)


def interval(values):
    """Each input is one reference's mean, so long edits do not count as additional images."""
    if not values:
        return dict(references=0, mean=None, ci95=None)
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(42)
    boot = x[rng.integers(len(x), size=(4000, len(x)))].mean(1)
    return dict(references=len(x), mean=float(x.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def screen_summary(records):
    margins = [[], []]
    for rec in records:
        if not all(rec["pair"]):
            continue
        u, v = rec["pair"]
        a, b = [rec["score"][n] for n in rec["images"][:2]]
        for j in range(2):
            margins[j].append(a[u][j] + b[v][j] - a[v][j] - b[u][j])
    stats = [interval([half_win(m) for m in method]) for method in margins]
    patch = stats[0]
    return dict(planned=len(records), patch=patch, whole_image=stats[1],
                threshold="at least 24 eligible references and patch 95% lower bound strictly above chance (0.5)",
                passed=bool(patch["references"] >= MIN_SUPPORT and patch["ci95"][0] > .5))


def directional_summary(records):
    counted, grouped = Counter(), defaultdict(list)
    for rec in records:
        ids, score = rec["images"], rec["score"]
        ref, target = ids[:2]
        edit, have = set(rec["edit_words"]), set(rec["in_bank"])
        mentions = {n: set(terms) for n, terms in rec["caption_words"].items()}
        r, t = mentions[ref], mentions[target]
        counted.update(dict(edit_word_instances=len(edit), both=len(t & r), neither=len(edit - (r | t)),
                            reference_only=len(r-t), target_only=len(t-r), direction_with_bank=len((r ^ t) & have),
                            direction_missing_bank=len((r ^ t) - have), unaligned=len(rec["lost_alignment"])))
        sides = {"target": (t-r) & have, "reference": (r-t) & have}
        covered = sides["target"] | sides["reference"]
        counted["references_with_endpoint_witness"] += bool(r ^ t)
        counted["references_with_scored_witness"] += bool(covered)
        counted["references_without_endpoint_witness"] += not bool(r ^ t)
        counted["candidate_word_mentions"] += sum(len(covered & mentions[n]) for n in ids[2:])
        counted["candidate_word_unmentioned"] += sum(len(covered - mentions[n]) for n in ids[2:])
        for j, readout in enumerate(("patch", "whole_image")):
            combined = []
            for side, words_ in sides.items():
                sign = 1 if side == "target" else -1
                wins = [half_win(sign * (score[target][w][j] - score[ref][w][j])) for w in sorted(words_)]
                if wins:
                    grouped[f"{readout}_{side}_endpoint"].append(np.mean(wins))
                    combined.extend(wins)
            if combined:
                grouped[f"{readout}_either_endpoint"].append(np.mean(combined))
            # Candidate-specific check requires two positive witnesses, one in each caption.
            swaps = []
            for n in ids[2:]:
                left = sides["target"] - mentions[n]
                right = sides["reference"] & (mentions[n] - t)
                if left and right:
                    swaps.append(np.mean([half_win(score[target][u][j] + score[n][v][j]
                                                    - score[target][v][j] - score[n][u][j])
                                          for u in sorted(left) for v in sorted(right)]))
            if swaps:
                grouped[f"{readout}_candidate_positive_swap"].append(np.mean(swaps))
            if j == 0:
                counted["candidate_pairs_with_reciprocal_witnesses"] += len(swaps)
    labels = ("target_endpoint", "reference_endpoint", "either_endpoint", "candidate_positive_swap")
    return dict(planned=len(records), coverage=dict(counted),
                accuracy={f"{m}_{s}": interval(grouped[f"{m}_{s}"]) for m in ("patch", "whole_image") for s in labels})


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    rows, images, folds, plan_sha = read_plan(bench, args.runs)
    raw, width, tokens, offsets, packed_sha, tok_sha = read_inputs(args, bench)
    names = image_names(bench.queries)
    image_ids = sorted({n for group in images for n in group})
    captions, files = training_captions(args.dqu_root, replace(bench, queries=[
        replace(bench.queries[rows[0]], target=n) for n in image_ids]))
    bags = {n: mentioned(c) for n, c in captions.items()}
    pilot = set(torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[:PILOT].tolist())
    dest = args.runs / "_checks/platonic_context_lens" / args.dataset / "train-256"
    metadata = dict(dataset=args.dataset, split="train", seed=42, contexts=CONTEXTS, pilot=PILOT, scope=scope_signature(bench),
                    plan=plan_sha, packed=packed_sha, tokenizer=tok_sha, dqu_files=files, dqu_revision=DQU_REVISION,
                    raw=digest_file(raw / "config.json"), code=digest_file(Path(__file__)))
    with stage_directory(dest, metadata, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("Exact BPE character offsets require the model's fast tokenizer")
        lexicon = make_lexicon(bench, tokenizer, offsets, rank == 0)
        data = (raw, width, names, tokens)
        calibration_path = dest / "normalization.pt"
        if rank == 0 and not calibration_path.exists():
            save_tensor(calibration_path, calibrate(data, bench.queries, lexicon, set(image_ids)))
        synchronize()
        calibration = load_tensor(calibration_path)
        scale = {k: calibration[k].to(device) for k in ("visual", "whole", "text")}
        banks = {}
        report = dict(dataset=args.dataset, split="train", references=256,
                      score_columns=["mean_top_5pct_patch_max_context_cosine", "terminal_max_context_cosine"],
                      calibration="independent per-dimension z-score, 256 other images and 4096 other training references",
                      uncertainty="4000 reference bootstrap resamples of fixed predictions, half-credit ties",
                      label="single-image caption mentions; unmentioned is unknown; competitors are unlabeled")
        # Coverage requires no visual decoding; publish it even if the pilot rules out further work.
        witnesses = [(bags[g[0]] ^ bags[g[1]]) & set(lexicon[idx]) for idx, g in zip(rows, images, strict=True)]
        report["annotation_coverage"] = dict(references=256, with_directional_word=sum(bool(w) for w in witnesses),
            without_directional_word=sum(not w for w in witnesses), directional_word_instances=sum(map(len, witnesses)))
        for stage in ("screen", "direction"):
            jobs = []
            for fold in range(3):
                which = [i for i, f in enumerate(folds) if f == fold and (i in pilot) == (stage == "screen")]
                for a, b in shards(len(which), 12):
                    jobs.append((fold, which[a:b], dest / stage / f"fold-{fold}-{a:03d}-{b:03d}.json"))
            for fold, which, out in tqdm(jobs[rank::world], desc=f"{stage} reference batches", disable=rank != 0):
                if not out.is_file():
                    fold_rows = [i for i, f in enumerate(folds) if f == fold]
                    if fold not in banks:
                        # Also remove examples whose *target* or reference is any image being inspected in this fold.
                        excluded = {n for i in fold_rows for n in images[i]}
                        banks[fold] = word_bank(bench.queries, lexicon, excluded)
                    bank = banks[fold]
                    records = evaluate_fold(stage, fold, which, rows, images, bench, bags, lexicon, bank,
                                            data, scale, device, rank == 0)
                    used = {w for record in records for ss in record["score"].values() for w in ss}
                    write_json(out, dict(records=records, contexts={w: bank[w] for w in sorted(used)},
                                         context_columns=["original_train_query_row", "packed_token_index"]))
            synchronize()
            if rank == 0:
                results = [rec for _, _, path in jobs for rec in read_json(path)["records"]]
                if len(results) != (PILOT if stage == "screen" else 256-PILOT):
                    raise ValueError("Reference batch coverage changed")
                report[stage] = screen_summary(results) if stage == "screen" else directional_summary(results)
                write_json(dest / f"{stage}.json", report[stage])
            synchronize()
            if stage == "screen":
                if not read_json(dest / "screen.json")["passed"]:
                    break
        if rank == 0:
            write_json(dest / "summary.json", report)
            print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--dqu-root", type=Path, default=Path("../CIR_data/auxiliary/dqu_train_image_captions"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    with distributed() as runtime:
        run(args, *runtime)
