"""Test whether text-weighted local transport distinguishes labeled training targets.

The uniform-marginal Sinkhorn scaling follows Cuturi (NeurIPS 2013).
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file
from runtime import read_json, write_json
from sr_lka.cache import _ranges, _read, _validate, FeatureStore
from sr_lka.mining import known_targets_by_reference
from sr_lka.probe_geometry import SEED, read_rows, sample_references, summarize
from sr_lka.probe_readout import read_query_states


def match_candidates(bench, rows, names, images, duplicate_cos):
    lookup = {name: i for i, name in enumerate(names)}
    queries = [bench.queries[i] for i in rows]
    known = known_targets_by_reference(bench.queries, queries, names)
    matches = [None] * len(rows)
    for cat, gallery in bench.galleries.items():
        pool = [name for name in gallery if name in lookup]
        gids = torch.tensor([lookup[name] for name in pool], device=images.device)
        vectors = images[gids]
        positions = [j for j, q in enumerate(queries) if q.category == cat]
        for j in tqdm(positions, desc=f"Match distractors ({cat})"):
            q = queries[j]
            protected = {q.reference} | known[q.reference]
            protected_ids = [lookup[n] for n in sorted(protected)]
            # Near duplicates of any known positive or the reference must be excluded.
            signed = vectors @ images[lookup[q.reference]]
            desired = (images[lookup[q.reference]] * images[lookup[q.target]]).sum()
            near_duplicate = (images[protected_ids] @ vectors.T).amax(0) >= duplicate_cos
            eligible = ~near_duplicate & ~torch.isin(gids, gids.new_tensor(protected_ids))
            if not eligible.any():
                raise ValueError(f"No eligible training distractor for {q.key}")
            gap = (signed - desired).abs()
            col = gap.masked_fill(~eligible, torch.inf).argmin().item()
            matches[j] = dict(candidate=pool[col], target_cos=float(desired), candidate_cos=float(signed[col]),
                              matched_abs_gap=float(gap[col]), uniform_mean_abs_gap=float(gap[eligible].mean()))
    return matches


def image_tokens(directory, names, needed, batch_size, hidden, cap):
    tokens = {}
    for start, end in tqdm(_ranges(len(names), batch_size), desc="Read selected packed image tokens"):
        ids = names[start:end]
        want = [i for i, name in enumerate(ids) if name in needed]
        if not want:
            continue
        raw = _read(shard_file(directory, start, end, "pt"))
        _validate(raw, ids, hidden, "images")
        for i in want:
            values = FeatureStore._tokens(raw, i, "visual")
            count = min(len(values), cap)
            # Visit the center of equally wide index bins. Raw shards do not store 2-D grids.
            indices = ((2 * torch.arange(count) + 1) * len(values)) // (2 * count)
            tokens[ids[i]] = F.normalize(values[indices].float(), dim=1)
    if set(tokens) != needed:
        raise ValueError("Missing independent image token rows")
    return tokens


def local_costs(reference, other, epsilon):
    """Expected cost per reference token under OT and the independent coupling."""
    cost = (1 - reference @ other.T).double()
    m, n = cost.shape
    kernel = -cost / epsilon
    v = cost.new_zeros(n)
    error = math.inf
    for iteration in range(1, 4001):
        u = -math.log(m) - torch.logsumexp(kernel + v, dim=1)
        v = -math.log(n) - torch.logsumexp(kernel + u[:, None], dim=0)
        if iteration % 10 == 0:
            pi = (kernel + u[:, None] + v).exp()
            error = max((m * pi.sum(1) - 1).abs().max().item(), (n * pi.sum(0) - 1).abs().max().item())
            if error <= 1e-4:
                break
    if error > 1e-4:
        raise RuntimeError(f"Sinkhorn did not converge, maximum relative marginal error {error:g}")
    conditional_cost = (pi * cost).sum(dim=1) / pi.sum(dim=1)
    return torch.stack((conditional_cost, cost.mean(dim=1))), error, iteration


def text_weights(reference, h, temperature):
    if not torch.isfinite(h).all() or h.norm() == 0:
        raise ValueError("Cannot weight a reference with an empty or invalid edit representation")
    return torch.softmax((reference @ F.normalize(h, dim=0)).double() / temperature, dim=0)


def comparison(gap, weights, shuffled):
    # Comparing centered token costs prevents total unweighted displacement from
    # masquerading as instruction localization. Under OT the rows have uniform mass.
    true_margin = (gap * (weights - 1 / len(weights))).sum(1)
    swapped_margin = (gap * (shuffled - 1 / len(shuffled))).sum(1)
    effects = true_margin - swapped_margin
    numbers = dict(ot_true_minus_shuffled=effects[0].item(), product_true_minus_shuffled=effects[1].item(),
                   ot_minus_product_instruction_effect=(effects[0] - effects[1]).item(),
                   weight_total_variation=(0.5 * (weights - shuffled).abs().sum()).item())
    true_win = true_margin.gt(0).double() + 0.5 * true_margin.eq(0)
    swapped_win = swapped_margin.gt(0).double() + 0.5 * swapped_margin.eq(0)
    for i, method in enumerate(("ot", "product")):
        numbers[method + "_true_target_minus_distractor"] = true_margin[i].item()
        numbers[method + "_shuffled_target_minus_distractor"] = swapped_margin[i].item()
        numbers[method + "_true_minus_shuffled_pair_win"] = (true_win[i] - swapped_win[i]).item()
    return numbers


def summarize_cases(rows):
    return summarize([{key: np.array([r[key] for r in rows]) for key in rows[0]}])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--run", default="main")
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--sample", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=0.07)
    parser.add_argument("--attention-temperature", type=float, default=0.1)
    parser.add_argument("--duplicate-cos", type=float, default=0.95)
    parser.add_argument("--device", default="cpu", help="Device for whole-gallery cosine matching.")
    args = parser.parse_args()
    if (args.sample < 2 or args.max_tokens < 2 or min(args.epsilon, args.attention_temperature) <= 0
            or not 0 < args.duplicate_cos <= 1 or Path(args.run).name != args.run or args.run in {"", ".", ".."}):
        parser.error("Invalid sample size, token count, temperature, exclusion threshold or run name")
    bench = load_split(args.data_root, args.dataset, "train")
    base = args.output_root / args.dataset / args.run
    cache = base / "cache/sr_lka" / f"layer-{args.layer}" / "all"
    config = read_json(cache / "config.json")
    if config["kind"] != "sr_lka_raw" or config["layer"] != args.layer:
        raise ValueError("Unexpected raw train cache configuration")
    width, hidden = config["batch_size"], config["hidden_size"]
    names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
    rows, shuffle, alternates = sample_references(bench.queries, args.sample)
    images = read_rows(cache / "image_summaries", "embedding", names, list(range(len(names))),
                       _ranges(len(names), width), (hidden,))
    matches = match_candidates(bench, rows, names, F.normalize(images.to(args.device), dim=1), args.duplicate_cos)
    needed = {name for row, match in zip(rows, matches)
              for name in (bench.queries[row].reference, bench.queries[row].target, match["candidate"])}
    tokens = image_tokens(cache / "raw/images", names, needed, width, hidden, args.max_tokens)
    text_rows = rows + list(alternates.values())
    _, text, empty = read_query_states(cache / "raw/queries", bench.queries, text_rows, width, hidden)
    text = dict(zip(text_rows, text, strict=True))
    empty_set = set(empty)
    cases = []
    same_ref = []
    skipped = []
    for i, row in enumerate(tqdm(rows, desc="Compare instruction-conditioned transport")):
        q = bench.queries[row]
        donor = rows[shuffle[i]]
        if q.key in empty_set or bench.queries[donor].key in empty_set:
            skipped.append(q.key)
            continue
        r = tokens[q.reference]
        match = matches[i]
        pos, pos_error, pos_iters = local_costs(r, tokens[q.target], args.epsilon)
        neg, neg_error, neg_iters = local_costs(r, tokens[match["candidate"]], args.epsilon)
        gap = pos - neg
        own = text_weights(r, text[row], args.attention_temperature)
        other = text_weights(r, text[donor], args.attention_temperature)
        metrics = comparison(gap, own, other)
        metrics.update(unweighted_ot_cost_gap=gap[0].mean().item(), unweighted_product_cost_gap=gap[1].mean().item(),
                       matched_abs_cosine_gap=match["matched_abs_gap"], uniform_mean_abs_cosine_gap=match["uniform_mean_abs_gap"])
        cases.append(dict(query=q.key, reference=q.reference, target=q.target, donor_query=bench.queries[donor].key,
                          **match, metrics=metrics, max_marginal_error=max(pos_error, neg_error),
                          sinkhorn_iterations=max(pos_iters, neg_iters)))
        if i in alternates and bench.queries[alternates[i]].key not in empty_set:
            alternative = alternates[i]
            alternate = text_weights(r, text[alternative], args.attention_temperature)
            same_ref.append(dict(query=q.key, alternate_query=bench.queries[alternative].key, metrics=comparison(gap, own, alternate)))
    if not cases:
        raise ValueError("No reference had valid text for both conditions")
    report = dict(dataset=args.dataset, split="train", layer=args.layer, cache_inputs=config["inputs"],
                  seed=SEED, requested_references=args.sample, sampled_references=len(rows), max_tokens=args.max_tokens,
                  epsilon=args.epsilon, attention_temperature=args.attention_temperature, duplicate_cos=args.duplicate_cos,
                  empty_text_query_ids=empty, skipped_query_ids=skipped,
                  across_reference_shuffle=summarize_cases([c["metrics"] for c in cases]),
                  same_reference_other_edit=summarize_cases([c["metrics"] for c in same_ref]) if same_ref else None,
                  cases=cases, same_reference_cases=same_ref,
                  score="On text-weighted reference tokens, excess expected change relative to uniform weights. Positive target-minus-distractor favors the labeled target.",
                  interpretation="Training-cache diagnostic. Hidden-state cosine is a proxy across independent-image and image-text prompts. A cross-reference donor changes both instruction and image context. Same-reference controls keep the image fixed. Costs describe change magnitude, not its requested direction, object identity or true spatial alignment. Reference bootstrap intervals condition on the fixed candidates and edits; scores are not official recall.")
    file = (f"transport-layer{args.layer}-n{args.sample}-tokens{args.max_tokens}-eps{args.epsilon:g}"
            f"-temp{args.attention_temperature:g}-dup{args.duplicate_cos:g}.json")
    path = base / "analysis/sr_lka" / file
    write_json(path, report)
    for group in ("across_reference_shuffle", "same_reference_other_edit"):
        if report[group]:
            metric = report[group]["metrics"]["ot_minus_product_instruction_effect"]
            print(f"{group} | references {report[group]['references']} | OT minus product, true minus shuffled: {metric}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
