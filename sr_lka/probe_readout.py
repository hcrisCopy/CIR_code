"""Test whether mean edit-token states improve retrieval beyond frozen query and reference vectors.

Run from CIR_code: python -m sr_lka.probe_readout --dataset cirr
"""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from runtime import read_json, write_json
from sr_lka.cache import _ranges
from sr_lka.mining import known_targets_by_reference
from sr_lka.probe_geometry import SEED, read_rows, summarize


def reference_split(queries, fit_limit, held_limit):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for i, q in enumerate(queries):
        groups[q.reference].append(i)
    refs = sorted(groups)
    rng.shuffle(refs)
    if len(refs) < 3:
        raise ValueError('Need at least 3 distinct training references')
    total = min(len(refs), fit_limit + held_limit)
    nfit = min(fit_limit, max(2, min(total - 1, round(total * fit_limit / (fit_limit + held_limit)))))
    rows = [rng.choice(groups[ref]) for ref in refs[:nfit + min(held_limit, total - nfit)]]
    return rows, nfit, rng


def shuffle_by_category(queries, rng):
    order = list(range(len(queries)))
    groups = defaultdict(list)
    for i, query in enumerate(queries):
        groups[query.category].append(i)
    for group in groups.values():
        rng.shuffle(group)
        for i, other in zip(group, group[1:] + group[:1]):
            order[i] = other
    return order


def read_query_states(directory, queries, rows, width, hidden):
    q0 = torch.empty(len(rows), hidden)
    text = torch.zeros_like(q0)
    pos = {row: j for j, row in enumerate(rows)}
    empty = []
    for a, b in tqdm(_ranges(len(queries), width), desc='Read packed edit tokens'):
        selected = [i for i in range(a, b) if i in pos]
        if not selected:
            continue
        path = shard_file(directory, a, b, 'pt')
        part = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if part['ids'] != [q.key for q in queries[a:b]]:
            raise ValueError(f'Unexpected query order in {path}')
        offsets = part['text_offsets'].tolist()
        if len(offsets) != b - a + 1 or offsets[0] != 0 or offsets[-1] != len(part['text']):
            raise ValueError(f'Unexpected text offsets in {path}')
        for i in selected:
            j = i - a
            q0[pos[i]] = part['q0'][j]
            begin, end = offsets[j:j + 2]
            if end < begin:
                raise ValueError(f'Descending text offsets in {path}')
            if end == begin:
                empty.append(queries[i].key)
            else:
                text[pos[i]] = part['text'][begin:end].mean(dim=0, dtype=torch.float32)
    return q0, text, empty


class RidgeDesign:
    """A fit-only centered ridge design with a shared Cholesky factor for multiple responses."""

    def __init__(self, x, ridge):
        self.mean = x.mean(0)
        self.x = x - self.mean
        self.dual = x.size(0) < x.size(1)
        gram = self.x @ self.x.T if self.dual else self.x.T @ self.x
        penalty = ridge * gram.diagonal().sum() / x.size(1)
        if not torch.isfinite(penalty) or penalty <= 0:
            raise ValueError('Regression needs finite features with nonzero variance')
        gram.diagonal().add_(penalty)
        self.factor = torch.linalg.cholesky(gram)

    def predict(self, response, x_eval, rank=None):
        center = response.mean(0)
        y = response - center
        if self.dual:
            weights = self.x.T @ torch.cholesky_solve(y, self.factor)
        else:
            weights = torch.cholesky_solve(self.x.T @ y, self.factor)
        fitted = self.x @ weights
        predicted = (x_eval - self.mean) @ weights
        if rank is not None:
            # Reduced-rank ridge projects the unconstrained solution onto the leading eigenvectors
            # of Y'X(X'X + lambda I)^(-1)X'Y, from the penalized square-loss objective.
            cov = y.T @ fitted
            _, axes = torch.linalg.eigh((cov + cov.T) * 0.5)
            axes = axes[:, -rank:]
            fitted = (fitted @ axes) @ axes.T
            predicted = (predicted @ axes) @ axes.T
        return fitted + center, predicted + center


def readout_predictions(q0, reference, target, text, nfit, fit_perm, held_perm, rank, ridge):
    x = torch.cat((q0, reference), dim=1)
    design = RidgeDesign(x[:nfit], ridge)
    # Only fitting targets enter any learned quantity. The caller retains all held-out labels for scoring.
    response = target - q0[:nfit]
    fit_base, held_base = design.predict(response, x[nfit:], rank)
    baseline = q0[nfit:] + held_base
    predictions = {'frozen_base': q0[nfit:], 'query_reference': baseline}
    for name, fit_text, held_text in [('real_text', text[:nfit], text[nfit:]),
                                      ('shuffled_text', text[:nfit][fit_perm], text[nfit:][held_perm])]:
        # Fit a fresh conditional mean for each arm, including the identically budgeted shuffle control.
        fit_expected, held_expected = design.predict(fit_text, x[nfit:])
        conditional = RidgeDesign(fit_text - fit_expected, ridge)
        _, correction = conditional.predict(response - fit_base, held_text - held_expected, rank)
        predictions[name] = baseline + correction
    return predictions


def retrieval(bench, names, images, held, predictions, target):
    lookup = {name: i for i, name in enumerate(names)}
    known = known_targets_by_reference(bench.queries, held, names)
    gallery_counts = {}
    scores_by_arm = {}
    for arm, pred in predictions.items():
        scores_by_arm[arm] = {
            'mse_per_dimension': (pred - target).square().mean(-1).cpu().numpy(),
            'target_cosine': F.cosine_similarity(pred, target).cpu().numpy(),
            'rank': np.empty(len(held), dtype=np.int64),
        }
    normalized = {arm: F.normalize(pred, dim=-1) for arm, pred in predictions.items()}
    for category, gallery in bench.galleries.items():
        available = [name for name in gallery if name in lookup]
        gallery_counts[category] = {'cached': len(available), 'original_train_split': len(gallery)}
        pos = [j for j, q in enumerate(held) if q.category == category]
        if not pos:
            continue
        local = {name: i for i, name in enumerate(available)}
        vectors = images[[lookup[name] for name in available]]
        ids = torch.arange(len(available), device=images.device)
        for a, b in tqdm(list(shards(len(pos), 64)), desc=f'Rank cached train gallery ({category})'):
            idx = pos[a:b]
            target_ids = torch.tensor([local[held[j].target] for j in idx], device=images.device)
            blocked_rows, blocked_cols = [], []
            for i, j in enumerate(idx):
                q = held[j]
                blocked = ((known[q.reference] | {q.reference}) - {q.target}) & local.keys()
                blocked_rows.extend([i] * len(blocked))
                blocked_cols.extend(local[name] for name in blocked)
            for arm, pred in normalized.items():
                scores = pred[idx] @ vectors.T
                if blocked_cols:
                    scores[blocked_rows, blocked_cols] = -torch.inf
                correct = scores.gather(1, target_ids[:, None])
                # Exact tie order follows the original category gallery index.
                ranks = 1 + (scores.gt(correct) | (scores.eq(correct) & ids.lt(target_ids[:, None]))).sum(1)
                scores_by_arm[arm]['rank'][idx] = ranks.cpu().numpy()
    for stats in scores_by_arm.values():
        ranks = stats['rank']
        stats['mrr'] = 1 / ranks
        for k in [1, 5, 10, 50]:
            stats[f'r_at_{k}'] = (ranks <= k).astype(float)
    return scores_by_arm, gallery_counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['cirr', 'fashioniq'], required=True)
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--run', default='main')
    parser.add_argument('--layer', type=int, default=28)
    parser.add_argument('--fit', type=int, default=4096)
    parser.add_argument('--heldout', type=int, default=1024)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--ridge', type=float, default=1.0, help='Penalty relative to mean feature Gram diagonal.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.fit < 2 or args.heldout < 1 or args.rank < 1 or args.ridge <= 0:
        parser.error('Require fit >= 2, heldout >= 1, and positive rank and ridge.')
    if args.run in {'', '.', '..'} or Path(args.run).name != args.run:
        parser.error('--run must be a directory name')
    base = args.output_root / args.dataset / args.run
    cache = base / 'cache/sr_lka' / f'layer-{args.layer}' / 'all'
    config = read_json(cache / 'config.json')
    if config['kind'] != 'sr_lka_raw' or config['layer'] != args.layer:
        raise ValueError('Unexpected train cache kind or layer')
    bench = load_split(args.data_root, args.dataset, 'train', show_progress=True)
    rows, nfit, rng = reference_split(bench.queries, args.fit, args.heldout)
    selected = [bench.queries[i] for i in rows]
    fit, held = selected[:nfit], selected[nfit:]
    fit_perm, held_perm = shuffle_by_category(fit, rng), shuffle_by_category(held, rng)
    names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
    lookup = {name: i for i, name in enumerate(names)}
    width, hidden = config['batch_size'], config['hidden_size']
    images = read_rows(cache / 'image_summaries', 'embedding', names, list(range(len(names))),
                       _ranges(len(names), width), (hidden,))
    q0, text, empty = read_query_states(cache / 'raw/queries', bench.queries, rows, width, hidden)
    text = text.to(args.device)
    images = F.normalize(images.to(args.device), dim=-1)
    q0 = F.normalize(q0.to(args.device), dim=-1)
    refs = images[[lookup[q.reference] for q in selected]]
    rank = min(nfit - 1, hidden, args.rank)
    print(f'Fit {nfit} references | held out {len(held)} | effective rank {rank} | {args.device}', flush=True)
    predictions = readout_predictions(q0, refs, images[[lookup[q.target] for q in fit]], text, nfit,
                                      fit_perm, held_perm, rank, args.ridge)
    scores, counts = retrieval(bench, names, images, held, predictions, images[[lookup[q.target] for q in held]])
    results = {name: summarize([metrics]) for name, metrics in scores.items()}
    for first, second in [('real_text', 'query_reference'), ('real_text', 'shuffled_text'), ('query_reference', 'frozen_base')]:
        delta = {key: values - scores[second][key] for key, values in scores[first].items()}
        results[f'{first}_minus_{second}'] = summarize([delta])
    fit_targets = {q.target for q in fit}
    dest = base / 'analysis/sr_lka' / f'readout-layer{args.layer}-rank{args.rank}-ridge{args.ridge:g}-fit{args.fit}-held{args.heldout}.json'
    write_json(dest, dict(dataset=args.dataset, source_split='train', seed=SEED, layer=args.layer,
                          rank=rank, relative_ridge=args.ridge, cache_inputs=config['inputs'], gallery=counts,
                          fit_query_ids=[q.key for q in fit], heldout_query_ids=[q.key for q in held],
                          empty_text_query_ids=empty, heldout_targets_seen_as_fit_targets=sum(q.target in fit_targets for q in held),
                          fit_fixed_by_shuffle=sum(i == j for i, j in enumerate(fit_perm)),
                          heldout_fixed_by_shuffle=sum(i == j for i, j in enumerate(held_perm)), results=results,
                          interpretation='One query per distinct reference. Regressions and centering use fit rows only. Held-out targets can also occur as training images. Train-gallery ranks exclude other annotated targets and use only cached independent image embeddings. Paired 95% bootstrap intervals condition on this fit split and shuffle.'))
    for label, result in results.items():
        m = result['metrics']
        print(f"{label}: MSE {m['mse_per_dimension']['mean']:.7f} | MRR {m['mrr']['mean']:.4f} | R@1 {m['r_at_1']['mean']:.4f} | R@10 {m['r_at_10']['mean']:.4f}")
    print(f'Wrote {dest}', flush=True)


if __name__ == '__main__':
    main()
