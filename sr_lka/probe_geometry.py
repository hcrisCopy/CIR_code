"""Measure the frozen Base edit and its ranking contributions using training caches only.

From CIR_code: python -m sr_lka.probe_geometry --dataset cirr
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
from sr_lka.cache import BLOCK, _ranges
from sr_lka.mining import known_targets_by_reference


SEED = 42


def read_rows(directory, field, names, rows, ranges, shape):
    """Read selected rows in caller order without materializing packed visual/text HS."""
    output = torch.empty((len(rows), *shape), dtype=torch.float32)
    positions = {row: dest for dest, row in enumerate(rows)}
    if len(positions) != len(rows):
        raise ValueError(f'Duplicate requested rows for {field}')
    copied = 0
    for start, end in tqdm(ranges, desc=f'Read {field}', unit='shard'):
        indices = [row for row in range(start, end) if row in positions]
        if not indices:
            continue
        path = shard_file(directory, start, end, 'pt')
        part = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if part['ids'] != names[start:end] or tuple(part[field].shape) != (end - start, *shape):
            raise ValueError(f'Unexpected cache IDs or shape in {path}')
        if len(indices) == end - start and positions[indices[0]] == start and rows[start:end] == list(range(start, end)):
            output[start:end].copy_(part[field])
        else:
            output[[positions[i] for i in indices]] = part[field][[i - start for i in indices]].float()
        copied += len(indices)
    if copied != len(rows):
        raise ValueError(f'Missing {len(rows) - copied} rows of {field}')
    return output


def sample_references(queries, count):
    rng = random.Random(SEED)
    rows_by_ref = defaultdict(list)
    for i, q in enumerate(queries):
        rows_by_ref[q.reference].append(i)
    refs = rng.sample(sorted(rows_by_ref), min(count, len(rows_by_ref)))
    rows = [rng.choice(rows_by_ref[ref]) for ref in refs]
    groups = defaultdict(list)
    alternatives = {}
    for pos, row in enumerate(rows):
        q = queries[row]
        groups[q.category].append(pos)
        others = [i for i in rows_by_ref[q.reference] if queries[i].category == q.category
                  and queries[i].target != q.target and queries[i].caption.casefold() != q.caption.casefold()]
        if others:
            alternatives[pos] = rng.choice(others)
    # A randomized cycle gives every sampled basis exactly one other reference in its category.
    control = list(range(len(rows)))
    for category, positions in groups.items():
        if len(positions) < 2:
            raise ValueError(f'Sample contains only one reference in {category}; increase --sample')
        cycle = rng.sample(positions, len(positions))
        for pos, other in zip(cycle, cycle[1:] + cycle[:1]):
            control[pos] = other
    return rows, control, alternatives


def candidate_panels(bench, image_names, images, rows, lookup, count):
    """Build panels without consulting edit text, composed score, or positive margin."""
    rng = np.random.default_rng(SEED)
    query_rows = [bench.queries[i] for i in rows]
    known = known_targets_by_reference(bench.queries, query_rows, image_names)
    panels = {key: torch.empty(len(rows), count, dtype=torch.long) for key in ('reference_nearest', 'uniform')}
    for category, gallery in bench.galleries.items():
        positions = [i for i, q in enumerate(query_rows) if q.category == category]
        if not positions:
            continue
        ids = np.array([lookup[name] for name in gallery if name in lookup], dtype=np.int64)
        local = {image: i for i, image in enumerate(ids.tolist())}
        gallery_vectors = images[torch.from_numpy(ids).to(images.device)]
        for start in tqdm(range(0, len(positions), 32), desc=f'Candidate panels ({category})'):
            selected = positions[start:start + 32]
            refs = [lookup[query_rows[i].reference] for i in selected]
            scores = images[refs] @ gallery_vectors.T
            for j, pos in enumerate(selected):
                q = query_rows[pos]
                excluded = {local[lookup[name]] for name in known[q.reference] | {q.reference} if lookup[name] in local}
                if len(ids) - len(excluded) < count:
                    raise ValueError(f'Too few eligible training candidates for {q.key}')
                blocked = sorted(excluded)
                scores[j, blocked] = -torch.inf
                eligible = np.ones(len(ids), dtype=bool)
                eligible[blocked] = False
                random_ids = rng.choice(ids[eligible], size=count, replace=False)
                panels['uniform'][pos] = torch.from_numpy(random_ids)
            # Gallery order resolves ties, including visually identical but differently annotated IDs.
            nearest = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :count].cpu().numpy()
            panels['reference_nearest'][selected] = torch.from_numpy(ids[nearest])
    return panels


def win(margin):
    return margin.gt(0).float() + 0.5 * margin.eq(0).float()


def contributions(ref, query, delta, matched, shuffled):
    # delta contains each target-minus-candidate vector. All decompositions are in native score units.
    edit = query - ref
    ref_margin = (ref[:, None] * delta).sum(-1)
    base_margin = (query[:, None] * delta).sum(-1)
    gain = base_margin - ref_margin
    metrics = {
        'reference_margin': ref_margin, 'base_margin': base_margin, 'edit_margin_gain': gain,
        'reference_pair_win': win(ref_margin), 'base_pair_win': win(base_margin),
        'base_minus_reference_pair_win': win(base_margin) - win(ref_margin),
        'query_reference_cosine': (query * ref).sum(-1, keepdim=True),
    }
    for key, basis in [('matched', matched), ('shuffled', shuffled)]:
        edit_coords = edit[:, None] @ basis
        delta_coords = delta @ basis
        parallel = (edit_coords * delta_coords).sum(-1)
        perpendicular = gain - parallel
        metrics[key + '_edit_energy_fraction'] = edit_coords.square().sum(-1) / edit.square().sum(-1, keepdim=True).clamp_min(1e-12)
        metrics[key + '_target_candidate_energy_fraction'] = delta_coords.square().sum(-1) / delta.square().sum(-1).clamp_min(1e-12)
        metrics[key + '_parallel_margin_gain'] = parallel
        metrics[key + '_perpendicular_margin_gain'] = perpendicular
        metrics[key + '_pair_win_lost_dropping_parallel_edit'] = win(base_margin) - win(base_margin - parallel)
    for key in ('edit_energy_fraction', 'target_candidate_energy_fraction', 'parallel_margin_gain', 'pair_win_lost_dropping_parallel_edit'):
        metrics['matched_minus_shuffled_' + key] = metrics['matched_' + key] - metrics['shuffled_' + key]
    return {name: value.mean(1).cpu().numpy() for name, value in metrics.items()}


def summarize(batch_metrics):
    # Average each candidate panel within reference first. Resample distinct references as paired units.
    keys = list(batch_metrics[0])
    observations = np.stack([np.concatenate([batch[key] for batch in batch_metrics]) for key in keys], axis=1)
    if not np.isfinite(observations).all():
        raise ValueError('Non-finite geometric statistic')
    n = len(observations)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=1000)
    lo, hi = np.quantile(weights @ observations / n, [0.025, 0.975], axis=0)
    return {'references': n, 'metrics': {key: dict(mean=float(avg), ci95=[float(a), float(b)])
            for key, avg, a, b in zip(keys, observations.mean(0, dtype=np.float64), lo, hi)}}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['fashioniq', 'cirr'])
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--run', default='main')
    parser.add_argument('--layer', type=int, default=28)
    parser.add_argument('--ridge', type=float, default=0.01)
    parser.add_argument('--basis-rank', type=int, default=32)
    parser.add_argument('--sample', type=int, default=512, help='Maximum number of distinct training references.')
    parser.add_argument('--candidates', type=int, default=8, help='Number of candidates per panel and reference.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.sample < 2 or args.candidates < 1 or args.run in {'', '.', '..'} or Path(args.run).name != args.run:
        parser.error('Provide at least 2 references, 1 candidate, and a single run directory name.')
    base = args.output_root / args.dataset / args.run
    cache = base / 'cache/sr_lka' / f'layer-{args.layer}' / 'all'
    basis_dir = cache / 'bases' / f'ridge-{args.ridge:g}-rank-{args.basis_rank}'
    config = read_json(cache / 'config.json')
    basis_config = read_json(basis_dir / 'config.json')
    if config['kind'] != 'sr_lka_raw' or config['layer'] != args.layer or basis_config['rank'] != args.basis_rank:
        raise ValueError('Cache configuration does not match the requested probe')
    bench = load_split(args.data_root, args.dataset, 'train', show_progress=True)
    image_names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
    query_names = [q.key for q in bench.queries]
    lookup = {key: i for i, key in enumerate(image_names)}
    rows, control, alternatives = sample_references(bench.queries, args.sample)
    embedding_rows = rows + list(alternatives.values())
    hidden, width = config['hidden_size'], config['batch_size']
    images = read_rows(cache / 'image_summaries', 'embedding', image_names, list(range(len(image_names))),
                       _ranges(len(image_names), width), (hidden,))
    images = F.normalize(images.to(args.device), dim=-1)
    q0 = read_rows(cache / 'raw/queries', 'q0', query_names, embedding_rows, _ranges(len(query_names), width), (hidden,))
    q0 = F.normalize(q0.to(args.device), dim=-1)
    bases = read_rows(basis_dir, 'basis', query_names, rows, list(shards(len(query_names), BLOCK)), (hidden, args.basis_rank))
    panels = candidate_panels(bench, image_names, images, rows, lookup, args.candidates)
    references = [lookup[bench.queries[i].reference] for i in rows]
    targets = [lookup[bench.queries[i].target] for i in rows]
    results = {}
    for label, panel in panels.items():
        batches = []
        for a, b in shards(len(rows), 32):
            delta = images[targets[a:b]][:, None] - images[panel[a:b].to(images.device)]
            batches.append(contributions(images[references[a:b]], q0[a:b], delta,
                                         bases[a:b].to(args.device), bases[control[a:b]].to(args.device)))
        results[label] = summarize(batches)

    # Jointly swap two distinct annotated edits and their targets for the same reference. Reference-only
    # preferences (and any fixed prompt shift) cancel. Use the same basis for both sides of each contrast.
    if alternatives:
        batches = []
        positions = list(alternatives)
        for a, b in shards(len(positions), 32):
            pos = positions[a:b]
            alt_targets = [lookup[bench.queries[alternatives[j]].target] for j in pos]
            direction = images[[targets[j] for j in pos]] - images[alt_targets]
            edit = q0[pos] - q0[len(rows) + a:len(rows) + b]
            total = (edit * direction).sum(-1) / 2
            first = (q0[pos] * direction).sum(-1)
            second = -(q0[len(rows) + a:len(rows) + b] * direction).sum(-1)
            # Positive total can coexist with one wrong direction when both queries favor one image.
            both = (first > 0) & (second > 0)
            batch = {'correct_minus_swapped_margin': total, 'correct_pairing_win': win(total),
                     'both_directions_correct': both.float(),
                     'assignment_correct_but_one_direction_fails': ((total > 0) & ~both).float(),
                     'absolute_shared_target_preference': ((first - second) / 2).abs()}
            for label, indices in [('matched', pos), ('shuffled', [control[j] for j in pos])]:
                basis = bases[indices].to(args.device)
                parallel = ((edit[:, None] @ basis) * (direction[:, None] @ basis)).sum((1, 2)) / 2
                batch[label + '_parallel_margin'] = parallel
            batch['matched_minus_shuffled_parallel_margin'] = batch['matched_parallel_margin'] - batch['shuffled_parallel_margin']
            batches.append({key: value.cpu().numpy() for key, value in batch.items()})
        results['same_reference_two_edits'] = summarize(batches)

    dest = base / 'analysis/sr_lka' / f'geometry-layer{args.layer}-ridge{args.ridge:g}-rank{args.basis_rank}-n{args.sample}-k{args.candidates}.json'
    write_json(dest, dict(dataset=args.dataset, split='train', seed=SEED, layer=args.layer, rank=args.basis_rank,
                          calibration=basis_config['calibration'], cache_inputs=config['inputs'], candidates_per_panel=args.candidates,
                          gallery_images=len(images), training_queries=len(query_names), results=results,
                          sampled_query_ids=[query_names[i] for i in rows],
                          shuffled_basis_query_ids=[query_names[rows[i]] for i in control],
                          alternate_query_ids={query_names[rows[i]]: query_names[row] for i, row in alternatives.items()},
                          interpretation='Training geometry; calibration uses all training images. Intervals resample references conditional on the fixed candidate panels and basis shuffle. Pair wins are not official recall.'))
    for name, result in results.items():
        print(f"{name} ({result['references']} references)")
        for key, metric in result['metrics'].items():
            if key.startswith('matched_minus_') or key in ('edit_margin_gain', 'correct_minus_swapped_margin'):
                print(f"  {key}: {metric['mean']:.5f} [{metric['ci95'][0]:.5f}, {metric['ci95'][1]:.5f}]")
    print(f'Wrote {dest}', flush=True)


if __name__ == '__main__':
    main()
