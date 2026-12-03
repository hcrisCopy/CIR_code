"""Compare two edits of one validation reference against their two annotated images."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from evaluate import frozen_gallery_root
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature
from runtime import (digest_file, distributed, model_signature, read_json, stage_directory,
                     synchronize, write_json)
from sr_lka.encoder import FrozenReadout
from sr_lka.model import SRLKA, reference_basis
from sr_lka.paired import annotated_edit_targets, edit_key
from sr_lka.provenance import package_sources


def load_gallery(root, bench, identity):
    # Read the exact image embeddings used by the completed control evaluation.
    matches = [p.parent for p in root.glob('*/config.json') if read_json(p) == identity]
    if len(matches) != 1 or identity['mode'] != 'base' or identity['adapter_sha256'] is not None:
        raise ValueError(f'Expected one matching frozen validation gallery in {root}')
    ids = list(bench.image_paths)
    parts = []
    for a, b in shards(len(ids), max(32, identity['batch_size'])):
        item = torch.load(shard_file(matches[0], a, b, 'pt'), weights_only=True, map_location='cpu')
        if ids[a:b] != item['ids'] or item['features'].shape[0] != b - a:
            raise ValueError(f'Gallery ID or row count mismatch at {a}')
        parts.append(item['features'])
    return dict(zip(ids, normalized_features(torch.cat(parts)), strict=True))


def select_pairs(rows, images, limit, duplicate_cos):
    groups = defaultdict(dict)
    known = annotated_edit_targets(rows, rows)
    for row in rows:
        key = edit_key(row)
        if key[1] and row.target != row.reference:
            groups[row.reference].setdefault((row.category, key, row.target), row)
    rng = random.Random(42)
    eligible = []
    counts = Counter(val_queries=len(rows), val_references=len({q.reference for q in rows}))
    for ref in sorted(groups):
        candidates = []
        for a, b in combinations(groups[ref].values(), 2):
            if a.category != b.category:
                continue
            counts['same_reference_unique_annotation_pairs'] += 1
            akey, bkey = edit_key(a), edit_key(b)
            if not known[akey].isdisjoint(known[bkey]):
                counts['shared_text_or_known_target'] += 1
                continue
            sim = float(images[a.target] @ images[b.target])
            if sim >= duplicate_cos:
                counts['near_duplicate_target_pairs'] += 1
                continue
            candidates.append((a, b))
        if candidates:
            counts['eligible_pairs'] += len(candidates)
            a, b = rng.choice(candidates)
            eligible.append((b, a) if rng.getrandbits(1) else (a, b))
    counts['eligible_references'] = len(eligible)
    if not eligible:
        raise ValueError('No validation reference has an eligible pair')
    pairs = rng.sample(eligible, min(limit, len(eligible)))
    counts['sampled_references'] = len(pairs)
    return pairs, dict(counts)


@torch.inference_mode()
def score_pairs(pairs, images, bench, model, heads, calibration, basis_rank):
    rows = [q for pair in pairs for q in pair]
    features = model.read_features([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
    basis = torch.stack([reference_basis(tokens[mask], calibration, basis_rank)
                         for tokens, mask in zip(features['visual'], features['visual_mask'])])
    q0 = features['q0']
    parallel = (basis @ (basis.transpose(1, 2) @ q0.unsqueeze(-1))).squeeze(-1)
    outputs = {'base': dict(query=q0, parallel=parallel, complement=q0 - parallel)}
    for key, head in heads.items():
        # Identical to SRLKAEncoder.encode_query after the shared frozen readout and calibration.
        outputs[key] = head(features['visual'], features['visual_mask'], features['text'],
                            features['text_mask'], q0, basis)
    queries, branches = {}, {}
    for key, out in outputs.items():
        native = out['query'].float().cpu().numpy()
        queries[key] = normalized_features(native)
        # The head already divides both branches by its single total norm. Apply the final
        # evaluator normalization to both using the same NumPy row norm as normalized_features.
        norm = np.array([np.linalg.norm(row) for row in native], dtype=np.float32)[:, None]
        branches[key] = {k: out[k].float().cpu().numpy() / norm for k in ('parallel', 'complement')}
    results = []
    for i, (a, b) in enumerate(pairs):
        targets = np.stack([images[a.target], images[b.target]])
        which = slice(2*i, 2*i+2)
        scores = {key: (x[which] @ targets.T).tolist() for key, x in queries.items()}
        target_delta = targets - targets[::-1]
        branch_margins = {key: {k: np.sum(x[which] * target_delta, axis=1).tolist()
                                for k, x in parts.items()} for key, parts in branches.items()}
        wins = {key: [s[0][0] > s[0][1], s[1][1] > s[1][0]] for key, s in scores.items()}
        results.append(dict(reference=a.reference, category=a.category, ids=[a.key, b.key],
                            captions=[a.caption, b.caption], targets=[a.target, b.target],
                            scores=scores, branch_margins=branch_margins, correct=wins))
    return results


def official_top1(directory, bench, adapter_hash, identity):
    if not (directory / 'metrics.json').is_file():
        return None
    cfg, metrics = read_json(directory / 'config.json'), read_json(directory / 'metrics.json')
    if (cfg['gallery'] != identity or cfg.get('adapter_sha256') != adapter_hash
            or metrics['scope_sha256'] != scope_signature(bench) or metrics['protocol'] != PROTOCOL):
        raise ValueError(f'Incompatible official results in {directory}')
    records = {}
    for a, b in shards(len(bench.queries), cfg['batch_size']):
        rows = read_json(shard_file(directory / 'rankings', a, b, 'json'))
        if [r['key'] for r in rows] != [q.key for q in bench.queries[a:b]]:
            raise ValueError(f'Unexpected official query IDs at {a}')
        records.update((r['key'], r['global_top1']) for r in rows)
    return records


def summarize(rows, ranks):
    n = len(rows)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000) / n
    def interval(values):
        return dict(mean=float(values.mean()), ci95=np.quantile(weights @ values, [.025, .975]).tolist())

    def reconstruction_error(stats):
        error = max(float(np.abs(stats[f'margin_{side}'] - stats[f'parallel_{side}']
                                 - stats[f'complement_{side}']).max()) for side in ('A', 'B'))
        if not np.isfinite(error) or error > 3e-6:
            raise ValueError(f'Branch margins do not reconstruct the normalized score difference: {error}')
        return error

    all_values, summary, comparisons = {}, {}, {}
    for name in rows[0]['scores']:
        matrix = np.array([r['scores'][name] for r in rows])
        margins = matrix[:, (0, 1), (0, 1)] - matrix[:, (0, 1), (1, 0)]
        wins = margins > 0
        stats = dict(mean_margin=margins.mean(axis=1), directional_accuracy=wins.mean(axis=1),
                     both_correct=wins.all(axis=1), mean_assignment_correct=margins.mean(axis=1) > 0)
        stats['margin_A'], stats['margin_B'] = margins.T
        for branch in ('parallel', 'complement'):
            contribution = np.array([r['branch_margins'][name][branch] for r in rows])
            stats[branch + '_A'], stats[branch + '_B'] = contribution.T
            stats[branch + '_mean_margin'] = contribution.mean(axis=1)
        summary[name] = {k: interval(v) for k, v in stats.items()}
        summary[name]['max_branch_reconstruction_error'] = reconstruction_error(stats)
        summary[name].update(tied_directions=int((margins == 0).sum()), correct_A=int(wins[:, 0].sum()),
                             correct_B=int(wins[:, 1].sum()))
        all_values[name] = stats, wins
        # The official top-1 identifies a pairwise order only if it equals one of these two targets.
        if ranks[name] is not None:
            checked, mismatches = 0, []
            for row, margin in zip(rows, margins):
                for i, key in enumerate(row['ids']):
                    top = ranks[name][key]
                    if top in row['targets']:
                        checked += 1
                        if margin[i] * (1 if top == row['targets'][i] else -1) < 0:
                            mismatches.append(key)
            summary[name]['top1_order_check'] = dict(comparable_directions=checked, reversals=mismatches)
    for after, before in [('paired', 'control'), ('control', 'base'), ('paired', 'base')]:
        cur, wins = all_values[after]
        old, prior = all_values[before]
        both, was_both = cur['both_correct'], old['both_correct']
        deltas = {k: cur[k].astype(float) - old[k].astype(float) for k in cur}
        changes = {k: interval(v) for k, v in deltas.items()}
        changes['max_branch_reconstruction_error'] = reconstruction_error(deltas)
        changes.update(fixed_directions=int((wins & ~prior).sum()), broken_directions=int((~wins & prior).sum()),
                       fixed_both=int((both & ~was_both).sum()), broken_both=int((~both & was_both).sum()))
        comparisons[f'{after}_minus_{before}'] = changes
    return summary, comparisons


def probe(args, rank, world, device):
    root = args.output_root / args.dataset
    runs = dict(control=args.control_run, paired=args.paired_run)
    bench = load_split(args.data_root, args.dataset, 'val')
    control_dir = root / runs['control'] / 'eval/sr_lka/val/all'
    official = read_json(control_dir / 'config.json')
    identity = official['gallery']
    scope = scope_signature(bench)
    if (official['protocol'] != PROTOCOL or read_json(control_dir / 'metrics.json')['scope_sha256'] != scope
            or (identity['dataset'], identity['split']) != (args.dataset, 'val')):
        raise ValueError('The control evaluation must use the complete current validation split')
    if rank == 0:
        image_hash = gallery_inputs(replace(bench, galleries=bench.index_galleries or bench.galleries), args.data_root)
        if image_hash != identity['images'] or model_signature(args.model_path) != identity['base_model']:
            raise ValueError('Current Qwen weights or validation images differ from the control')
    gallery_root = frozen_gallery_root(root / runs['control'], 'val', identity, False, rank, world)
    images = load_gallery(gallery_root, bench, identity)
    pairs, coverage = select_pairs(bench.queries, images, args.sample, args.duplicate_cos)
    paths = {k: root / v / 'train/sr_lka/adapter.pt' for k, v in runs.items()}
    adapters = {k: torch.load(p, map_location='cpu', weights_only=True) for k, p in paths.items()}
    hashes = {k: digest_file(p) for k, p in paths.items()}
    params = adapters['control']['model_args']
    cal = adapters['control']['weights']['calibration']
    if (params['mode'] != 'sr_lka' or official['adapter_sha256'] != hashes['control']
            or any(x['dataset'] != args.dataset or x['base_model'] != identity['base_model']
                   or x['model_args'] != params or not torch.equal(x['weights']['calibration'], cal)
                   for x in adapters.values())):
        raise ValueError('Expected two matched full SR-LKA heads sharing the same training calibration')
    config = dict(dataset=args.dataset, split='val', protocol=PROTOCOL, scope=scope, image_sha256=identity['images'],
                  runs=runs, adapters=hashes, seed=42, requested=args.sample, duplicate_cos=args.duplicate_cos,
                  batch_size=args.batch_size, source=package_sources('probe_edit_pairs.py', 'paired.py', 'encoder.py', 'model.py'),
                  selected=[[a.key, b.key] for a, b in pairs])
    dest = root / runs['paired'] / 'analysis/sr_lka' / f'val-edit-pairs-n{args.sample}'
    width = args.batch_size // 2
    with stage_directory(dest, config, args.clean, rank):
        pending = [(a, b) for a, b in shards(len(pairs), width, rank, world)
                   if not shard_file(dest / 'scores', a, b, 'json').is_file()]
        if pending:
            model = FrozenReadout(args.model_path, params['layer']).to(device).eval()
            heads = {}
            for key, state in adapters.items():
                head = SRLKA(model.hidden_size, params['dim'], params['basis_rank'], 'full')
                head.load_state_dict(state['weights']['adapter'])
                heads[key] = head.to(device).eval()
            cal = cal.to(device)
            for a, b in tqdm(pending, desc='Score validation edit pairs', disable=rank != 0):
                result = score_pairs(pairs[a:b], images, bench, model, heads, cal, params['basis_rank'])
                write_json(shard_file(dest / 'scores', a, b, 'json'), result)
        synchronize()
        if rank == 0:
            rows = [row for a, b in shards(len(pairs), width)
                    for row in read_json(shard_file(dest / 'scores', a, b, 'json'))]
            if [r['ids'] for r in rows] != config['selected']:
                raise ValueError('Diagnostic shard IDs differ from the seeded sample')
            ranks = {k: official_top1(root / run / 'eval/sr_lka/val/all', bench, hashes[k], identity)
                     for k, run in runs.items()}
            ranks['base'] = official_top1(root / 'main/eval/base/val/all', bench, None, identity)
            scores, comparisons = summarize(rows, ranks)
            write_json(dest / 'summary.json', dict(coverage=coverage, methods=scores, comparisons=comparisons,
                       interpretation='Validation diagnostic only. One sampled pair per eligible reference. Columns and rows follow the two annotated targets and edits. A direction wins at a strictly positive own-minus-other margin. Branch margins add algebraically within that score and do not measure causal effects. Unknown acceptable alternatives may remain. Intervals resample paired references conditional on the trained heads.'))
            print(f'{args.dataset} | {len(rows)} references | paired minus control:', comparisons['paired_minus_control'],
                  f'| {dest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['cirr', 'fashioniq'], required=True)
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--control-run', default='lk_control')
    parser.add_argument('--paired-run', default='lk_paired')
    parser.add_argument('--sample', type=int, default=512)
    parser.add_argument('--duplicate-cos', type=float, default=.95)
    parser.add_argument('--batch-size', type=int, default=8, help='Maximum query rows per Qwen pass, in whole pairs.')
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    if (args.sample < 1 or args.batch_size < 2 or args.batch_size % 2 or not 0 <= args.duplicate_cos <= 1
            or args.control_run == args.paired_run
            or any(Path(k).name != k or k in {'', '.', '..'} for k in [args.control_run, args.paired_run])):
        parser.error('Use distinct run names, a positive sample count, a cosine in [0,1] and a positive even batch size')
    with distributed() as worker:
        probe(args, *worker)


if __name__ == '__main__':
    main()
