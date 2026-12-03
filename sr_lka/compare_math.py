"""Compare frozen mathematical readouts on a grouped train holdout or the complete official val."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import PROTOCOL, scope_signature, summarize as benchmark_metrics
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.cache import _ranges
from sr_lka.contrastive_subspace import contrastive_predictions
from sr_lka.local_readout import local_readout
from sr_lka.probe_geometry import SEED, read_rows, summarize as bootstrap_means
from sr_lka.probe_readout import RidgeDesign, read_query_states, reference_split, retrieval, shuffle_by_category
from sr_lka.provenance import package_sources
from sr_lka.spectral_predictable import predict as spectral_predictions
from sr_lka.summarize_experiments import ENDPOINTS, paired_effect


MATCHED = {'real_text': 'shuffled_text', 'predictable_gev': 'target_residual_pca',
           'contrastive_pca': 'edit_pca', 'local_reference': 'local_random',
           'sphere_transfer': 'chord_transfer'}


def direction_predictions(bench, fit, evaluation, q, ref, text, target_fit, images, names, rng, rank, ridge):
    from sr_lka.sphere_transfer import sphere_predictions

    n = len(fit)
    ref_ids = [row.reference for row in [*fit, *evaluation]]
    context = torch.cat((q, ref), dim=1)
    design = RidgeDesign(context[:n], ridge)
    response = target_fit - q[:n]
    fitted_base, next_base = design.predict(response, context[n:], rank)
    baseline = q[n:] + next_base
    fit_y = response - fitted_base
    predictions = dict(frozen_base=q[n:], edit_extrapolation=2*q[n:] - ref[n:], query_reference=baseline)
    fit_text = text[:n]
    eval_text = text[n:]
    fit_expected, eval_expected = design.predict(fit_text, context[n:])
    fit_x = fit_text - fit_expected
    eval_x = eval_text - eval_expected
    correction = RidgeDesign(fit_x, ridge).predict(fit_y, eval_x, rank)[1]
    predictions['real_text'] = baseline + correction

    fit_order = shuffle_by_category(fit, rng)
    eval_order = shuffle_by_category(evaluation, rng)
    permuted = fit_text[fit_order]
    fit_null, eval_null = design.predict(permuted, context[n:])
    null = RidgeDesign(permuted - fit_null, ridge).predict(fit_y, eval_text[eval_order] - eval_null, rank)[1]
    predictions['shuffled_text'] = baseline + null
    metadata = dict(shuffle_fit_fixed=sum(i == j for i, j in enumerate(fit_order)),
                    shuffle_evaluation_fixed=sum(i == j for i, j in enumerate(eval_order)),
                    gev_shrinkage=0.1, gev_grouped_folds=2)
    predictions.update(spectral_predictions(q, ref, text, target_fit, n, rank, ridge, reference_ids=ref_ids))
    contrast, metadata['contrastive'] = contrastive_predictions(
        bench, fit, images, names, fit_x, eval_x, fit_y, baseline, rank=rank, ridge=ridge)
    predictions.update(contrast)
    local, metadata['local'] = local_readout(ref[:n], ref[n:], fit_x, eval_x, fit_y, baseline)
    predictions.update(local)
    sphere, metadata['sphere'] = sphere_predictions(q, ref, text, target_fit, n)
    predictions.update(sphere)
    return predictions, metadata


def comparisons(arms):
    pairs = [(a, 'query_reference') for a in arms if a != 'query_reference']
    pairs += list(MATCHED.items()) + [(a, 'frozen_base') for a in ('sphere_transfer', 'chord_transfer')]
    return list(dict.fromkeys(pairs))


def score_holdout(bench, rows, predictions, image_names, images, target, dest):
    scores, counts = retrieval(bench, image_names, images, rows, predictions, target)
    # This split contains exactly one query per reference. Resampling queries is reference resampling.
    metrics = {key: bootstrap_means([v])['metrics'] for key, v in scores.items()}
    effects = {}
    for a, b in comparisons(scores):
        diff = {key: value - scores[b][key] for key, value in scores[a].items()}
        effects[f'{a}_minus_{b}'] = bootstrap_means([diff])['metrics']
    write_json(dest / 'ranks.json', {key: v['rank'].tolist() for key, v in scores.items()})
    return metrics, effects, counts


def score_val(bench, predictions, eval_images, dest):
    from sr_lka.math_val_cache import rank_vectors

    metrics, hits = {}, {}
    for key, vec in tqdm(predictions.items(), desc='Rank full validation galleries', unit='arm'):
        rank_file = dest / 'rankings' / f'{key}.json'
        if not rank_file.is_file():
            write_json(rank_file, rank_vectors(bench, vec, eval_images))
        records = read_json(rank_file)
        if [(r['key'], r['category']) for r in records] != [(q.key, q.category) for q in bench.queries]:
            raise ValueError(f'Saved validation rankings have different query IDs for {key}')
        metrics[key] = benchmark_metrics(bench.dataset, records)
        hits[key] = np.array([[r[field] <= k for _, field, k in ENDPOINTS[bench.dataset]]
                              for r in records], dtype=np.int8)
    names = [k for k, _, _ in ENDPOINTS[bench.dataset]]
    names.append(f"mean({','.join(names)})")
    effects = {}
    for a, b in tqdm(comparisons(hits), desc='Bootstrap paired references'):
        effect = paired_effect(bench.queries, hits[a] - hits[b], 2000, names)
        for key in names:
            delta = metrics[a]['metrics'][key] - metrics[b]['metrics'][key]
            if not np.isclose(effect[key]['delta_pp'], delta, atol=1e-8):
                raise ValueError(f'Paired difference disagrees with {key} for {a} and {b}')
        effects[f'{a}_minus_{b}'] = effect
    return metrics, effects, {k: len(v) for k, v in bench.galleries.items()}


@torch.inference_mode()
def compare(args):
    base = args.output_root / args.dataset / 'main'
    cache = base / 'cache/sr_lka/layer-28/all'
    identity = read_json(cache / 'config.json')
    if identity['kind'] != 'sr_lka_raw' or identity['layer'] != 28:
        raise ValueError('Expected the native layer-28 training cache')
    train = load_split(args.data_root, args.dataset, 'train', show_progress=True)
    if args.fit_all:
        selected = list(range(len(train.queries)))
        nfit, rng = len(selected), random.Random(SEED)
    else:
        selected, nfit, rng = reference_split(train.queries, args.fit, args.heldout)
    fit = [train.queries[i] for i in selected[:nfit]]
    if args.scope == 'val':
        selected = selected[:nfit]
        eval_bench = load_split(args.data_root, args.dataset, 'val', show_progress=True)
        evaluation = eval_bench.queries
    else:
        evaluation = [train.queries[i] for i in selected[nfit:]]
    shared_refs = {row.reference for row in fit} & {row.reference for row in evaluation}
    if args.scope == 'train-holdout' and shared_refs:
        raise ValueError('The grouped training holdout contains a fitting reference')
    if not 1 <= args.rank <= min(nfit-2, identity['hidden_size']):
        raise ValueError('Requested rank exceeds the fit sample size or hidden dimension')
    config = dict(dataset=args.dataset, scope=args.scope, seed=SEED, fit_all=args.fit_all, rank=args.rank,
                  ridge=args.ridge, fit_queries=[q.key for q in fit], evaluation_queries=[q.key for q in evaluation],
                  fit_references=len({q.reference for q in fit}), evaluation_references=len({q.reference for q in evaluation}),
                  shared_reference_ids=len(shared_refs), official_train_queries=train.total_queries,
                  train_cache=digest_file(cache / 'config.json'),
                  device=args.device, source=package_sources('compare_math.py', 'probe_readout.py', 'probe_geometry.py',
                      'spectral_predictable.py', 'contrastive_subspace.py', 'local_readout.py', 'sphere_transfer.py',
                      'summarize_experiments.py'))
    fit_label = 'all' if args.fit_all else str(args.fit)
    label = f'{args.scope}-fit{fit_label}-rank{args.rank}-ridge{args.ridge:g}'
    if args.scope == 'train-holdout' and args.heldout != 1024:
        label += f'-held{args.heldout}'
    dest = base / 'analysis/sr_lka/math-directions' / label
    if args.scope == 'val':
        config.update(protocol=PROTOCOL, scope_sha256=scope_signature(eval_bench),
                      val_cache=digest_file(base / 'analysis/sr_lka/math-val-features/config.json'))
        config['source'].update(package_sources('math_val_cache.py'))
    with stage_directory(dest, config, args.clean, 0):
        if (dest / 'summary.json').is_file():
            print(f'Completed comparison: {dest}', flush=True)
            return
        names = list(dict.fromkeys(name for row in train.queries for name in (row.reference, row.target)))
        lookup = {name: i for i, name in enumerate(names)}
        width, hidden = identity['batch_size'], identity['hidden_size']
        images = read_rows(cache / 'image_summaries', 'embedding', names, list(range(len(names))),
                           _ranges(len(names), width), (hidden,))
        images = F.normalize(images.to(args.device), dim=-1)
        q, text, empty = read_query_states(cache / 'raw/queries', train.queries, selected, width, hidden)
        ref = images[[lookup[train.queries[i].reference] for i in selected]]
        if args.scope == 'val':
            from sr_lka.math_val_cache import load_val_features
            raw_val, eval_text, eval_images, val_metadata = load_val_features(args.output_root, args.dataset, eval_bench)
            q, text = torch.cat((q, raw_val)), torch.cat((text, eval_text))
            eval_ref = torch.stack([torch.as_tensor(eval_images[row.reference]) for row in evaluation])
            ref = torch.cat((ref, F.normalize(eval_ref.to(args.device), dim=1)))
        q, text = F.normalize(q.to(args.device), dim=1), text.to(args.device)
        target_fit = images[[lookup[row.target] for row in fit]]
        predictions, metadata = direction_predictions(train, fit, evaluation, q, ref, text, target_fit,
                                                      images, names, rng, args.rank, args.ridge)
        if args.scope == 'val':
            # The official native evaluator performs its own FP32 normalization, starting from the BF16 readout.
            predictions['frozen_base'] = raw_val
            metrics, effects, gallery = score_val(eval_bench, predictions, eval_images, dest)
            if metrics['frozen_base'] != val_metadata['result']:
                raise ValueError('Official frozen Base replay differs from the verified validation cache')
            metadata['val_cache_parity'] = val_metadata['parity']
        else:
            held_targets = images[[lookup[row.target] for row in evaluation]]
            metrics, effects, gallery = score_holdout(train, evaluation, predictions, names, images, held_targets, dest)
        metadata['empty_training_text_query_ids'] = empty
        write_json(dest / 'summary.json', dict(dataset=args.dataset, scope=args.scope, nfit=nfit,
                   evaluated=len(evaluation), gallery=gallery, metrics=metrics, comparisons=effects, metadata=metadata))
        print(f'Wrote {dest / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['cirr', 'fashioniq'])
    parser.add_argument('--scope', required=True, choices=['train-holdout', 'val'])
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--fit', type=int, default=4096)
    parser.add_argument('--heldout', type=int, default=1024)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--ridge', type=float, default=1.0)
    parser.add_argument('--fit-all', action='store_true', help='Fit every training annotation for full val scoring.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    if ((args.fit_all and args.scope != 'val') or args.fit < 4 or args.heldout < 1 or args.rank < 1
            or not np.isfinite(args.ridge) or args.ridge <= 0):
        parser.error('Require fit >= 4, heldout/rank/ridge > 0, and use --fit-all only for val')
    compare(args)


if __name__ == '__main__':
    main()
