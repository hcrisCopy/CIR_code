"""Apply a frozen retrieval head trained on one benchmark to the other benchmark's unmodified val."""

import argparse
from pathlib import Path

import torch

from data import load_split
from gallery_cache import shards
from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.math_val_cache import load_val_features
from sr_lka.probe_whitening import score
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, paired_effect
from sr_lka.train_math_head import RetrievalHead


@torch.inference_mode()
def compare(args):
    target = args.dataset
    other = 'cirr' if target == 'fashioniq' else 'fashioniq'
    bench = load_split(args.data_root, target, 'val')
    root = args.output_root
    q, text, images, val = load_val_features(root, target, bench)
    if val['parity'] != 'equal_metrics' or val['differing_query_records']:
        raise ValueError('This diagnostic requires parity with the independent native Base rankings')
    weights = {ds: root / ds / args.head / 'train/math_head/adapter.pt' for ds in [target, other]}
    val_dir = root / target / args.head / 'eval/math_head/val/all'
    local_config = read_json(val_dir / 'config.json')
    if local_config['adapter_sha256'] != digest_file(weights[target]) or local_config['protocol'] != PROTOCOL:
        raise ValueError('Local head identity or validation protocol differs')
    dest = root / target / 'main/analysis/sr_lka/cross-dataset' / args.head
    identity = dict(weights={ds: digest_file(p) for ds, p in weights.items()}, head=args.head,
                    val_scope=scope_signature(bench), val_features=val['config_sha256'],
                    protocol=PROTOCOL, source=package_sources('probe_cross_dataset.py','probe_whitening.py',
                    'math_val_cache.py','train_math_head.py','summarize_experiments.py'))
    with stage_directory(dest, identity, False, 0):
        if (dest / 'summary.json').is_file():
            return
        refs = torch.stack([images[row.reference] for row in bench.queries])
        metrics, hits = {}, {}
        metrics['base'], hits['base'] = score(bench, q, images, dest / 'base')
        for ds, path in weights.items():
            state = torch.load(path, map_location='cpu', weights_only=True)
            if state['dataset'] != ds or state['base_model'] != val['gallery']['base_model'] or state['layer'] != 28:
                raise ValueError(f'Incompatible {ds} checkpoint')
            model = RetrievalHead(state['hidden'], state['width'], state['structure']).to(args.device).eval()
            model.load_state_dict(state['head'])
            batches = [model(q[a:b].to(args.device), refs[a:b].to(args.device), text[a:b].to(args.device)).cpu()
                       for a, b in shards(len(q), 256)]
            metrics[ds], hits[ds] = score(bench, torch.cat(batches), images, dest / ds)
        local = read_json(val_dir / 'metrics.json')
        if any(local[k] != value for k, value in metrics[target].items()) or metrics['base'] != val['result']:
            raise ValueError('Same-dataset control did not reproduce recorded validation metrics')
        labels = [name for name, _, _ in ENDPOINTS[target]]
        labels.append(f"mean({','.join(labels)})")
        effects = {f'{other}_minus_{key}': paired_effect(bench.queries, hits[other] - hits[key], 2000, labels)
                   for key in ('base', target)}
        write_json(dest / 'summary.json', dict(val_dataset=target, training_datasets=list(weights), split='val',
                   queries=len(q), metrics=metrics, comparisons=effects))
        print(target, {name: result['metrics'][labels[-1]] for name,result in metrics.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['cirr', 'fashioniq'])
    parser.add_argument('--head', default='math_plane_gallery', choices=['math_plane_gallery', 'math_competition_visual'])
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    compare(parser.parse_args())
