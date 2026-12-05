"""Verify the fixed full-gallery DINO ridge fusion against the official raw-image run."""

import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, write_json)
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.location import LocationEncoder
from sr_lka.platonic.transfer import dino_cache, load_dino, native_stage


def official_gallery(bench, root, config, hidden):
    matches = [p.parent for p in root.glob('*/config.json') if read_json(p) == config['gallery']]
    if len(matches) != 1:
        raise ValueError(f'Expected one matching published gallery in {root}, found {len(matches)}')
    names = list(bench.image_paths)
    parts = []
    for a, b in shards(len(names), max(32, config['batch_size'])):
        path = shard_file(matches[0], a, b, 'pt')
        part = load_tensor(path)
        x = part['features']
        if (part['ids'] != names[a:b] or x.shape != (b - a, hidden) or x.dtype != torch.float32
                or not x.isfinite().all()):
            raise ValueError(f'Invalid published gallery shard: {path}')
        parts.append(x)
    return torch.cat(parts)


def query_cache(args, bench, official, adapter, dest, rank, world, device):
    config = {}
    root = Path(__file__).resolve().parents[2]
    if rank == 0:
        data = replace(bench, galleries=bench.index_galleries or bench.galleries)
        image_signature = gallery_inputs(data, args.data_root)
        combined = hashlib.sha256((inputs_signature(args, bench) + image_signature).encode()).hexdigest()
        if (official['inputs'] != combined or image_signature != official['gallery']['images']
                or official['base_model'] != model_signature(args.model_path)
                or digest_file(adapter) != official['adapter_sha256']):
            raise ValueError('Checkpoint, dataset, or image files differ from the published native run')
        encoder_files = ('model.py', 'sr_lka/encoder.py', 'sr_lka/model.py', 'sr_lka/location.py', 'sr_lka/dual_view.py')
        config = dict(dataset=args.dataset, inputs=combined, adapter=official['adapter_sha256'],
                      base_model=official['base_model'], batch_size=official['batch_size'],
                      source={f: digest_file(root / f) for f in encoder_files}, torch=str(torch.__version__),
                      device=torch.cuda.get_device_name(device))
    batch = official['batch_size']
    # The published cache records the GPU model name and the torch version.  Those two entries say
    # nothing about the encoded vectors, and re-encoding on another card shifts the native ranking,
    # so a cache whose other fields all match is reused as it stands instead of being rebuilt.
    manifest = dest / "config.json"
    volatile = {'device', 'torch'}
    if not args.clean_queries and manifest.is_file():
        stored = read_json(manifest)
        if ({k: v for k, v in stored.items() if k not in volatile}
                == {k: v for k, v in config.items() if k not in volatile}):
            config = stored
    with stage_directory(dest, config, args.clean_queries, rank):
        needed = [(a, b) for a, b in shards(len(bench.queries), batch, rank, world)
                  if not shard_file(dest, a, b, 'pt').is_file()]
        if needed:
            ckpt = load_tensor(adapter)
            params = ckpt['model_args']
            if params['architecture'] != 'target_location' or params['variant'] != 'native' or ckpt['dataset'] != args.dataset:
                raise ValueError('Expected the original native target-location model')
            model = LocationEncoder(args.model_path, **params)
            model.load_adapter_state(ckpt['weights'])
            model.to(device).eval()
            for a, b in tqdm(needed, desc=f'Re-encode original {args.dataset} queries', disable=rank != 0):
                rows = bench.queries[a:b]
                vec = model.encode_query([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
                if not vec.isfinite().all() or vec[:, -1].ne(0).any():
                    raise ValueError(f'Invalid raw query vector at {a}')
                save_tensor(shard_file(dest, a, b, 'pt'), dict(ids=[q.key for q in rows], features=vec.float().cpu()))


@torch.inference_mode()
def score(args, bench, official, metric_file, adapter, output, device):
    ds = args.dataset
    folder = output / 'fixed_ridge'
    maps_dir = args.runs / '_checks/platonic_full_gallery' / ds
    maps_config = read_json(maps_dir / 'config.json')
    if (maps_config['dataset'] != ds or maps_config['adapter'] != digest_file(adapter)
            or maps_config['ridge_penalty'] != .1 or maps_config['dino_weight'] != .25
            or maps_config['dino'] != {s: digest_file(dino_cache(args, s)) for s in ('train', 'val')}):
        raise ValueError('Ridge map metadata differs from the selected full-gallery experiment')
    config = dict(protocol=PROTOCOL, source=digest_file(Path(__file__)), official=digest_file(metric_file),
                  query_cache=digest_file(output / 'queries/config.json'), maps=digest_file(maps_dir / 'maps.pt'),
                  dino=maps_config['dino'], dino_weight=.25)
    with stage_directory(folder, config, args.clean, 0):
        if (folder / 'summary.json').exists():
            print(read_json(folder / 'summary.json'), flush=True)
            return
        weights = load_tensor(maps_dir / 'maps.pt')
        ridge = weights['ridge'].to(device)
        gain = float(weights['ridge_gain'])
        if ridge.shape[0] != 1024 or not math.isfinite(gain) or gain <= 0:
            raise ValueError('Invalid published train-only ridge map')
        gallery = official_gallery(bench, metric_file.parents[1] / 'gallery_cache', official, ridge.size(1) + 1)
        names = list(bench.image_paths)
        dino = load_dino(args, 'val', SimpleNamespace(bench=bench, names=names, images=gallery))
        dino = (dino - weights['dcenter']).numpy()
        position = {name: i for i, name in enumerate(names)}
        scopes = {c: [position[name] for name in cols] for c, cols in bench.galleries.items()}
        indices = {c: {name: i for i, name in enumerate(cols)} for c, cols in bench.galleries.items()}
        galleries = {c: normalized_features(gallery[ix]) for c, ix in scopes.items()}
        candidates = {c: dino[ix] for c, ix in scopes.items()}
        norms = gallery.norm(dim=1).numpy()
        if np.max(np.abs(norms - math.sqrt(2))) > 2e-5:
            raise ValueError('The published gallery is not the constant-norm native location representation')
        outputs = dict(native=[], ridge=[])
        archived, mismatch = [], []
        batch = official['batch_size']
        for a, b in tqdm(shards(len(bench.queries), batch), desc='Verify official gallery rankings'):
            rows = bench.queries[a:b]
            part = load_tensor(shard_file(output / 'queries', a, b, 'pt'))
            vec = part['features']
            if part['ids'] != [q.key for q in rows] or vec.shape != (b-a, gallery.size(1)) or vec[:, -1].ne(0).any():
                raise ValueError(f'Incorrect raw query identities or dimensions at {a}')
            query = normalized_features(vec)
            # DINO predicts the unpadded, unnormalized native gallery channels. Divide its
            # scores by the same constant gallery norm used by the official unit-Qwen index.
            dq = (torch.from_numpy(query[:, :-1]).to(device) @ ridge.T).cpu().numpy()
            records = {arm: [None] * len(rows) for arm in outputs}
            for cat in dict.fromkeys(q.category for q in rows):
                which = [i for i, q in enumerate(rows) if q.category == cat]
                base = query[which] @ galleries[cat].T
                fused = base + (.25 * gain / math.sqrt(2)) * (dq[which] @ candidates[cat].T)
                for arm, scores in (('native', base), ('ridge', fused)):
                    for i, sample in zip(which, scores):
                        records[arm][i] = rank_query(rows[i], bench.galleries[cat], sample, indices[cat])
            saved = read_json(shard_file(metric_file.parent / 'rankings', a, b, 'json'))
            if [r['key'] for r in saved] != [q.key for q in rows]:
                raise ValueError(f'Official ranking shard disagrees with the validation order at {a}')
            for old, new in zip(saved, records['native']):
                if old != new:
                    mismatch.append(dict(key=old['key'], official=old, recomputed=new))
            archived.extend(saved)
            for arm in outputs:
                outputs[arm].extend(records[arm])
        published = read_json(metric_file)
        if summarize(ds, archived)['metrics'] != published['metrics']:
            raise ValueError('Official ranking records do not produce the published validation scores')
        write_json(folder / 'parity_differences.json', mismatch)
        for arm, ranks in outputs.items():
            write_json(folder / f'ranks_{arm}.json', ranks)
        result = dict(protocol=PROTOCOL, official=published['metrics'], raw_baseline=summarize(ds, outputs['native']),
                      fixed_ridge=summarize(ds, outputs['ridge']), query_rows=len(archived), mismatched_rows=len(mismatch),
                      gallery_norm_range=[float(norms.min()), float(norms.max())], train_gain=gain,
                      raw_minus_official=effects(bench, outputs['native'], archived),
                      ridge_minus_raw=effects(bench, outputs['ridge'], outputs['native']),
                      ridge_minus_official=effects(bench, outputs['ridge'], archived),
                      cutoff_changes=paired_cutoffs(ds, outputs['native'], outputs['ridge']))
        write_json(folder / 'summary.json', result)
        print(result, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, 'val')
    stage = native_stage(args)
    metric_file = stage.parents[1] / 'eval/sr_lka/val/all/metrics.json'
    official = read_json(metric_file.parent / 'config.json')
    info = read_json(metric_file)
    if (info['partial'] or info['protocol'] != PROTOCOL or info['scope_sha256'] != scope_signature(bench)
            or info['queries'] != len(bench.queries) or official['mode'] != 'sr_lka' or official['split'] != 'val'):
        raise ValueError('Unexpected scope or protocol of the raw-image evaluation')
    output = args.runs / '_checks/platonic_raw' / args.dataset
    query_cache(args, bench, official, stage / 'adapter.pt', output / 'queries', rank, world, device)
    return bench, official, metric_file, stage / 'adapter.pt', output, device


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('cirr', 'fashioniq'))
    parser.add_argument('--runs', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--dino-root', type=Path)
    parser.add_argument('--clean-queries', action='store_true')
    parser.add_argument('--clean', action='store_true', help='Rebuild derived ranking outputs.')
    parser.add_argument('--encode-only', action='store_true')
    args = parser.parse_args()
    with distributed() as (rank, world, device):
        material = run(args, rank, world, device)
    if rank == 0 and not args.encode_only:
        score(args, *material)
