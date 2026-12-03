"""Measure how much the fitted raw location head uses a candidate's own visual evidence."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from metrics import scope_signature
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.complementary_views import base_view, coordinates
from sr_lka.experiments.conditional_density import ConditionalTarget
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.experiments.vision_view import load_views
from sr_lka.features import load_tensor


def nearby_swaps(replay, columns):
    """Make disjoint pairs within the official pool, using only the native image vectors."""
    generator = np.random.default_rng(42)
    perm = np.arange(len(replay.names))
    for group in columns:
        pool = np.array(group)
        x = replay.images[pool]
        # Exact neighbor search, bounded memory. Random order avoids privileging early image IDs.
        neighbors = torch.cat([(v @ x.T).topk(min(65, len(x)), dim=1).indices.cpu()
                               for v in x.split(256)]).numpy()
        available = np.ones(len(pool), dtype=bool)
        for i in generator.permutation(len(pool)):
            if not available[i]:
                continue
            available[i] = False
            peers = neighbors[i][available[neighbors[i]]]
            if len(peers):
                j = peers[0]
                perm[pool[i]], perm[pool[j]] = pool[j], pool[i]
                available[j] = False
    return torch.from_numpy(perm).to(replay.images.device)


@torch.no_grad()
def run(args):
    dataset = args.dataset
    root = args.runs / '_checks'
    stage = root / 'upgrade_complement' / dataset
    text_root = root / 'upgrade_text_view' / dataset
    visual = root / 'upgrade_vision' / dataset / 'features/val'
    weights = stage / 'raw/checkpoint.pt'
    text_weights = text_root / 'both/checkpoint.pt'
    dest = root / 'upgrade_visual_swap' / dataset
    cfg = dict(seed=42, dataset=dataset, source=digest_file(Path(__file__)), head=digest_file(weights),
               axes=digest_file(stage / 'axes.pt'), dual=digest_file(text_weights), neighbors=64)
    with stage_directory(dest, cfg, args.clean, 0):
        replay = load_replay(dataset, 'val', args.runs, args.data_root, torch.device('cuda:0'))
        signature = read_json(args.runs / dataset / 'sr_lka_tokens/train/sr_lka/config.json')['base_model']
        vc = read_json(visual / 'config.json')
        if vc['scope'] != scope_signature(replay.bench) or vc['base_model'] != signature:
            raise ValueError('The image rows do not match the validation gallery')
        dev = replay.images.device
        text = frozen_text(args.model_path, replay.bench, text_root / 'text_cache/val', signature, dev)
        dual_cfg = read_json(text_root / 'both/config.json')
        dual = TextViewHead(2048, dual_cfg['rank']).to(dev)
        dual.load_state_dict(load_tensor(text_weights)['head'])
        q, x = base_view(replay, text, dual, dual_cfg['beta'])
        basis = {k: v.to(dev) for k, v in load_tensor(stage / 'axes.pt').items()}
        means, regions = load_views(visual, replay)
        del regions
        z = coordinates(replay.images, means.squeeze(1), basis, 'raw')
        width = z.size(1)
        model = ConditionalTarget(2048, width).to(dev)
        model.load_state_dict(load_tensor(weights)['model'])
        inp = torch.cat((F.normalize(replay.edit, dim=1) * math.sqrt(2048),
                         text * math.sqrt(2048), z[replay.refs]), 1)
        mu = model.mean(F.gelu(model.edit(inp))) * (.1 / math.sqrt(width))
        indices = {name: i for i, name in enumerate(replay.names)}
        # A FashionIQ ID can occur in more than one category. Pair only images with
        # identical official memberships, so each replacement belongs to every required pool.
        memberships = defaultdict(list)
        for category, names in replay.bench.galleries.items():
            for name in names:
                memberships[indices[name]].append(category)
        groups = defaultdict(list)
        for idx, cats in memberships.items():
            groups[tuple(cats)].append(idx)
        pools = list(groups.values())
        unique = list(memberships)
        perm = nearby_swaps(replay, pools)
        swapped = perm[unique] != torch.tensor(unique, device=dev)
        summary = dict(candidates=len(unique), swapped=int(swapped.sum()),
                       paired_cosine=float((replay.images[unique][swapped] *
                                            replay.images[perm[unique]][swapped]).sum(1).mean()))
        reference = read_json(stage / 'raw/ranks.json')
        for arm, v in [('own', z[:, width//2:]), ('nearby', z[perm, width//2:]),
                       ('muted', torch.zeros_like(z[:, width//2:]))]:
            candidate = torch.cat((z[:, :width//2], v), 1)
            ranks = []
            stats = score_replay(replay, lambda ids: q[ids] @ x.T + mu[ids] @ candidate.T, records=ranks)
            if arm == 'own' and max(abs(stats['metrics'][k] - value) for k, value in
                                    read_json(stage / 'summary.json')['raw']['metrics'].items()) > .06:
                raise ValueError('Unmodified visual rows do not reproduce the raw location head')
            summary[arm] = dict(**stats, changes=paired_cutoffs(dataset, reference, ranks))
            write_json(dest / f'{arm}_ranks.json', ranks)
        write_json(dest / 'summary.json', summary)
        print(dataset, {k: v['metrics'] for k, v in summary.items() if isinstance(v, dict)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['fashioniq', 'cirr'], required=True)
    parser.add_argument('--runs', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--clean', action='store_true')
    run(parser.parse_args())
