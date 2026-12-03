"""Test source-relative agreement on top of the frozen two-view target-location score."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.complementary_views import base_view, coordinates
from sr_lka.experiments.conditional_density import ConditionalTarget
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.experiments.vision_view import load_views
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


def location(model, features):
    return model.mean(F.gelu(model.edit(features)))


@torch.no_grad()
def prepare(args, split, signature, basis, dual, beta):
    device = torch.device('cuda:0')
    replay = load_replay(args.dataset, split, args.runs, args.data_root, device)
    checks = args.runs / '_checks'
    cache = checks / 'upgrade_vision' / args.dataset / 'features' / split
    cfg = read_json(cache / 'config.json')
    if cfg['scope'] != scope_signature(replay.bench) or cfg['base_model'] != signature:
        raise ValueError('Unexpected visual cache')
    mean, regions = load_views(cache, replay)
    del regions
    z = coordinates(replay.images, mean.squeeze(1), basis, 'raw')
    text = frozen_text(args.model_path, replay.bench, checks / 'upgrade_text_view' / args.dataset /
                       'text_cache' / split, signature, device)
    base = base_view(replay, text, dual, beta)
    scale = math.sqrt(replay.edit.size(1))
    inp = torch.cat((F.normalize(replay.edit, dim=1) * scale, text * scale, z[replay.refs]), 1)
    return replay, z, inp, base


def ref_partition(replay):
    unique = torch.unique(replay.refs.cpu(), sorted=True)
    order = torch.randperm(len(unique), generator=torch.Generator().manual_seed(42))
    held = unique[order[:max(1, len(order) // 10)]].to(replay.refs.device)
    mask = torch.isin(replay.refs, held)
    return (~mask).nonzero().flatten(), mask.nonzero().flatten()


def location_score(mu, z, base, ids):
    return base[0][ids] @ base[1].T + (.1 / math.sqrt(z.size(1))) * (mu @ z.T)


def fit(train, fit_ids, output):
    replay, z, inp, base = train
    torch.manual_seed(42)
    model = ConditionalTarget(replay.images.size(1), z.size(1)).to(z.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    folder = output / 'calibration_fit'
    path = folder / 'checkpoint.pt'
    history = []
    if path.exists():
        state = load_tensor(path)
        model.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        history = state['history']
    for epoch in range(len(history), 12):
        order = torch.randperm(len(fit_ids), generator=torch.Generator().manual_seed(42 + epoch))
        total = z.new_zeros(())
        for ids in tqdm(fit_ids[order].split(256), desc=f'Calibration refit epoch {epoch + 1}', leave=False):
            score = location_score(location(model, inp[ids]), z, base, ids)
            loss = replay.objective.loss_from_scores(score, ids, .05)
            opt.zero_grad(set_to_none=True)
            (loss / len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        history.append(dict(epoch=epoch + 1, loss=float(total) / len(order)))
        save_tensor(path, dict(head=model.state_dict(), opt=opt.state_dict(), history=history))
    plot_loss(history, folder / 'loss.png')
    return model.eval()


def length_scale(train, mu, ids):
    replay, z, _, _ = train
    # The head was fitted using inner products. Recover target-coordinate units by least squares on train.
    pred, actual = mu[ids], z[replay.objective.target[ids]]
    return float(((pred * actual).sum() / pred.square().sum()).clamp_min(0))


def direction_score(mu, z, ref, scale):
    change = F.normalize(scale * mu - ref, dim=1)
    numerator = change @ z.T - (change * ref).sum(1, keepdim=True)
    distance_sq = z.square().sum(1)[None, :] + ref.square().sum(1, keepdim=True) - 2 * (ref @ z.T)
    return numerator / distance_sq.clamp_min(1e-8).sqrt()


def run(args):
    checks = args.runs / '_checks'
    ds, device = args.dataset, torch.device('cuda:0')
    raw = checks / 'upgrade_complement' / ds
    dual_dir = checks / 'upgrade_text_view' / ds / 'both'
    dual_cfg = read_json(dual_dir / 'config.json')
    stage = args.runs / ds / 'sr_lka_tokens/train/sr_lka'
    signature = read_json(stage / 'config.json')['base_model']
    grid = [0., .025, .05, .1, .2]
    dest = checks / 'upgrade_source_direction' / ds
    cfg = dict(dataset=ds, seed=42, holdout='10% training reference IDs', calibration='training holdout InfoNCE',
               grid=grid, epochs=12, scale='least-squares slope on fit targets', source=digest_file(Path(__file__)),
               location=digest_file(raw / 'raw/checkpoint.pt'), axes=digest_file(raw / 'axes.pt'),
               dual=digest_file(dual_dir / 'checkpoint.pt'), base_model=signature)
    with stage_directory(dest, cfg, args.clean, 0):
        if (dest / 'summary.json').is_file():
            return
        basis = {k: v.to(device) for k, v in load_tensor(raw / 'axes.pt').items()}
        dual = TextViewHead(2048, dual_cfg['rank']).to(device).eval()
        dual.load_state_dict(load_tensor(dual_dir / 'checkpoint.pt')['head'])
        train = prepare(args, 'train', signature, basis, dual, dual_cfg['beta'])
        fit_ids, held = ref_partition(train[0])
        anchor = fit(train, fit_ids, dest)
        with torch.no_grad():
            r, z, feats, base = train
            mu = location(anchor, feats)
            slope = length_scale(train, mu, fit_ids)
            loss = z.new_zeros(len(grid), dtype=torch.float64)
            for ids in held.split(128):
                old = location_score(mu[ids], z, base, ids)
                dot = direction_score(mu[ids], z, z[r.refs[ids]], slope)
                for j, a in enumerate(grid):
                    loss[j] += r.objective.loss_from_scores(old + a * dot, ids, .05)
            rates = (loss / len(held)).tolist()
            alpha = grid[rates.index(min(rates))]
            model = ConditionalTarget(r.images.size(1), z.size(1)).to(device).eval()
            model.load_state_dict(load_tensor(raw / 'raw/checkpoint.pt')['model'])
            final_slope = length_scale(train, location(model, feats), torch.arange(len(mu), device=device))
        calibration = dict(grid=grid, held_nll=rates, selected=alpha, held_scale=slope, final_scale=final_slope,
                           fit_queries=len(fit_ids), held_queries=len(held), held_references=int(r.refs[held].unique().numel()),
                           upstream_heads='trained on all training queries')
        write_json(dest / 'calibration.json', calibration)
        del train, r, z, feats, base, mu, anchor
        with torch.no_grad():
            val, z, feats, base = prepare(args, 'val', signature, basis, dual, dual_cfg['beta'])
            mu = location(model, feats)
            def scores(ids):
                return (location_score(mu[ids], z, base, ids)
                        + alpha * direction_score(mu[ids], z, z[val.refs[ids]], final_slope))
            old = read_json(raw / 'raw/ranks.json')
            ranks = []
            measured = score_replay(val, scores, records=ranks)
            if [row['key'] for row in ranks] != [row['key'] for row in old]:
                raise ValueError('Location rank order mismatch')
            if alpha == 0 and ranks != old:
                # GPU GEMM batch shape can break ties at low ranks. Preserve both rank sets for inspection.
                print('Zero-weight replay rank differences:', sum(a != b for a, b in zip(old, ranks)), flush=True)
            write_json(dest / 'ranks.json', ranks)
            out = dict(**measured, **calibration, baseline=read_json(raw / 'summary.json')['raw']['metrics'],
                       changes=paired_cutoffs(ds, old, ranks))
            write_json(dest / 'summary.json', out)
            print(ds, 'alpha', alpha, measured['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('cirr', 'fashioniq'))
    parser.add_argument('--runs', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--clean', action='store_true')
    run(parser.parse_args())
