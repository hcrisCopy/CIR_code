"""Reference-conditioned transition scores over frozen SR-LKA visual factors.

Run with python -m sr_lka.experiments.visual_transition --dataset fashioniq (or cirr).
Both datasets use identical hyperparameters, train-only knots and the fixed old head.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import load_tensor
from sr_lka.joint import JointVisualHead
from sr_lka.train import plot_loss


class Transition(nn.Module):
    """Score source/destination bin pairs with one table per edit and visual factor."""

    def __init__(self, hidden, factors, bins):
        super().__init__()
        self.factors = factors
        self.bins = bins
        self.table = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(),
                                   nn.Linear(64, factors * bins * bins))
        nn.init.zeros_(self.table[-1].weight)
        nn.init.zeros_(self.table[-1].bias)

    def forward(self, edit, source):
        tables = self.table(edit).reshape(-1, self.factors, self.bins, self.bins).tanh()
        # Each factor contributes a convex combination of bounded cell scores.
        return (source.unsqueeze(-1) * tables).sum(2).flatten(1) / self.factors


def soft_bins(states, knots):
    """Interpolate between adjacent training quantiles, saturating at either end."""
    values = states.T.contiguous()
    hi = torch.searchsorted(knots.contiguous(), values).T.clamp(1, knots.size(1) - 1)
    lo = hi - 1
    factor = torch.arange(states.size(1), device=states.device)
    low, high = knots[factor, lo], knots[factor, hi]
    ratio = ((states - low) / (high - low).clamp_min(1e-12)).clamp(0, 1)
    left = F.one_hot(lo, knots.size(1)) * (1. - ratio[..., None])
    return left + F.one_hot(hi, knots.size(1)) * ratio[..., None]


@torch.no_grad()
def visual_states(root, replay, ck, joint_sha, device):
    """Use exactly the same frozen gallery readout for training and validation images."""
    if replay.bench.split == 'train':
        params = ck['model_args']
        head = JointVisualHead(replay.images.size(1), params['dim'], params['score_width'],
                               params['factors'], params['beta'])
        head.load_state_dict(ck['weights']['adapter'])
        calibration = ck['weights']['visual_calibration']
        candidates = (root / 'cache/sr_lka/joint_visual/train/all').glob('*/calibration.pt')
        matches = []
        scope = scope_signature(replay.bench)
        for path in candidates:
            cfg = read_json(path.parent / 'config.json')
            cal = load_tensor(path)
            if cfg['model'] == ck['base_model'] and cfg['scope'] == scope and all(
                    torch.equal(cal[k], v) for k, v in calibration.items()):
                matches.append(path)
        if len(matches) != 1:
            raise ValueError('Expected one matching training visual cache')
        cal = load_tensor(matches[0])
        if list(cal['ids']) != list(replay.names):
            raise ValueError('Training image IDs differ between visual states and old head')
        return head.to(device).eval().gallery_evidence(cal['residuals'].to(device))

    stage = root / 'sr_lka_joint/eval/sr_lka/val'
    expected = read_json(stage / 'all/config.json')['gallery']
    if expected['adapter_sha256'] != joint_sha:
        raise ValueError('Validation visual features belong to a different joint head')
    matches = [p.parent for p in (stage / 'gallery_cache').glob('*/config.json') if read_json(p) == expected]
    if len(matches) != 1:
        raise ValueError('Expected one matching full validation visual gallery')
    ids, parts = [], []
    for path in sorted(matches[0].glob('*.pt')):
        part = load_tensor(path)
        ids.extend(part['ids'])
        parts.append(part['features'][:, replay.images.size(1):-1])
    lookup = {name: i for i, name in enumerate(ids)}
    if len(lookup) != len(ids) or set(replay.names) - lookup.keys():
        raise ValueError('Validation image IDs do not match the visual gallery')
    values = torch.cat(parts)[[lookup[k] for k in replay.names]]
    if not torch.isfinite(values).all() or values.size(1) != ck['model_args']['factors']:
        raise ValueError('Invalid validation visual states')
    return values.to(device)


def fit(model, queries, edits, bins, objective, args, dest):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    path = dest / 'transition.pt'
    history = []
    if path.is_file():
        saved = load_tensor(path)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
    for epoch in range(len(history), args.epochs):
        order = torch.randperm(len(queries), generator=torch.Generator().manual_seed(42 + epoch)).to(queries.device)
        total = 0.
        for ids in tqdm(order.split(args.batch_size), desc=f'Transition epoch {epoch + 1}'):
            scores = queries[ids] @ objective.gallery.T
            weights = model(edits[ids], bins[objective.ref[ids]])
            scores = scores + args.beta * (weights @ bins.flatten(1).T)
            loss = objective.loss_from_scores(scores, ids, .05) / len(ids)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        history.append(dict(epoch=epoch + 1, loss=total / len(queries)))
        save_tensor(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history))
        print(history[-1], flush=True)
    plot_loss(history, dest / 'loss.png')


def deranged_references(replay):
    """Map each reference to a different candidate from its own retrieval pool."""
    generator = torch.Generator().manual_seed(42)
    replaced = torch.empty_like(replay.refs)
    for category in replay.bench.galleries:
        rows = [i for i, q in enumerate(replay.bench.queries) if q.category == category]
        indices = replay.refs[rows].tolist()
        refs = sorted(set(indices))
        if len(refs) < 2:
            raise ValueError('Cannot derange a retrieval pool with only one distinct reference')
        order = torch.randperm(len(refs), generator=generator).tolist()
        remap = {refs[i]: refs[j] for i, j in zip(order, order[1:] + order[:1])}
        replaced[rows] = torch.tensor([remap[i] for i in indices], device=replay.refs.device)
    return replaced


@torch.no_grad()
def evaluate(model, replay, bins, mean_reference, args, dest, root):
    edits = F.normalize(replay.edit, dim=1) * replay.edit.size(1) ** .5
    references = {'true_reference': bins[replay.refs],
                  'shuffled_reference': bins[deranged_references(replay)],
                  'mean_reference': mean_reference.expand(len(edits), -1, -1)}
    candidates = bins.flatten(1).T
    results = {}
    for condition in ('off', *references):
        def score(rows):
            base = replay.queries[rows] @ replay.images.T
            if condition == 'off':
                return base
            weights = model(edits[rows], references[condition][rows])
            return base + args.beta * (weights @ candidates)
        records = []
        results[condition] = score_replay(replay, score, records=records)
        write_json(dest / f'rankings_{condition}.json', records)
        if condition == 'off':
            directory = root / 'sr_lka_tokens/eval/sr_lka/val/all'
            if read_json(directory / 'report_context.json')['scope_sha256'] != scope_signature(replay.bench):
                raise ValueError('Official full evaluation used a different validation scope')
            online = {r['key']: r for p in (directory / 'rankings').glob('*.json') for r in read_json(p)}
            if set(online) != {q.key for q in replay.bench.queries}:
                raise ValueError('Incomplete online validation rankings')
            results['online_off'] = read_json(directory / 'metrics.json')['metrics']
            results['replay_comparison'] = dict(queries=len(records), equal_target_rank=sum(
                r['global_rank'] == online[r['key']]['global_rank'] for r in records),
                equal_top1=sum(r['global_top1'] == online[r['key']]['global_top1'] for r in records))
    write_json(dest / 'summary.json', results)
    print({k: v['metrics'] for k, v in results.items() if 'metrics' in v}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['fashioniq', 'cirr'])
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--bins', type=int, default=4)
    parser.add_argument('--beta', type=float, default=.1)
    parser.add_argument('--lr', type=float, default=.001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.bins < 2 or min(args.beta, args.lr) <= 0:
        parser.error('Expected positive optimizer settings and at least two bins')
    torch.manual_seed(42)
    device = torch.device('cuda', 0)
    root = args.output_root / args.dataset
    visual = root / 'sr_lka_joint/train/sr_lka/adapter.pt'
    token_head = root / 'sr_lka_tokens/train/sr_lka/adapter.pt'
    ck = load_tensor(visual)
    if ck['dataset'] != args.dataset or ck['model_args']['architecture'] != 'joint_visual':
        raise ValueError('Expected a trained joint visual head for the same dataset')
    train = load_replay(args.dataset, 'train', args.output_root, args.data_root, device)
    joint_sha = digest_file(visual)
    states = visual_states(root, train, ck, joint_sha, device)
    probs = (torch.arange(args.bins, device=device) + .5) / args.bins
    knots = torch.quantile(states, probs, dim=0).T.contiguous()
    encoded = soft_bins(states, knots)
    edits = F.normalize(train.edit, dim=1) * train.edit.size(1) ** .5
    model = Transition(edits.size(1), states.size(1), args.bins).to(device)
    dest = args.output_root / '_checks/upgrade_transition' / args.dataset
    config = dict(dataset=args.dataset, seed=42, train_scope=scope_signature(train.bench),
                  epochs=args.epochs, batch_size=args.batch_size, bins=args.bins, beta=args.beta, lr=args.lr,
                  temperature=.05, old_sha=digest_file(token_head), joint_sha=joint_sha,
                  source_sha=digest_file(Path(__file__)),
                  replay_sha=digest_file(Path(__file__).with_name('replay.py')))
    with stage_directory(dest, config, False, 0):
        if (dest / 'summary.json').is_file():
            print(read_json(dest / 'summary.json')['true_reference']['metrics'])
            return
        fit(model, train.queries, edits, encoded, train.objective, args, dest)
        mean_reference = encoded.mean(0)
        save_tensor(dest / 'training_knots.pt', dict(knots=knots.cpu(), mean_reference=mean_reference.cpu()))
        del train, edits, encoded, states
        val = load_replay(args.dataset, 'val', args.output_root, args.data_root, device)
        values = visual_states(root, val, ck, joint_sha, device)
        evaluate(model.eval(), val, soft_bins(values, knots), mean_reference, args, dest, root)


if __name__ == '__main__':
    main()
