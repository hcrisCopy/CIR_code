"""Plot query-paired validation effects, resampling reference images within each pool."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data import load_split
from runtime import read_json, write_json


def hits(rows, keys, cutoffs):
    if [row['key'] for row in rows] != keys:
        raise ValueError('Rankings do not cover the same ordered validation queries')
    return np.array([[row[field] <= k for field, k in cutoffs] for row in rows]).mean(1)


def effects(bench, left, right):
    keys = [q.key for q in bench.queries]
    cuts = [('global_rank', 10), ('global_rank', 50)] if bench.dataset == 'fashioniq' else [
        ('global_rank', 5), ('subset_rank', 1)]
    change = 100 * (hits(left, keys, cuts) - hits(right, keys, cuts))
    groups, estimates = [], []
    rng = np.random.default_rng(42)
    for cat in bench.galleries:
        ix = [i for i, q in enumerate(bench.queries) if q.category == cat]
        ids, inverse = np.unique([bench.queries[i].reference for i in ix], return_inverse=True)
        count = np.bincount(inverse)
        delta = np.bincount(inverse, weights=change[ix])
        draws = []
        for _ in range(30):
            indices = rng.integers(len(ids), size=(100, len(ids)))
            draws.extend(delta[indices].sum(1) / count[indices].sum(1))
        groups.append(draws)
        estimates.append(change[ix].mean())
    lo, hi = np.quantile(np.mean(groups, axis=0), [.025, .975])
    return dict(delta=float(np.mean(estimates)), low=float(lo), high=float(hi))


def contrasts(ds, checks, data_root):
    bench = load_split(data_root, ds, 'val', show_progress=False)
    comp, vision = checks/'upgrade_complement'/ds, checks/'upgrade_vision'/ds/'evaluation'
    joint, swap = checks/'upgrade_joint_location'/ds, checks/'upgrade_visual_swap'/ds
    raw = read_json(comp/'raw/ranks.json')
    return {k: effects(bench, raw, read_json(path)) for k, path in [
        ('Two-layer token baseline', vision/'baseline_ranks.json'),
        ('Two text views', checks/'upgrade_text_view'/ds/'both/rankings.json'),
        ('Terminal coordinates only', comp/'native/ranks.json'),
        ('Neighbor visual features', swap/'nearby_ranks.json'),
        ('Joint training from scratch', joint/'fresh_joint/ranks.json'),
        ('Joint fine-tuning', joint/'warm_joint/ranks.json')]}


def plot(values, folder):
    plt.rcParams.update({'font.family':'sans-serif', 'font.size':12, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.spines.left':False, 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True, layout='constrained')
    labels = list(values['fashioniq'])
    lower = min(s['low'] for rows in values.values() for s in rows.values())
    upper = max(s['high'] for rows in values.values() for s in rows.values())
    for ax, (ds, color, title) in zip(axes, [('fashioniq','#17578a','FashionIQ'),('cirr','#247464','CIRR')]):
        ax.axvline(0, color='#66717a', lw=1, ls='--', zorder=1)
        for i,(name,stats) in enumerate(values[ds].items()):
            lo, mid, hi = (stats[key] for key in ('low','delta','high'))
            y = len(labels)-1-i
            ax.plot([lo, hi], [y,y], color=color, lw=2, solid_capstyle='round')
            ax.scatter([mid], [y], color=color, s=48, zorder=3, edgecolor='white', linewidth=.7)
            ax.text(hi+.14, y, f'{mid:+.2f}', fontsize=10, va='center', color='#24303a')
        ax.set_title(title, loc='left', fontweight='bold', fontsize=15)
        ax.set_yticks(range(len(labels)), labels[::-1])
        ax.tick_params(axis='y', length=0, pad=8)
        ax.set_xlim(min(-.75, lower-.3), upper+1.25)
        ax.set_ylim(-.45,len(labels)-.55)
        ax.grid(axis='x', color='#e5e8eb', lw=.7)
        ax.set_axisbelow(True)
    fig.supxlabel('Staged target-location head minus comparison (percentage points)', fontsize=12)
    for ext in ('pdf','png'):
        fig.savefig(folder/f'location_evidence.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    args = parser.parse_args()
    checks = args.runs/'_checks'
    results = {ds: contrasts(ds, checks, args.data_root) for ds in ('fashioniq','cirr')}
    folder = checks/'upgrade_location_analysis'
    write_json(folder/'effects.json', results)
    plot(results, folder)
