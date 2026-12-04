"""SR vs. generalist calls per episode (Pareto plot) for TUD sweeps.

Reads the per-seed run directories written by scripts/eval_tud.sh
(`episodes_<suite>_skip_p<alpha>.pkl`).

Aggregation, per seed and per (domain, alpha):
  SR    = sum(successes) / sum(episodes)
  calls = sum(generalist calls) / sum(episodes)
then mean and std (ddof=0) across seeds. "Overall" pools all suites.

  python tud/plot_pareto.py --run_dirs results/X/l0_s1 results/X/l0_s2 results/X/l0_s3 \
      --out figures/pareto_l0.png

If a seed is split over several directories, pass them joined by commas
(`dirA,dirB`).
The aggregated numbers are also written next to the figure as JSON and CSV.
"""

import argparse
import collections
import csv
import json
import pathlib
import pickle
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


DOMAINS = ['Overall', 'Safety', 'Distractor', 'Extrapolation', 'LongHorizon']
DOMAIN_TITLES = {
    'Overall': 'Overall (all suites)',
    'Safety': 'Safety',
    'Distractor': 'Distractor',
    'Extrapolation': 'Extrapolation',
    'LongHorizon': 'Long Horizon',
}
COLOR = '#2a78d6'
MARKER = 'o'
TEXT = '#1f1f1e'
MUTED = '#6b6a65'
GRID = '#e4e3df'

FILE_RE = re.compile(r'^episodes_(?P<suite>.+)_(?P<label>skip_p\d+)\.pkl$')


def suite_to_domain(suite: str) -> str:
    if suite.startswith('safety_'):
        return 'Safety'
    if suite.startswith('distractor_'):
        return 'Distractor'
    if suite.startswith('extrapolation_'):
        return 'Extrapolation'
    if suite == 'long_horizon':
        return 'LongHorizon'
    return 'Other'


def label_order(label: str) -> float:
    m = re.match(r'skip_p(\d+)', label)
    return float(m.group(1)) if m else -1.0


def load_seed_dir(run_dirs: list[pathlib.Path]) -> dict:
    """{(domain, label): [episodes, successes, generalist_calls]} for one seed.

    A seed may be split across several directories (e.g. one alpha re-run
    separately); each (suite, label) must appear in only one of them.
    """
    buckets = collections.defaultdict(lambda: [0, 0, 0])
    suites = set()
    seen = set()
    paths = sorted(p for d in run_dirs for p in d.glob('episodes_*.pkl'))
    for path in paths:
        m = FILE_RE.match(path.name)
        if not m:
            continue
        with open(path, 'rb') as f:
            d = pickle.load(f)
        suite, label = m.group('suite'), m.group('label')
        if (suite, label) in seen:
            raise SystemExit(f'{suite}/{label} appears twice in {run_dirs}')
        seen.add((suite, label))
        suites.add(suite)
        counts = (d['num_episodes'], d['num_successes'], d['total_prefix_calls'])
        for domain in (suite_to_domain(suite), 'Overall'):
            for i, v in enumerate(counts):
                buckets[(domain, label)][i] += v
    return buckets, suites


def aggregate(seed_specs: list[str]) -> dict:
    """{domain: {label: {sr, sr_std, calls, calls_std, n_seeds, episodes}}}.

    Each spec is one seed: a directory, or several joined with commas.
    """
    per_seed = []
    suite_sets = []
    for spec in seed_specs:
        run_dirs = [pathlib.Path(p) for p in spec.split(',') if p]
        buckets, suites = load_seed_dir(run_dirs)
        if not buckets:
            raise SystemExit(f'No episodes_*.pkl found in {spec}')
        per_seed.append(buckets)
        suite_sets.append(suites)
    if any(s != suite_sets[0] for s in suite_sets):
        print('[warn] seed directories cover different suites; '
              'Overall/domain numbers mix different suite sets')

    out = collections.defaultdict(dict)
    keys = set().union(*(b.keys() for b in per_seed))
    for domain, label in sorted(keys):
        rows = [b[(domain, label)] for b in per_seed if (domain, label) in b]
        if len(rows) < len(per_seed):
            print(f'[warn] {domain}/{label}: present in {len(rows)}/{len(per_seed)} seeds')
        sr = np.array([s / n for n, s, _ in rows])
        calls = np.array([c / n for n, _, c in rows])
        out[domain][label] = {
            'sr': float(sr.mean()),
            'sr_std': float(sr.std()),
            'calls': float(calls.mean()),
            'calls_std': float(calls.std()),
            'n_seeds': len(rows),
            'episodes': int(sum(n for n, _, _ in rows)),
        }
    return out


def draw_series(ax, stats: dict, color: str, marker: str, label: str):
    labels = sorted(stats, key=label_order)
    x = np.array([stats[k]['calls'] for k in labels])
    y = np.array([100 * stats[k]['sr'] for k in labels])
    xe = np.array([stats[k]['calls_std'] for k in labels])
    ye = np.array([100 * stats[k]['sr_std'] for k in labels])
    ax.errorbar(
        x, y, xerr=xe, yerr=ye, fmt='none', ecolor=color, elinewidth=1,
        alpha=0.45, capsize=0, zorder=2,
    )
    ax.plot(
        x, y, color=color, linewidth=2, marker=marker, markersize=6,
        markeredgecolor='white', markeredgewidth=1.5, label=label, zorder=3,
    )
    sweep = [k for k in labels if k.startswith('skip_p')]
    for k in (sweep[0], sweep[-1]) if len(sweep) > 1 else ():
        alpha = int(label_order(k))
        ax.annotate(
            f'α={alpha}', (stats[k]['calls'], 100 * stats[k]['sr']),
            textcoords='offset points', xytext=(6, -12), fontsize=9,
            color=MUTED,
        )


def style_axes(ax, title: str):
    ax.set_title(title, color=TEXT, fontsize=12, fontweight='bold', loc='left')
    ax.set_xlabel('Generalist calls per episode', color=TEXT, fontsize=10)
    ax.set_ylabel('Success rate (%)', color=TEXT, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#b9b8b2')
    ax.tick_params(colors=MUTED, labelsize=9)


def write_tables(results: dict, out_png: pathlib.Path):
    out_json = out_png.with_suffix('.json')
    out_json.write_text(json.dumps(results, indent=2))
    out_csv = out_png.with_suffix('.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['series', 'domain', 'label', 'sr_pct', 'sr_std_pp',
                    'calls_per_ep', 'calls_std', 'n_seeds', 'episodes'])
        for series, by_domain in results.items():
            for domain in DOMAINS:
                for label in sorted(by_domain.get(domain, {}), key=label_order):
                    s = by_domain[domain][label]
                    w.writerow([series, domain, label,
                                f"{100 * s['sr']:.2f}", f"{100 * s['sr_std']:.2f}",
                                f"{s['calls']:.2f}", f"{s['calls_std']:.2f}",
                                s['n_seeds'], s['episodes']])
    print(f'Saved {out_json} and {out_csv}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dirs', nargs='+', required=True,
                    help='One entry per seed; join split directories with commas.')
    ap.add_argument('--label', default='TUD')
    ap.add_argument('--title', default=None)
    ap.add_argument('--out', required=True, help='Output image path (.png/.pdf)')
    args = ap.parse_args()

    stats = aggregate(args.run_dirs)
    results = {args.label: stats}

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    for ax, domain in zip(axes, DOMAINS):
        if domain in stats:
            draw_series(ax, stats[domain], COLOR, MARKER, args.label)
        style_axes(ax, DOMAIN_TITLES[domain])

    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:len(DOMAINS)]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    legend_ax = axes[len(DOMAINS)]
    legend_ax.axis('off')
    legend_ax.legend(handles, labels, loc='center', frameon=False, fontsize=11,
                     labelcolor=TEXT)
    if args.title:
        fig.suptitle(args.title, color=TEXT, fontsize=14, fontweight='bold')
    fig.tight_layout()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor='white')
    print(f'Saved {out}')
    write_tables(results, out)


if __name__ == '__main__':
    main()
