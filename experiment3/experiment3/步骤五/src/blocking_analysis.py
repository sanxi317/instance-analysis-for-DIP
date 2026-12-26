"""步骤五实验 A：全数据集 8×8 块边界额外差分失真。
只读取原图、重建 PNG 和指标 CSV；不重新编码。
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RATES = (0.25, 0.5, 0.75, 1.0, 1.5)
NAMES = tuple(f'kodim{i:02d}' for i in range(1, 25))
CODECS = ('jpeg', 'spiht')
COLORS = {'jpeg': '#2463b4', 'spiht': '#d46228'}
WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def read_y(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float64) @ WEIGHTS


def load_metrics(source):
    expected = {(n, r) for n in NAMES for r in RATES}
    data = {}
    for codec in CODECS:
        path = source / 'out' / 'metrics' / f'{codec}_metrics.csv'
        lookup = {}
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = (row['image'], float(row['target_bpp']))
                if key in lookup:
                    raise ValueError(f'Duplicate record: {codec} {key}')
                v = float(row['actual_bpp'])
                if not np.isfinite(v) or v <= 0:
                    raise ValueError(f'Invalid bpp: {codec} {key}')
                lookup[key] = v
        if set(lookup) != expected:
            raise ValueError(f'{codec}: missing={expected-set(lookup)}, extra={set(lookup)-expected}')
        data[codec] = lookup
    return data


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def phase_statistics(ref, rec):
    """phase 0 means crossing k-1 -> k with k divisible by 8.
    Both directions are pooled by number of pixel pairs, not by image dimension.
    Error is |D(rec)-D(ref)|; natural gradients are not counted directly.
    """
    if ref.shape != rec.shape or min(ref.shape) < 9:
        raise ValueError(f'Invalid or mismatched shapes: {ref.shape}, {rec.shape}')
    dx, dy = np.diff(ref, axis=1), np.diff(ref, axis=0)
    ex = np.abs(np.diff(rec, axis=1) - dx)
    ey = np.abs(np.diff(rec, axis=0) - dy)
    sums, counts = np.zeros(8), np.zeros(8, dtype=np.int64)
    for p in range(8):
        ix = np.arange(1, ref.shape[1]) % 8 == p
        iy = np.arange(1, ref.shape[0]) % 8 == p
        a, b = ex[:, ix], ey[iy, :]
        sums[p] = a.sum() + b.sum()
        counts[p] = a.size + b.size
    phase = sums / counts
    eb = phase[0]
    en = sums[1:].sum() / counts[1:].sum()
    return float(eb), float(en), phase


def save(fig, stem):
    fig.savefig(stem.with_suffix('.png'), dpi=240, bbox_inches='tight')
    fig.savefig(stem.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / '步骤一二')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'out')
    args = parser.parse_args()
    source, out = args.source, args.out
    data_dir, fig_dir = out / 'data', out / 'figures'
    for p in (data_dir, fig_dir):
        p.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(source)
    rows, phases = [], []
    for name in NAMES:
        ref = read_y(source / 'picture' / f'{name}.png')
        for rate in RATES:
            for codec in CODECS:
                rec = read_y(source / 'out' / 'reconstructed' / codec / f'bpp_{rate:.2f}' / f'{name}.png')
                eb, en, phase = phase_statistics(ref, rec)
                base = dict(image=name, codec=codec, target_bpp=rate,
                            actual_bpp=metrics[codec][name, rate])
                rows.append(dict(**base, boundary_error=eb, nonboundary_error=en,
                                 excess_boundary_error=eb-en))
                phases.extend(dict(**base, phase=p, diff_error=float(v)) for p, v in enumerate(phase))
        print(f'Processed {name}', flush=True)
    write_csv(data_dir / 'blocking_metrics.csv', rows)
    write_csv(data_dir / 'blocking_phase_metrics.csv', phases)
    summary, phase_summary, paired = [], [], []
    for rate in RATES:
        groups = {c: [r for r in rows if r['codec']==c and r['target_bpp']==rate] for c in CODECS}
        for c, group in groups.items():
            row = dict(codec=c, target_bpp=rate, n_images=len(group))
            for key in ('actual_bpp', 'boundary_error', 'nonboundary_error', 'excess_boundary_error'):
                vals = np.array([r[key] for r in group])
                row[key+'_mean'] = float(vals.mean())
                row[key+'_std'] = float(vals.std(ddof=0))
            row['n_positive_excess'] = sum(r['excess_boundary_error'] > 0 for r in group)
            summary.append(row)
            for p in range(8):
                v = np.array([r['diff_error'] for r in phases if r['codec']==c and r['target_bpp']==rate and r['phase']==p])
                phase_summary.append(dict(codec=c, target_bpp=rate, phase=p, diff_error_mean=float(v.mean()), diff_error_std=float(v.std())))
        j = {r['image']: r for r in groups['jpeg']}
        s = {r['image']: r for r in groups['spiht']}
        d = np.array([j[n]['excess_boundary_error'] - s[n]['excess_boundary_error'] for n in NAMES])
        paired.append(dict(target_bpp=rate, n_images=len(d), delta_excess_jpeg_minus_spiht_mean=float(d.mean()),
                           delta_excess_std=float(d.std()), n_jpeg_higher=int((d>0).sum()),
                           n_spiht_higher=int((d<0).sum()), n_equal=int((d==0).sum())))
    write_csv(data_dir / 'blocking_summary.csv', summary)
    write_csv(data_dir / 'blocking_phase_summary.csv', phase_summary)
    write_csv(data_dir / 'blocking_paired_summary.csv', paired)

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for c in CODECS:
        g = [r for r in summary if r['codec']==c]
        ax.errorbar([r['actual_bpp_mean'] for r in g], [r['excess_boundary_error_mean'] for r in g],
                    yerr=[r['excess_boundary_error_std'] for r in g], marker='o' if c=='jpeg' else 's',
                    capsize=3, color=COLORS[c], label=c.upper())
    ax.axhline(0, color='gray', lw=1, ls='--')
    ax.set(xlabel='Mean actual bpp', ylabel='Excess boundary error (Y levels)', title='8-pixel boundary distortion (mean ± SD, n=24)', xticks=RATES)
    ax.grid(alpha=.2); ax.legend(frameon=False)
    save(fig, fig_dir / 'blocking_comparison')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, rate in zip(axes, (0.25, 1.5)):
        for c in CODECS:
            g = [r for r in phase_summary if r['codec']==c and r['target_bpp']==rate]
            ax.plot([r['phase'] for r in g], [r['diff_error_mean'] for r in g], marker='o', color=COLORS[c], label=c.upper())
        ax.axvline(0, color='gray', ls='--', lw=1)
        ax.set(title=f'Target {rate:.2f} bpp', xlabel='Pixel-pair phase (mod 8)', xticks=range(8))
        ax.grid(alpha=.2); ax.legend(frameon=False)
    axes[0].set_ylabel('Mean difference error (Y levels)')
    fig.suptitle('Periodic distortion: phase 0 = block boundary')
    fig.tight_layout()
    save(fig, fig_dir / 'blocking_phase')
    for r in paired:
        print(f"{r['target_bpp']:.2f} bpp: JPEG-SPIHT excess={r['delta_excess_jpeg_minus_spiht_mean']:+.4f}; JPEG higher {r['n_jpeg_higher']}/24")
    print(f'Output: {out}')


if __name__ == '__main__':
    main()
