"""步骤五实验 B：原图梯度能量与编码性能关系。
只读取原图和指标 CSV；使用固定的复杂度分组、逐图配对和 Spearman 相关。
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RATES = (0.25, 0.5, 0.75, 1.0, 1.5)
NAMES = tuple(f'kodim{i:02d}' for i in range(1, 25))
CODECS = ('jpeg', 'spiht')
GROUPS = ('low', 'medium', 'high')
COLORS = {'jpeg': '#2463b4', 'spiht': '#d46228'}
WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)
QUALITY_KEYS = ('jpeg_psnr', 'spiht_psnr', 'delta_psnr', 'jpeg_ssim', 'spiht_ssim', 'delta_ssim')


def read_y(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float64) @ WEIGHTS / 255.0


def gradient_energy(y):
    # Standard 3x3 Sobel, divided by 8 to normalize response.
    gx = sobel(y, axis=1, mode='reflect') / 8.0
    gy = sobel(y, axis=0, mode='reflect') / 8.0
    return float(np.mean(gx*gx + gy*gy))


def load_metrics(source):
    expected = {(n, r) for n in NAMES for r in RATES}
    data = {}
    for codec in CODECS:
        path = source / 'out' / 'metrics' / f'{codec}_metrics.csv'
        lookup = {}
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['image'], float(row['target_bpp'])
                if key in lookup:
                    raise ValueError(f'Duplicate record: {codec} {key}')
                vals = {k: float(row[k]) for k in ('actual_bpp', 'psnr', 'ssim')}
                if not all(np.isfinite(v) for v in vals.values()) or vals['actual_bpp'] <= 0:
                    raise ValueError(f'Invalid values: {codec} {key}')
                lookup[key] = vals
        if set(lookup) != expected:
            raise ValueError(f'{codec}: missing={expected-set(lookup)}, extra={set(lookup)-expected}')
        data[codec] = lookup
    return data


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rho_p(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float('nan'), float('nan')
    rho, p = spearmanr(x, y)
    return float(rho), float(p)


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
    data = load_metrics(source)
    energy = {n: gradient_energy(read_y(source / 'picture' / f'{n}.png')) for n in NAMES}
    ordered = sorted(NAMES, key=lambda n: (energy[n], n))
    group = {n: GROUPS[i//8] for i, n in enumerate(ordered)}
    image_rows = [dict(image=n, gradient_energy=energy[n], rank=i+1, complexity_group=group[n]) for i, n in enumerate(ordered)]
    write_csv(data_dir / 'image_complexity.csv', image_rows)
    rows = []
    for n in ordered:
        for rate in RATES:
            j, s = data['jpeg'][n, rate], data['spiht'][n, rate]
            rows.append(dict(image=n, gradient_energy=energy[n], complexity_group=group[n], target_bpp=rate,
                             jpeg_actual_bpp=j['actual_bpp'], spiht_actual_bpp=s['actual_bpp'],
                             delta_actual_bpp=j['actual_bpp']-s['actual_bpp'],
                             jpeg_psnr=j['psnr'], spiht_psnr=s['psnr'], delta_psnr=j['psnr']-s['psnr'],
                             jpeg_ssim=j['ssim'], spiht_ssim=s['ssim'], delta_ssim=j['ssim']-s['ssim']))
    write_csv(data_dir / 'complexity_metrics.csv', rows)
    summary, corr = [], []
    for rate in RATES:
        rr = [r for r in rows if r['target_bpp']==rate]
        x = np.array([r['gradient_energy'] for r in rr])
        for key in (*QUALITY_KEYS, 'delta_actual_bpp'):
            rho, p = rho_p(x, np.array([r[key] for r in rr]))
            corr.append(dict(target_bpp=rate, metric=key, n_images=len(rr), spearman_rho=rho, p_value_unadjusted=p))
        for g in GROUPS:
            rg = [r for r in rr if r['complexity_group']==g]
            row = dict(target_bpp=rate, complexity_group=g, n_images=len(rg))
            for key in ('gradient_energy', 'jpeg_actual_bpp', 'spiht_actual_bpp', 'delta_actual_bpp', *QUALITY_KEYS):
                v = np.array([r[key] for r in rg])
                row[key+'_mean'] = float(v.mean())
                row[key+'_std'] = float(v.std(ddof=0))
            summary.append(row)
    write_csv(data_dir / 'complexity_group_summary.csv', summary)
    write_csv(data_dir / 'correlation_summary.csv', corr)

    fig, ax = plt.subplots(figsize=(10, 4.4))
    palette = {'low':'#87b9dc', 'medium':'#77958a', 'high':'#d46228'}
    ax.bar(range(len(ordered)), [energy[n] for n in ordered], color=[palette[group[n]] for n in ordered])
    ax.set_xticks(range(len(ordered)), ordered, rotation=60, ha='right')
    ax.set(ylabel='Mean squared Sobel gradient', title='Original image detail complexity (Kodak24)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=palette[g], label=g.capitalize()) for g in GROUPS], frameon=False)
    ax.grid(axis='y', alpha=.2); fig.tight_layout()
    save(fig, fig_dir / 'complexity_distribution')

    for metric in ('psnr', 'ssim'):
        # Five separate rate panels; do not pool repeated measurements of the same images.
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey=True)
        key = f'delta_{metric}'
        for ax, rate in zip(axes.flat, RATES):
            rr = [r for r in rows if r['target_bpp']==rate]
            for g in GROUPS:
                rg = [r for r in rr if r['complexity_group']==g]
                ax.scatter([r['gradient_energy'] for r in rg], [r[key] for r in rg], color=palette[g], label=g.capitalize(), s=28)
            v = next(r for r in corr if r['target_bpp']==rate and r['metric']==key)
            ax.axhline(0, color='gray', ls='--', lw=1)
            ax.set_title(f"{rate:.2f} bpp | rho={v['spearman_rho']:+.2f}")
            ax.grid(alpha=.17)
            ax.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
        axes.flat[-1].axis('off')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc='center', frameon=False)
        fig.supxlabel('Original image gradient energy')
        fig.supylabel('JPEG - SPIHT '+metric.upper()+(' (dB)' if metric=='psnr' else ''))
        fig.suptitle('Image complexity and relative coding quality')
        fig.tight_layout(rect=(.025,.035,1,.95))
        save(fig, fig_dir / f'complexity_{metric}_scatter')

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
        for ax, g in zip(axes, GROUPS):
            rg = [r for r in summary if r['complexity_group']==g]
            for c in CODECS:
                ax.plot([r[c+'_actual_bpp_mean'] for r in rg], [r[f'{c}_{metric}_mean'] for r in rg],
                        color=COLORS[c], marker='o' if c=='jpeg' else 's', label=c.upper())
            ax.set(title=f'{g.capitalize()} complexity (n=8)', xlabel='Mean actual bpp', xticks=RATES)
            ax.grid(alpha=.2); ax.legend(frameon=False)
        axes[0].set_ylabel(metric.upper()+(' (dB)' if metric=='psnr' else ''))
        fig.suptitle('Rate-quality curves grouped by original image complexity')
        fig.tight_layout()
        save(fig, fig_dir / f'complexity_{metric}_groups')

    print('Complexity groups:')
    for g in GROUPS:
        print(f'{g}: '+', '.join(n for n in ordered if group[n]==g))
    print('\nSpearman correlations (unadjusted, exploratory):')
    for r in corr:
        if r['metric'] in ('delta_psnr', 'delta_ssim', 'delta_actual_bpp'):
            print(f"{r['target_bpp']:.2f} bpp {r['metric']}: rho={r['spearman_rho']:+.3f}, p={r['p_value_unadjusted']:.4g}")
    print(f'Output: {out}')


if __name__ == '__main__':
    main()
