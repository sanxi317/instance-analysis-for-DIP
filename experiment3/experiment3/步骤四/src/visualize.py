"""步骤四：读取已有实验结果，生成可复现的图表和本地浏览报告。"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "步骤一二"
OUT = HERE / "out"
RATES = [0.25, 0.5, 0.75, 1.0, 1.5]
SHOW_RATES = [0.25, 0.5, 1.5]
NAMES = [f"kodim{i:02d}" for i in range(1, 25)]
COLORS = {"jpeg": "#2463b4", "spiht": "#d46228"}
ROI_COLORS = ["#c92e40", "#00899b"]
ERROR_MAX = 64.0  # 所有误差图共享色标；更大值显示为最高色阶。
CASES = [
    {"image": "kodim01", "title": "建筑：窗框与砖墙", "focus": "观察直线边缘、8×8 块边界和砖墙细节。",
     "observation": "0.25 bpp 下，JPEG 窗框和砖墙出现明显矩形色块与细节断裂；SPIHT 的轮廓较连续，但墙面细纹也有平滑损失。切到较高码率，可检查两者细节恢复程度。",
     "regions": [("窗框与百叶窗", [32, 40, 192, 168]), ("砖缝与墙面纹理", [275, 220, 435, 348])]},
    {"image": "kodim13", "title": "密集纹理：树林与水面", "focus": "观察树叶、水纹等高频信息的丢失与平滑。",
     "observation": "低码率时，两者都无法保留原图密集细纹：JPEG 的树木被分割成色块，SPIHT 更平滑。注意 A 区的局部 PSNR 与 SSIM 排序可以不同，说明单一指标不能完整描述观感。",
     "regions": [("树林细节", [30, 30, 190, 158]), ("水流与碎石", [300, 300, 460, 428])]},
    {"image": "kodim10", "title": "帆面：文字与平缓色块", "focus": "观察数字轮廓、帆面渐变和细线附近的失真。",
     "observation": "0.25 bpp 下，JPEG 的数字周围和帆面出现色块、轮廓破碎；SPIHT 的帆面较连续，但数字边缘和细线仍有模糊。可同时查看 A 区文字与 B 区平缓色块的差异。",
     "regions": [("数字与高对比边缘", [150, 50, 310, 178]), ("帆面与细线", [300, 310, 460, 438])]},
    {"image": "kodim23", "title": "鹦鹉：羽毛与虚化背景", "focus": "对照羽毛边缘和低纹理背景，观察两种内容的保真差异。",
     "observation": "该图在 0.25 bpp 下呈现指标分歧：JPEG 全图 PSNR 较高，SPIHT 全图 SSIM 较高。B 区中 JPEG 的块状渐变更明显，SPIHT 过渡更连续；A 区则可以检查眼部纹理和羽毛的平滑损失。",
     "regions": [("眼部与羽毛细节", [430, 130, 590, 258]), ("虚化背景与渐变", [50, 20, 210, 148])]},
]


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 11, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#26374a",
        "text.color": "#172b42", "xtick.color": "#526174", "ytick.color": "#526174",
        "savefig.facecolor": "white", "figure.facecolor": "white", "svg.fonttype": "path",
    })
    for folder in [OUT / "curves", OUT / "comparisons", OUT / "errors", OUT / "data"]:
        folder.mkdir(parents=True, exist_ok=True)


def read_image(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_data():
    data = {}
    expected = {(name, rate) for name in NAMES for rate in RATES}
    for codec in COLORS:
        with (SOURCE / "out/metrics" / f"{codec}_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        lookup = {}
        for row in rows:
            for key in ["target_bpp", "actual_bpp", "psnr", "ssim", "enc_ms", "dec_ms"]:
                row[key] = float(row[key])
                if not np.isfinite(row[key]):
                    raise ValueError(f"非有限指标：{codec} {row}")
            key = (row["image"], row["target_bpp"])
            if key in lookup:
                raise ValueError(f"重复记录：{codec} {key}")
            lookup[key] = row
            if not recon_path(codec, *key).is_file():
                raise FileNotFoundError(recon_path(codec, *key))
        if set(lookup) != expected:
            raise ValueError(f"{codec} 记录不全或存在额外记录")
        data[codec] = lookup
    for case in CASES:
        im = read_image(SOURCE / "picture" / f"{case['image']}.png")
        h, w = im.shape[:2]
        for _, (x0, y0, x1, y1) in case["regions"]:
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"框选坐标越界：{case}")
    return data


def recon_path(codec, name, rate):
    return SOURCE / "out/reconstructed" / codec / f"bpp_{rate:.2f}" / f"{name}.png"


def summary(data):
    rows = []
    for rate in RATES:
        row = {"target_bpp": rate, "n_images": len(NAMES)}
        for codec in COLORS:
            group = [data[codec][name, rate] for name in NAMES]
            for metric in ["actual_bpp", "psnr", "ssim", "enc_ms", "dec_ms"]:
                vals = np.array([r[metric] for r in group])
                row[f"{codec}_{metric}_mean"] = float(vals.mean())
                row[f"{codec}_{metric}_std"] = float(vals.std(ddof=0))
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, stem, vector=True):
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    if vector:
        fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)


def rd_panel(ax, rows, metric, title):
    for codec, marker in [("jpeg", "o"), ("spiht", "s")]:
        x = [r[f"{codec}_actual_bpp_mean"] for r in rows]
        y = [r[f"{codec}_{metric}_mean"] for r in rows]
        ax.plot(x, y, color=COLORS[codec], marker=marker, ms=6, lw=2.2, label=codec.upper())
        for index, (xx, yy) in enumerate(zip(x, y)):
            other = "spiht" if codec == "jpeg" else "jpeg"
            above = yy >= rows[index][f"{other}_{metric}_mean"]
            ax.annotate(f"{yy:.2f}" if metric == "psnr" else f"{yy:.4f}", (xx, yy),
                        xytext=(0, 12 if above else -19), textcoords="offset points",
                        ha="center", fontsize=9, color=COLORS[codec])
    ax.set(title=title, xlabel="bpp", ylabel="PSNR / dB" if metric == "psnr" else "SSIM")
    ax.set_xticks(RATES)
    ax.set_xlim(0.18, 1.59)
    ax.margins(y=0.16)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=False)


def draw_curves(rows, data):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.14, top=0.87, wspace=0.24)
    for ax, metric, title in zip(axes, ["psnr", "ssim"], ["(a) PSNR", "(b) SSIM"]):
        rd_panel(ax, rows, metric, title)
    save_plot(fig, OUT / "curves/rd_overview")
    for metric in ["psnr", "ssim"]:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        fig.subplots_adjust(left=0.13, right=0.96, top=0.9, bottom=0.14)
        rd_panel(ax, rows, metric, f"Kodak24 · {metric.upper()}")
        save_plot(fig, OUT / "curves" / f"rd_{metric}")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 10))
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.08, top=0.91, wspace=0.45)
    fig.suptitle("Δ = JPEG − SPIHT", fontsize=15, y=0.97)
    gains = []
    for ax, metric, title in zip(axes, ["psnr", "ssim"], ["ΔPSNR / dB", "ΔSSIM"]):
        matrix = np.array([[data["jpeg"][n, r][metric] - data["spiht"][n, r][metric] for r in RATES] for n in NAMES])
        limit = float(np.abs(matrix).max())
        cmap = LinearSegmentedColormap.from_list("orange_blue", ["#a94316", "#e69c6a", "#f7f8fa", "#87b9dc", "#124c88"])
        im = ax.imshow(matrix, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto", interpolation="nearest")
        ax.set_xticks(range(5), [str(r) for r in RATES])
        ax.set_yticks(range(24), NAMES, fontsize=9)
        ax.set(xlabel="目标码率 / bpp", title=title)
        for y in range(24):
            for x in range(5):
                val = matrix[y, x]
                ax.text(x, y, f"{val:+.2f}" if metric == "psnr" else f"{val:+.3f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if abs(val) > 0.58 * limit else "#172b42")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    save_plot(fig, OUT / "curves/per_image_gains")
    for name in NAMES:
        for rate in RATES:
            j, s = data["jpeg"][name, rate], data["spiht"][name, rate]
            gains.append({"image": name, "target_bpp": rate, "jpeg_actual_bpp": j["actual_bpp"],
                          "spiht_actual_bpp": s["actual_bpp"], "delta_psnr_jpeg_minus_spiht": j["psnr"] - s["psnr"],
                          "delta_ssim_jpeg_minus_spiht": j["ssim"] - s["ssim"]})
    write_csv(OUT / "data/per_image_gains.csv", gains)


def crop(im, box):
    x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]


def error_map(reference, reconstruction):
    """每像素 RGB 三通道平均绝对误差，按原始 0–255 灰度单位计算。"""
    if reference.shape != reconstruction.shape:
        raise ValueError("误差图要求原图与重建图尺寸一致")
    return np.abs(reference.astype(np.float32) - reconstruction.astype(np.float32)).mean(axis=2)


def draw_errors(data):
    records, files = [], []
    for case in CASES:
        name = case["image"]
        original = read_image(SOURCE / "picture" / f"{name}.png")
        portrait = original.shape[0] > original.shape[1]
        for rate in SHOW_RATES:
            fig, axes = plt.subplots(1, 3, figsize=(12.6, 6.4 if portrait else 3.85))
            fig.subplots_adjust(left=0.015, right=0.915, bottom=0.04, top=0.81, wspace=0.055)
            fig.suptitle(f"{name} · {rate:.2f} bpp", fontsize=14, y=0.98)
            axes[0].imshow(original, interpolation="nearest")
            axes[0].set_title("原图", fontsize=11)
            for col, codec in enumerate(COLORS, start=1):
                rec = read_image(recon_path(codec, name, rate))
                error = error_map(original, rec)
                # 与原始质量记录交叉核对，避免图像或码率错配。
                mse = np.square(original.astype(np.float64) - rec.astype(np.float64)).mean()
                psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else np.inf
                if abs(psnr - data[codec][name, rate]["psnr"]) > 0.00051:
                    raise ValueError(f"误差图 PSNR 核对失败：{codec} {name} {rate}")
                im = axes[col].imshow(error, cmap="inferno", vmin=0, vmax=ERROR_MAX, interpolation="nearest")
                axes[col].set_title(f"{codec.upper()} · MAE {error.mean():.2f}", fontsize=11)
                records.append({"image": name, "target_bpp": rate, "codec": codec,
                                "actual_bpp": data[codec][name, rate]["actual_bpp"],
                                "mae": float(error.mean()), "p95": float(np.percentile(error, 95)),
                                "max": float(error.max()), "fraction_above_color_limit": float((error > ERROR_MAX).mean())})
            for ax in axes:
                ax.set_axis_off()
            cax = fig.add_axes([0.935, 0.15, 0.012, 0.55])
            cb = fig.colorbar(im, cax=cax, ticks=[0, 16, 32, 48, 64])
            cb.ax.set_yticklabels(["0", "16", "32", "48", "≥64"])
            cb.ax.tick_params(labelsize=9)
            cb.set_label("RGB 平均绝对误差", fontsize=10)
            filename = f"{name}_bpp_{rate:.2f}_error.png"
            save_plot(fig, OUT / "errors" / filename, vector=False)
            files.append(filename)
            print(f"Generated {filename}", flush=True)
    write_csv(OUT / "data/error_summary.csv", records)
    return files


def compare(case, rate, data):
    name = case["image"]
    original = read_image(SOURCE / "picture" / f"{name}.png")
    images = [original] + [read_image(recon_path(c, name, rate)) for c in COLORS]
    portrait = original.shape[0] > original.shape[1]
    fig = plt.figure(figsize=(12.0, 10.6 if portrait else 8.1))
    grid = fig.add_gridspec(3, 3, left=0.02, right=0.98, bottom=0.025, top=0.88,
                           hspace=0.18, wspace=0.055, height_ratios=[2.0 if portrait else 1.25, 1, 1])
    fig.suptitle(f"{name}  ·  {rate:.2f} bpp", fontsize=15, y=0.98)
    locals_rows = []
    for col, (label, im) in enumerate(zip(["原图（无损真值）", "JPEG", "SPIHT"], images)):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(im, interpolation="nearest")
        if col == 0:
            ax.set_title("原图", fontsize=12, pad=10)
        else:
            codec = list(COLORS)[col - 1]
            r = data[codec][name, rate]
            if im.shape != original.shape:
                raise ValueError(f"重建尺寸不一致：{name} {codec}")
            # 同时核对所有用于展示的全图，确保标签与图像匹配。
            p = float(peak_signal_noise_ratio(original, im, data_range=255))
            s = float(structural_similarity(original, im, channel_axis=2, data_range=255))
            if abs(p - r["psnr"]) > 0.00051 or abs(s - r["ssim"]) > 0.0000051:
                raise ValueError(f"指标和重建图不一致：{codec} {name} {rate}")
            ax.set_title(f"{label} · {r['actual_bpp']:.4f} bpp\nPSNR {r['psnr']:.2f} dB / SSIM {r['ssim']:.4f}", fontsize=10, pad=10)
        ax.set_axis_off()
        for idx, ((region, box), color) in enumerate(zip(case["regions"], ROI_COLORS)):
            x0, y0, x1, y1 = box
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                   fill=False, edgecolor=color, linewidth=1.7))
            ax.text(x0, y0 - 5 if y0 > 20 else y0 + 18, "AB"[idx], color="white", fontsize=10,
                    weight="bold", bbox=dict(facecolor=color, edgecolor="none", pad=2))
            sub = fig.add_subplot(grid[idx + 1, col])
            sub.imshow(crop(im, box), interpolation="nearest")
            sub.set_xticks([])
            sub.set_yticks([])
            for spine in sub.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(1.6)
            if col == 0:
                sub.set_title(f"{'AB'[idx]}", color=color, fontsize=11, pad=5)
            else:
                codec = list(COLORS)[col - 1]
                ref, dec = crop(original, box), crop(im, box)
                lp = float(peak_signal_noise_ratio(ref, dec, data_range=255))
                ls = float(structural_similarity(ref, dec, channel_axis=2, data_range=255))
                sub.set_title(f"{'AB'[idx]}", color=color, fontsize=11, pad=5)
                locals_rows.append({"image": name, "target_bpp": rate, "codec": codec,
                                    "region": "AB"[idx], "description": region,
                                    "x0": x0, "y0": y0, "x1_exclusive": x1, "y1_exclusive": y1,
                                    "local_psnr": lp, "local_ssim": ls})
    filename = f"{name}_bpp_{rate:.2f}.png"
    save_plot(fig, OUT / "comparisons" / filename, vector=False)
    return filename, locals_rows


def write_report(rows, galleries):
    def esc(s):
        return html.escape(str(s))
    tr = []
    for r in rows:
        dp = r["jpeg_psnr_mean"] - r["spiht_psnr_mean"]
        ds = r["jpeg_ssim_mean"] - r["spiht_ssim_mean"]
        tr.append(f"<tr><td>{r['target_bpp']:.2f}</td><td>{r['jpeg_actual_bpp_mean']:.4f} / {r['spiht_actual_bpp_mean']:.4f}</td>"
                  f"<td>{r['jpeg_psnr_mean']:.2f} / {r['spiht_psnr_mean']:.2f}</td><td>{dp:+.2f}</td>"
                  f"<td>{r['jpeg_ssim_mean']:.4f} / {r['spiht_ssim_mean']:.4f}</td><td>{ds:+.4f}</td></tr>")
    cards = []
    for case in CASES:
        name = case["image"]
        options = "".join(f'<button type="button" data-rate="{r:.2f}" aria-pressed="{str(r == SHOW_RATES[0]).lower()}">{r:.2f} bpp</button>' for r in SHOW_RATES)
        cards.append(f'''<article class="case" id="{name}" data-name="{name}"><h3>{esc(name)} · {esc(case['title'])}</h3>
          <p>{esc(case['focus'])}</p><p class="small">{esc(case['observation'])}</p><div class="rate-tabs">{options}</div>
          <a class="full" href="comparisons/{name}_bpp_0.25.png" target="_blank" rel="noopener"><img loading="lazy" src="comparisons/{name}_bpp_0.25.png" alt="{esc(case['title'])}：原图、JPEG、SPIHT 的全图与两个框选区域对比"></a>
          <p class="small">点击图像打开原尺寸图片。切换按钮只改变码率，框选区域保持一致。</p>
          <noscript>其他码率：<a href="comparisons/{name}_bpp_0.50.png">0.50 bpp</a> · <a href="comparisons/{name}_bpp_1.50.png">1.50 bpp</a></noscript></article>''')
    report = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>步骤四 · JPEG 与 SPIHT 可视化</title><style>
:root{color-scheme:light;--ink:#172b42;--muted:#526174;--line:#dce3eb}*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:var(--ink);font:16px/1.8 'Microsoft YaHei',sans-serif}main{max-width:1280px;margin:auto;padding:38px 28px 60px}header{padding:20px 0 28px}h1{font-size:36px;line-height:1.4;margin:8px 0 16px}h2{font-size:26px;margin:0 0 16px}h3{font-size:22px;margin:0 0 10px}p{margin:10px 0}.eyebrow{color:#2463b4;font-weight:700;letter-spacing:2px}.lead{color:var(--muted);max-width:960px}nav{display:flex;gap:12px;flex-wrap:wrap;margin-top:24px}a{color:#2463b4}nav a{border:1px solid var(--line);border-radius:8px;padding:6px 15px;text-decoration:none;background:white}section,.case{margin:24px 0;background:white;border:1px solid var(--line);border-radius:14px;padding:28px}img{display:block;width:100%;height:auto}.note{border-left:4px solid #d46228;padding:9px 16px;background:#fff8f1;margin:20px 0}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th,td{text-align:right;padding:10px 12px;border-bottom:1px solid var(--line)}th{background:#f5f7fa}th:first-child,td:first-child{text-align:left}.small{font-size:13px;color:var(--muted)}.rate-tabs{display:flex;gap:10px;margin:16px 0}button{font:inherit;padding:6px 16px;border:1px solid #acbbc9;border-radius:7px;background:white;color:#26374a;cursor:pointer}button[aria-pressed=true]{background:#2463b4;color:white;border-color:#2463b4}button:focus-visible,a:focus-visible{outline:3px solid #d46228;outline-offset:3px}.download{display:flex;gap:20px;flex-wrap:wrap}details summary{cursor:pointer;font-weight:bold}.case{padding:24px;margin-top:25px}.case img{border:1px solid #edf0f4}footer{color:var(--muted);font-size:13px;padding-top:20px}@media(max-width:700px){main{padding:20px 12px}h1{font-size:28px}section,.case{padding:16px}h2{font-size:22px}.rate-tabs{gap:6px}button{padding:5px 10px}}
</style></head><body><main><header><div class="eyebrow">案例三 / 步骤四 / KODAK24</div>
<h1>同样的码率预算，图像保留了什么？</h1>
<p class="lead">先看 24 张图的整体率失真趋势，再进入边缘、纹理与渐变的框选区域。全部图像来自已有实验结果，未重新编码。</p>
<nav><a href="#rd">平均 RD 曲线</a><a href="#gains">逐图差异</a><a href="#visual">框选与放大</a><a href="#method">口径与复现</a></nav></header>
<section id="rd"><h2>01 · 整体趋势：质量随码率提高</h2>
<p>0.25 bpp 档两者平均 PSNR 接近，SPIHT 平均 SSIM 较高；0.50–1.50 bpp 档，本次 JPEG 实现的两项平均质量指标均较高。</p>
<a href="curves/rd_overview.png" target="_blank" rel="noopener"><img src="curves/rd_overview.png" alt="JPEG 和 SPIHT 的平均 PSNR 与 SSIM 率失真曲线"></a>
<p class="small">均值不能代表所有图像；这里呈现当前实现的测量结果，不推断所有 JPEG 或 SPIHT 实现的优劣。</p>
<div class="download"><a href="curves/rd_psnr.svg">PSNR 矢量图</a><a href="curves/rd_ssim.svg">SSIM 矢量图</a><a href="curves/rd_overview.svg">组合矢量图</a></div>
<div class="table-wrap"><table><thead><tr><th>目标 bpp</th><th>实际 bpp（J / S）</th><th>PSNR dB（J / S）</th><th>ΔPSNR</th><th>SSIM（J / S）</th><th>ΔSSIM</th></tr></thead><tbody>__TABLE__</tbody></table></div>
<p class="small">J = JPEG，S = SPIHT；Δ = JPEG − SPIHT。每个值来自相同的 24 张测试图。</p></section>
<section id="gains"><h2>02 · 逐图差异：平均领先不等于每张领先</h2><p>展示全部 24 张图与 5 档码率的配对差值，避免只依赖少量示例形成判断。正值为 JPEG 更高，负值为 SPIHT 更高。</p>
<a href="curves/per_image_gains.png" target="_blank" rel="noopener"><img loading="lazy" src="curves/per_image_gains.png" alt="全部图像的 PSNR 和 SSIM 差值热力图"></a>
<p class="small">两幅热力图分别使用独立色标；颜色深浅只能在同一幅图内比较。</p></section>
<section id="visual"><h2>03 · 局部证据：在相同位置看失真</h2>
<p>选择建筑、自然纹理、文字帆面和鸟类四种内容。每张图固定两个 160 × 128 像素观察区，低、中、高三档码率重复使用相同坐标。</p>
<div class="note">先看 0.25 bpp 的块边界、纹理损失与边缘变化，再切换到 0.50 和 1.50 bpp 检查改善程度。红框 A 与青框 B 同时标在三张全图上，下面对应等比例放大。判断振铃时要寻找边缘旁的亮暗波纹，不能把所有模糊都称为振铃。</div>
__CARDS__</section>
<section id="method"><h2>04 · 指标口径与复现</h2>
<ul><li>原图为 Kodak24 无损 RGB 图；PSNR、SSIM 均在 RGB 域计算，data_range=255；SSIM 为三通道平均。</li>
<li>RD 横轴为同档 24 张图的实际 bpp 均值，纵轴为逐图质量指标的均值；连线不是额外测量或拟合。</li>
<li>JPEG bpp 使用完整 .jpg 文件字节数 × 8 / 像素数；SPIHT 使用三个通道有效位流总长 / 像素数，不计 .npz 容器和元数据。当前图表比较的是此实验口径。</li>
<li>局部显示使用最近邻，不做平滑、锐化、对比度增强；框内指标独立计算，不能替代全图指标。</li>
<li>内容示例用于观察现象，不能代替全数据集结论。框选依据为内容类型，并非按某算法胜负筛选。</li>
<li>已有耗时来自不同实现（库 JPEG / 纯 Python SPIHT），本步骤重点展示码率与画质，不据此推断算法固有速度。</li></ul>
<details><summary>文件、数据与运行方式</summary><p>在项目根目录执行：</p><pre>python "步骤四/src/visualize.py"</pre>
<p>只读取步骤一二已有图像和 CSV，不重跑编码；运行时核对所有展示全图的 PSNR、SSIM 与原始记录是否一致。</p>
<div class="download"><a href="data/rd_summary.csv">RD 均值与标准差</a><a href="data/per_image_gains.csv">逐图差值</a><a href="data/roi_metrics.csv">框选坐标与局部指标</a><a href="data/manifest.json">输出清单与验证记录</a></div></details></section>
<footer>本地报告 · 无外部字体、脚本或网络依赖 · PNG 可直接插入实验报告，SVG 可用于排版。</footer></main>
<script>document.querySelectorAll('.case').forEach(card=>{card.querySelectorAll('button').forEach(button=>button.addEventListener('click',()=>{const rate=button.dataset.rate;const path='comparisons/'+card.dataset.name+'_bpp_'+rate+'.png';card.querySelector('img').src=path;card.querySelector('a.full').href=path;card.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));}));});</script></body></html>'''
    error_cards = []
    for case in CASES:
        name = case["image"]
        imgs = "".join(f'<a href="errors/{name}_bpp_{rate:.2f}_error.png" target="_blank" rel="noopener"><img loading="lazy" src="errors/{name}_bpp_{rate:.2f}_error.png" alt="{name} {rate:.2f} bpp 重建误差热力图"></a>' for rate in SHOW_RATES)
        error_cards.append(f'<details><summary>{name} · {case["title"]}</summary>{imgs}</details>')
    error_section = '<section id="errors"><h2>重建误差热力图</h2><p class="small">逐像素 RGB 平均绝对误差；越亮误差越大，所有图共用 0–64 色标，≥64 显示最高色阶。MAE 为全图平均误差。</p>' + "\n".join(error_cards) + '</section>'
    report = report.replace('<section id="method">', error_section + '<section id="method">')
    report = report.replace('<a href="#method">口径与复现</a>', '<a href="#errors">误差热力图</a><a href="#method">口径与复现</a>')
    if (OUT / "profiles/blocking_profile.png").is_file() and (OUT / "profiles/ringing_profile.png").is_file():
        profiles_section = '<section id="profiles"><h2>亮度剖面</h2><p class="small">左图红线为原图取样位置；右图为同一行原始像素的亮度，无平滑。虚线标记 JPEG 的 8 像素块边界。</p>'
        for name, label in [("blocking", "块效应"), ("ringing", "边缘过冲与欠冲")]:
            profiles_section += f'<a href="profiles/{name}_profile.png" target="_blank" rel="noopener"><img loading="lazy" src="profiles/{name}_profile.png" alt="{label}亮度剖面"></a><a href="profiles/{name}_profile.svg">{label}矢量图</a>'
        profiles_section += '<p class="small">两处为经检查选取的局部示例，不代表全数据集统计；曲线中的原图起伏作为自然纹理基准。</p></section>'
        report = report.replace('<section id="method">', profiles_section + '<section id="method">')
        report = report.replace('<a href="#method">口径与复现</a>', '<a href="#profiles">亮度剖面</a><a href="#method">口径与复现</a>')
    (OUT / "index.html").write_text(report.replace("__TABLE__", "".join(tr)).replace("__CARDS__", "\n".join(cards)), encoding="utf-8")


def main():
    setup()
    data = load_data()
    rows = summary(data)
    write_csv(OUT / "data/rd_summary.csv", rows)
    draw_curves(rows, data)
    galleries, roi_rows = [], []
    for case in CASES:
        for rate in SHOW_RATES:
            filename, local = compare(case, rate, data)
            galleries.append(filename)
            roi_rows.extend(local)
            print(f"Generated {filename}", flush=True)
    write_csv(OUT / "data/roi_metrics.csv", roi_rows)
    error_files = draw_errors(data)
    from profiles import draw_profiles
    profile_files = draw_profiles(data, SOURCE, OUT)
    manifest = {"dataset": "Kodak24", "n_images": 24, "rates": RATES, "display_rates": SHOW_RATES,
                "source_records_per_codec": 120, "displayed_reconstructions_metric_checked": 24,
                "local_metric_rows": len(roi_rows), "roi_coordinates": "zero-based [x0,y0,x1,y1), end exclusive",
                "cases": CASES, "comparison_files": galleries, "error_files": error_files, "profile_files": profile_files,
                "error_definition": "mean(abs(reference_RGB - reconstructed_RGB), axis=channels), float32 subtraction",
                "error_shared_color_range": [0, ERROR_MAX], "error_above_limit": "saturated; colorbar top explicitly marked >=64",
                "validation": "All displayed full-image PSNR/SSIM agree with recorded rounding; expected 240 source records and all reconstruction paths checked.",
                "spiht_rate_basis": "effective bitstream bits, excluding container and metadata"}
    (OUT / "data/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(rows, galleries)
    print(f"Done: {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
