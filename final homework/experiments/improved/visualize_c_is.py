import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft Yahei"]
plt.rcParams["axes.unicode_minus"] = False

def read_csv(path):
    with(path).open(encoding="utf-8-sig", newline="") as file:
        data = csv.DictReader(file)
        data = list(data)
    return data

def load_results(results_dir):
    path = results_dir / "settings.json"
    with path.open(encoding="utf-8", newline="") as file:
        settings = json.load(file)
    grid = read_csv(results_dir / "grid_summary.csv")
    summary = read_csv(results_dir / "summary.csv")
    peri = read_csv(results_dir / "per_image.csv")
    return settings, grid, summary, peri

def plot_comparision(summary, out):
    groups = [(2017, "all"), (2019, "all"), (2019, "A"), (2019, "B")]
    methods = ["otsu", "sauvola", "improved", "improved_sauvola"]
    metrics = ["f_measure", "psnr", "drd"]
    titles = ["F-measure ↑", "PSNR(dB) ↑", "DRD ↓"]
    summary_dirc = {
        (int(item["year"]), item["track"], item["method"]):item for item in summary
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    y = np.arange(len(groups))
    height = 0.18

    for i,com in enumerate(metrics):
        for j,method in enumerate(methods):
            values = [float(summary_dirc[(year, track, method)][com]) for year, track in groups]
            axes[i].barh(y + (j - 1.5) * height, values, height =height, label=method)
        axes[i].set_yticks(y)
        axes[i].set_yticklabels(["2017 全部", "2019 全部", "2019 A", "2019 B"])
        axes[i].invert_yaxis()
        axes[i].set_title(titles[i])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "02_method_comparison.png", dpi=200)
    plt.close(fig)

def plot_difference(peri, out):
    peri_dirc = {(int(item["year"]), int(item["id"]), item["method"]):item for item in peri}
    ids = np.arange(1,21)
    fig, axes = plt.subplots(2, 1, figsize=(14,8), sharey=True)
    for ax,year in zip(axes, [2017,2019]):
        diff = [float(peri_dirc[(year, i, "improved_sauvola")]["f_measure"]) - float(peri_dirc[(year, i, "sauvola")]["f_measure"]) for i in ids]
        colors = ["green" if v > 0 else "red" if v < 0 else "gray" for v in diff]
        bars = ax.bar(ids, diff, color=colors)
        ax.axhline(0, color="black", linewidth=1)
        ax.bar_label(bars, fmt="%+.3f", padding=3,fontsize=9)
        ax.margins(y=0.15)
        ax.set_xticks(ids)
        ax.set_xlabel("图像编号")
        ax.set_ylabel("F-measure差值")
        ax.set_title(f"DIBCO {year}")
        if year == 2019:
            ax.axvline(10.5, color="gray", linestyle="--")
    fig.tight_layout()
    fig.savefig(out / "03_f_measure_difference.png", dpi=200)
    plt.close(fig)

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
def plot_case(year, sample, name, box, gray, gt, masks, peri, out):
    methods = ["otsu", "sauvola", "improved", "improved_sauvola"]
    peri_dirc = {
        (int(item["year"]), int(item["id"]), item["method"]): item
        for item in peri
    }
    x0, y0, x1, y1 = box
    ratio = (y1 - y0) / (x1 - x0)
    fig_height = min(14, max(8, 2 * 3.1 * ratio + 1.6))
    fig, axes = plt.subplots(2, 5, figsize=(17, fig_height))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("原始灰度图")
    axes[1, 0].imshow(~gt, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("真实标注")
    cmap = ListedColormap(["white", "black", "red", "blue"])
    for i, method in enumerate(methods, start=1):
        pred = masks[method]
        drd = float(peri_dirc[(year, sample, method)]["drd"])

        axes[0, i].imshow(~pred, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"{method} | 整页DRD: {drd:.2f}")
        tp = pred & gt
        fp = pred & ~gt
        fn = ~pred & gt

        codes = np.select([tp, fp, fn], [1, 2, 3], default=0)

        axes[1, i].imshow(codes, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        axes[1, i].set_title("误差分布")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("lightgray")
            spine.set_linewidth(0.8)

    legend = [
        Patch(facecolor="white", edgecolor="gray", label="正确背景"),
        Patch(color="black", label="正确文字"),
        Patch(color="red", label="误检 FP"),
        Patch(color="blue", label="漏检 FN")
    ]

    fig.legend(handles=legend, loc="lower center", ncol=4)
    fig.suptitle(f"{year} 年 第 {sample} 张图像：{name} | 裁剪区域：{box}")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=3)
    fig.savefig(out / f"case_{year}_{sample:02d}.png", dpi=200)
    plt.close(fig)

from dataset import load_pair, read_pairs
from improved import improved
from otsu import otsu
from sauvola import sauvola
from postprocess import postprocess
from improved_sauvola import improved_sauvola
def generate_cases(project, settings, peri, out):
    cases = [
        (2017, 3, "普通文档退化案例", (1050, 908, 1650, 1308)),
        (2019, 13, "莎草纸改善最明显的案例", (0, 0, 600, 400)),
        (2019, 14, "莎草纸失败案例", (450, 1700, 1050, 2100)),
        (2019, 16, "莎草纸成功案例", (150, 770, 750, 1170)),
    ]
    folder = project / "dataset"
    pairs = {
        (int(item["year"]), int(item["id"])): item
        for item in read_pairs(folder)
    }
    kernel = settings["best_kernel_size"]
    for year, sample, name, box in cases:
        row = pairs[(year, sample)]
        gray, gt = load_pair(
            folder, row,
            foreground_value=settings["foreground_value"]
        )

        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
            raise ValueError(f"{year}/{sample} 的裁剪区域越界")
        roi = np.s_[y0:y1, x0:x1]

        raw = {}
        raw["otsu"] = otsu(gray)[1]
        raw["sauvola"] = sauvola(gray, **settings["sauvola"])[1]
        raw["improved"], _, _, _ = improved(gray, otsu, kernel_size=kernel)
        raw["improved_sauvola"] = improved_sauvola(gray, **settings["improved_sauvola"])[1]
        masks = {}

        for method, mask in raw.items():
            pred = postprocess(mask, **settings["postprocess"])
            masks[method] = pred[roi].copy()

        plot_case(
            year, sample, name, box,
            gray[roi], gt[roi], masks, peri, out
        )

def plot_error_rate(peri, out):
    groups = [(2017, "all"), (2019, "all"), (2019, "A"), (2019, "B")]
    methods = ["sauvola", "improved_sauvola"]
    metrics = ["fpr", "fnr"]
    titles = ["误检率（FPR）↓", "漏检率（FNR）↓"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    y = np.arange(len(groups))
    height = 0.3
    for i, metric in enumerate(metrics):
        for j, method in enumerate(methods):
            values = []
            for year, track in groups:
                group = [
                    row for row in peri
                    if int(row["year"]) == year
                    and row["method"] == method
                    and (track == "all" or row["track"] == track)
                ]
                value = np.mean([float(row[metric]) for row in group]) * 100
                values.append(value)
            bars = axes[i].barh(y + (j-0.5) * height, values, height=height, label=method)
            axes[i].bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
        axes[i].set_yticks(y)
        axes[i].set_yticklabels(["2017 全部", "2019 全部", "2019 A", "2019 B"])
        axes[i].invert_yaxis()
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("百分比（%）")
        axes[i].margins(x=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "04_error_rate_comparison.png", dpi=200)
    plt.close(fig)

def main():
    project = Path(__file__).resolve().parent.parent
    results_dir = project / "results" / "improved_sauvola"
    out = results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    settings, _, summary, peri = load_results(results_dir)
    plot_comparision(summary, out)
    plot_difference(peri,out)
    generate_cases(project, settings, peri, out)
    plot_error_rate(peri, out)
    print(f"图表生成完成，保存至：{out}")

if __name__ == "__main__":
    main()