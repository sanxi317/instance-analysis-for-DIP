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

def plot_grid(grid, best, out):
    sizes = [int(row["kernel_size"]) for row in grid]
    fm = [float(row["f_measure"]) for row in grid]
    psnr = [float(row["psnr"]) for row in grid]
    drd = [float(row["drd"]) for row in grid]
    fig, axes = plt.subplots(1, 3, figsize=(14,5))
    axes[0].plot(sizes, fm, marker="o")
    axes[1].plot(sizes, psnr, marker="o")
    axes[2].plot(sizes, drd, marker="o")
    
    axes[0].set_xlabel("背景估计窗口大小")
    axes[1].set_xlabel("背景估计窗口大小")
    axes[2].set_xlabel("背景估计窗口大小")

    axes[0].set_ylabel("F-measure")
    axes[1].set_ylabel("PSNR(dB)")
    axes[2].set_ylabel("DRD")

    axes[0].set_title("背景估计大小与F-measure的关系")
    axes[1].set_title("背景估计大小与PSNR的关系")
    axes[2].set_title("背景估计大小与DRD的关系")

    axes[0].set_xticks(sizes)
    axes[1].set_xticks(sizes)
    axes[2].set_xticks(sizes)

    axes[0].grid()
    axes[1].grid()
    axes[2].grid()

    axes[0].axvline(best, color="red", linestyle="--")
    axes[1].axvline(best, color="red", linestyle="--")
    axes[2].axvline(best, color="red", linestyle="--")

    fig.tight_layout()
    fig.savefig(out / "01_kernel_sensitivity.png", dpi=200)
    plt.close(fig)

def plot_comparision(summary, out):
    groups = [(2017, "all"), (2019, "all"), (2019, "A"), (2019, "B")]
    methods = ["otsu", "sauvola", "improved"]
    metrics = ["f_measure", "psnr", "drd"]
    titles = ["F-measure ↑", "PSNR(dB) ↑", "DRD ↓"]
    summary_dirc = {
        (int(item["year"]), item["track"], item["method"]):item for item in summary
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    y = np.arange(len(groups))
    height = 0.25

    for i,com in enumerate(metrics):
        for j,method in enumerate(methods):
            values = [float(summary_dirc[(year, track, method)][com]) for year, track in groups]
            axes[i].barh(y + (j - 1) * height, values, height =height, label=method)
        axes[i].set_yticks(y)
        axes[i].set_yticklabels(["2017 全部", "2019 全部", "2019 A", "2019 B"])
        axes[i].invert_yaxis()
        axes[i].set_title(titles[i])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "02_method_comparison.png", dpi=200)
    plt.close(fig)

def plot_drd(peri, out):
    ids = np.arange(1, 21)
    peri_dirc = {
        (int(item["year"]), int(item["id"]), item["method"]):item for item in peri
    }
    diff = [
        float(peri_dirc[(2019, i, "improved")]["drd"])-float(peri_dirc[(2019, i, "sauvola")]["drd"])
        for i in ids
    ]
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["red" if v > 0 else "green" for v in diff]
    bars = ax.bar(ids, diff, color=colors)
    ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=9)
    ax.margins(y=0.15)
    ax.axhline(0, color="black")
    ax.axvline(10.5, color="gray", linestyle="--")
    ax.set_xticks(ids)

    ax.text(5.5, -0.12, "A组：历史文档",
    transform=ax.get_xaxis_transform(), ha="center")
    ax.text(15.5, -0.12, "B组：莎草纸",
    transform=ax.get_xaxis_transform(), ha="center")

    legend = [
        Patch(color="red", label="Improved 失真更大"),
        Patch(color="green", label="Improved 失真不大于 Sauvola")
    ]
    ax.legend(handles=legend, loc="upper left")

    ax.set_ylabel("DRD 差值")
    ax.set_title("2019 年 Improved 与 Sauvola 的 DRD 差值")
    fig.tight_layout()
    fig.savefig(out / "03_drd_by_page.png", dpi=200)
    plt.close(fig)

def plot_process(gray, bg, normalized, final, gt, roi, kernel, threshold, out):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    images = [gray[roi], bg[roi], normalized[roi], ~final[roi] * 255, ~gt[roi] * 255]
    titles = ["原始灰度图", "估计背景图", "归一化灰度图", "二值化结果", "真实标注"]
    for i,image in enumerate(images):
        axes[i].imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[i].set_title(titles[i])
        axes[i].axis("off")
    fig.suptitle(f"背景校正过程(窗口大小：{kernel},阈值:{threshold})")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "04_background_process.png", dpi=200)
    plt.close(fig)

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
def plot_case(year, sample, name, box, gray, gt, masks, peri, out):
    methods = ["otsu", "sauvola", "improved"]
    peri_dirc = {
        (int(item["year"]), int(item["id"]), item["method"]): item
        for item in peri
    }
    x0, y0, x1, y1 = box
    ratio = (y1 - y0) / (x1 - x0)
    fig_height = min(14, max(6, 2 * 3.1 * ratio + 1.6))
    fig, axes = plt.subplots(2, 4, figsize=(14, fig_height))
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
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / f"case_{year}_{sample:02d}.png", dpi=200)
    plt.close(fig)

from dataset import load_pair, read_pairs
from improved import improved
from otsu import otsu
from sauvola import sauvola
from postprocess import postprocess
def generate_cases(project, settings, peri, out):
    cases = [
        (2017, 10, "纸面污渍", (990, 640, 1250, 835)),
        (2017, 1, "透印区域", (45, 490, 570, 1190)),
        (2017, 9, "局部暗背景", (1500, 520, 1736, 801)),
        (2017, 17, "浅色笔画", (330, 1100, 713, 2080)),
        (2019, 14, "莎草纸纹理", (1530, 1320, 2370, 1990))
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
        raw["improved"], bg, normalized, threshold = improved(
            gray, otsu, kernel_size=kernel
        )
        masks = {}

        for method, mask in raw.items():
            pred = postprocess(mask, **settings["postprocess"])
            masks[method] = pred[roi].copy()

            if year == 2017 and sample == 10 and method == "improved":
                plot_process(
                    gray, bg, normalized, pred, gt,
                    roi, kernel, threshold, out
                )

        plot_case(
            year, sample, name, box,
            gray[roi], gt[roi], masks, peri, out
        )

def main():
    project = Path(__file__).resolve().parent.parent
    results_dir = project / "results" / "improved"
    out = results_dir / "figures_test"
    out.mkdir(parents=True, exist_ok=True)

    settings, grid, summary, peri = load_results(results_dir)
    plot_grid(grid, settings["best_kernel_size"], out)
    plot_comparision(summary, out)
    plot_drd(peri, out)
    generate_cases(project, settings, peri, out)

    print(f"图表生成完成，保存至：{out}")

if __name__ == "__main__":
    main()