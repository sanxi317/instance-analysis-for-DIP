"""报告用亮度剖面：固定原图位置，比较原图、JPEG、SPIHT 的逐像素亮度。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


PROFILE_CASES = [
    {"kind": "blocking", "title": "块效应", "image": "kodim16", "rate": 0.25,
     "y": 146, "x_start": 368, "x_end_exclusive": 432, "crop": [320, 100, 480, 196]},
    {"kind": "ringing", "title": "边缘过冲与欠冲", "image": "kodim05", "rate": 0.25,
     "y": 42, "x_start": 566, "x_end_exclusive": 591, "crop": [550, 12, 610, 78]},
]
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def luminance(rgb):
    # 在 RGB 码值上定义 BT.601 加权亮度，保留浮点数，不做 gamma 线性化或舍入。
    return np.asarray(rgb, dtype=np.float64) @ LUMA_WEIGHTS


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def csv_out(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def draw_profiles(data, source, out):
    directory = out / "profiles"
    directory.mkdir(parents=True, exist_ok=True)
    labels = {"original": "原图", "jpeg": "JPEG", "spiht": "SPIHT"}
    colors = {"original": "#263238", "jpeg": "#2463b4", "spiht": "#d46228"}
    stats = []
    files = []
    for case in PROFILE_CASES:
        name, rate = case["image"], case["rate"]
        arrays = {"original": image(source / "picture" / f"{name}.png")}
        for codec in ["jpeg", "spiht"]:
            arrays[codec] = image(source / "out/reconstructed" / codec / f"bpp_{rate:.2f}" / f"{name}.png")
        if len({a.shape for a in arrays.values()}) != 1:
            raise ValueError(f"剖面图像尺寸不一致：{name}")
        y, start, end = case["y"], case["x_start"], case["x_end_exclusive"]
        h, w = arrays["original"].shape[:2]
        x0, y0, x1, y1 = case["crop"]
        if not (0 <= y0 <= y < y1 <= h and 0 <= x0 <= start < end <= x1 <= w):
            raise ValueError(f"取样坐标越界：{case}")
        x = np.arange(start, end)
        curves = {codec: luminance(a[y, start:end]) for codec, a in arrays.items()}
        boundaries = np.arange((start // 8 + 1) * 8, end, 8)
        boundary_indices = boundaries - start - 1
        nonboundary = np.ones(end - start - 1, dtype=bool)
        nonboundary[boundary_indices] = False

        fig = plt.figure(figsize=(10.8, 3.7))
        grid = fig.add_gridspec(1, 2, left=0.055, right=0.98, bottom=0.18, top=0.82,
                               width_ratios=[1.05, 2.5], wspace=0.23)
        ax_image = fig.add_subplot(grid[0, 0])
        ax = fig.add_subplot(grid[0, 1])
        fig.suptitle(f"{case['title']} · {name} · {rate:.2f} bpp", fontsize=14, y=0.97)
        ax_image.imshow(arrays["original"][y0:y1, x0:x1], interpolation="nearest",
                        extent=[x0-.5, x1-.5, y1-.5, y0-.5])
        ax_image.plot([start, end-1], [y, y], color="#d62d40", lw=1.5)
        ax_image.scatter([start, end-1], [y, y], color="#d62d40", s=12)
        ax_image.set_title("原图取样位置", fontsize=11)
        ax_image.set_xlabel("x / pixel", fontsize=10)
        ax_image.set_ylabel("y / pixel", fontsize=10)
        ax_image.tick_params(labelsize=9)
        ax.set_title(f"亮度剖面（y = {y}）", fontsize=11)
        for codec, values in curves.items():
            ax.plot(x, values, color=colors[codec], lw=1.7, label=labels[codec],
                    marker="o" if case["kind"] == "ringing" else None, ms=2.5)
        ax.set_xlabel("x / pixel", fontsize=10)
        ax.set_ylabel("Y", fontsize=11)
        ax.set_xlim(start - .5, end - .5)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", alpha=.17)
        if case["kind"] == "blocking":
            for boundary in boundaries:
                # 像素中心为整数：块边界位于 k-1 与 k 之间。
                ax.axvline(boundary-.5, color="#83909e", linestyle="--", lw=.8, alpha=.7, zorder=0)
            handles, text = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], color="#83909e", linestyle="--", lw=.8))
            text.append("8 px 块边界")
            ax.set_ylim(119, 159)
            ax.set_xticks(np.arange(start, end+1, 8))
            ax.legend(handles, text, fontsize=9, frameon=False, loc="lower left", ncol=2)
            ax.annotate("跳变", xy=(415.5, curves["jpeg"][416-start]), xytext=(401, 154.5),
                        fontsize=9, color=colors["jpeg"],
                        arrowprops=dict(arrowstyle="->", color=colors["jpeg"], lw=.9))
        else:
            ax.set_ylim(35, 268)
            ax.set_xticks([566, 570, 574, 578, 582, 586, 590])
            ax.legend(fontsize=9, frameon=False, loc="upper right")
            ax.annotate("过冲", xy=(574, curves["spiht"][574-start]), xytext=(569.5, 251),
                        fontsize=9, color=colors["spiht"],
                        arrowprops=dict(arrowstyle="->", color=colors["spiht"], lw=.9))
            ax.annotate("欠冲", xy=(582, curves["jpeg"][582-start]), xytext=(585, 40),
                        fontsize=9, color=colors["jpeg"],
                        arrowprops=dict(arrowstyle="->", color=colors["jpeg"], lw=.9))
        stem = directory / f"{case['kind']}_profile"
        fig.savefig(stem.with_suffix(".png"), dpi=260)
        fig.savefig(stem.with_suffix(".svg"))
        plt.close(fig)
        files.append(stem.name + ".png")

        records = []
        for i, pixel_x in enumerate(x):
            records.append({"image": name, "target_bpp": rate, "x": int(pixel_x), "y": y,
                            "original_Y": float(curves["original"][i]), "jpeg_Y": float(curves["jpeg"][i]),
                            "spiht_Y": float(curves["spiht"][i]),
                            "jpeg_error_Y": float(curves["jpeg"][i]-curves["original"][i]),
                            "spiht_error_Y": float(curves["spiht"][i]-curves["original"][i])})
        csv_out(out / "data" / f"{case['kind']}_profile.csv", records)
        for codec, values in curves.items():
            jumps = np.abs(np.diff(values))
            stats.append({"kind": case["kind"], "image": name, "target_bpp": rate, "codec": codec,
                          "actual_bpp": "" if codec == "original" else data[codec][name, rate]["actual_bpp"],
                          "boundary_mean_abs_jump": float(jumps[boundary_indices].mean()),
                          "nonboundary_mean_abs_jump": float(jumps[nonboundary].mean()),
                          "boundary_max_abs_jump": float(jumps[boundary_indices].max())})
        print(f"Generated {stem.name}", flush=True)
    csv_out(out / "data/profile_statistics.csv", stats)
    selection = {
        "cases": PROFILE_CASES, "coordinate_convention": "zero-based original pixels; end exclusive",
        "luminance": "Y = 0.299 R + 0.587 G + 0.114 B on 8-bit RGB code values; no rounding",
        "sampling": "one horizontal row, no averaging, smoothing, interpolation or alignment changes",
        "block_boundaries": "k - 0.5 for pixel indices k divisible by 8; original image origin is (0,0)",
        "selection": "Exploratory illustration: checked natural edges with comparatively flat flanks and smooth regions; fixed these coordinates after inspecting measured curves. Not dataset-wide evidence.",
        "ringing_annotations": [
            {"codec": "spiht", "x": 574, "original_Y": 222.639, "reconstructed_Y": 248.129, "phenomenon": "local overshoot"},
            {"codec": "jpeg", "x": 582, "original_Y": 80.044, "reconstructed_Y": 48.811, "phenomenon": "local undershoot"},
        ],
        "outputs": files,
    }
    # 注释数值直接取自真实取样点，避免手抄误差。
    ring = PROFILE_CASES[1]
    ref = luminance(image(source / "picture" / f"{ring['image']}.png"))
    for annotation in selection["ringing_annotations"]:
        rec = luminance(image(source / "out/reconstructed" / annotation["codec"] / "bpp_0.25" / f"{ring['image']}.png"))
        annotation["original_Y"] = float(ref[ring["y"], annotation["x"]])
        annotation["reconstructed_Y"] = float(rec[ring["y"], annotation["x"]])
    (out / "data/profile_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    return files


if __name__ == "__main__":
    from visualize import SOURCE, OUT, setup, load_data, summary, write_report
    setup()
    data = load_data()
    files = draw_profiles(data, SOURCE, OUT)
    manifest_path = OUT / "data/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["profile_files"] = files
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(summary(data), [])
