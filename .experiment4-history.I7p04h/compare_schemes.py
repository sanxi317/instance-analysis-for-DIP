"""Compare and verify the final DRIVE experiment outputs from scheme A and scheme B."""

import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "方案A"))
from scheme_a import evaluate, load_binary, summarize, write_csv

DATA = ROOT / "data" / "DRIVE"
SCHEMES = {"A": ROOT / "方案A" / "results", "B": ROOT / "方案B" / "results"}
OUTPUT = ROOT / "comparison"
COMMON_METRICS = (
    "accuracy", "sensitivity", "specificity", "precision", "dice", "roc_auc",
    "thin_centerline_recall", "edge_vessel_recall", "tp", "tn", "fp", "fn",
    "edge_false_positives", "interior_false_positives",
)


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            parsed = {"group": row["group"]}
            for key, value in row.items():
                if key != "group":
                    parsed[key] = int(value) if value.isdigit() else float(value)
            rows.append(parsed)
    return rows


def verify_scheme(results_dir, rows):
    indexed = {int(row["image_id"]): row for row in rows}
    labeled_ids = set()
    for split in ("training", "test"):
        source = DATA / split
        images = sorted((source / "images").glob(f"*_{split}.tif"))
        ids = [int(image.stem.split("_", 1)[0]) for image in images]
        assert len(ids) == 20, f"Unexpected {split} count"
        assert {path.name for path in (results_dir / split).glob("*.png")} == {f"{i:02d}.png" for i in ids}
        for image_id in ids:
            with Image.open(results_dir / split / f"{image_id:02d}.png") as image:
                mask = np.asarray(image.convert("L"))
            fov = load_binary(source / "mask" / f"{image_id:02d}_{split}_mask.gif")
            assert mask.shape == fov.shape and np.isin(mask, (0, 255)).all()
            prediction = mask == 255
            assert not (prediction & ~fov).any(), f"Prediction outside FOV for {image_id}"
            if split == "training":
                manual = load_binary(source / "1st_manual" / f"{image_id:02d}_manual1.gif")
                measured = evaluate(prediction, np.zeros(mask.shape, dtype=np.float32), manual, fov)
                # AUC comes from the actual continuous response during each scheme's batch run.
                assert all(np.isclose(indexed[image_id][key], value, rtol=0, atol=1e-12)
                           for key, value in measured.items() if key != "roc_auc"), image_id
                expected_group = "development" if image_id in (21, 22) else "held_out"
                assert indexed[image_id]["group"] == expected_group
                assert 0 <= indexed[image_id]["roc_auc"] <= 1
                labeled_ids.add(image_id)
    assert set(indexed) == labeled_ids


def compare(rows_by_scheme):
    summaries = []
    for group in ("development", "held_out", "all_labeled"):
        for scheme, rows in rows_by_scheme.items():
            selected = rows if group == "all_labeled" else [row for row in rows if row["group"] == group]
            summaries.append({"scheme": scheme, **summarize(group, selected)})
    indexed = {scheme: {int(row["image_id"]): row for row in rows} for scheme, rows in rows_by_scheme.items()}
    comparisons = []
    for image_id in sorted(indexed["A"]):
        a, b = indexed["A"][image_id], indexed["B"][image_id]
        item = {"image_id": image_id, "group": a["group"]}
        for key in COMMON_METRICS:
            item[f"A_{key}"] = a[key]
            item[f"B_{key}"] = b[key]
            item[f"B_minus_A_{key}"] = b[key] - a[key]
        comparisons.append(item)
    return summaries, comparisons


def plot_results():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    colors = {"tp": (235, 241, 245), "fp": (255, 150, 53), "fn": (57, 167, 255)}

    def overlay(prediction, truth, fov):
        panel = np.zeros((*truth.shape, 3), dtype=np.uint8)
        panel[prediction & truth] = colors["tp"]
        panel[prediction & ~truth & fov] = colors["fp"]
        panel[~prediction & truth] = colors["fn"]
        return panel

    def panel(ax, data):
        ax.imshow(data, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    training = DATA / "training"
    examples = (21, 26, 34, 38)
    fig, axes = plt.subplots(len(examples), 4, figsize=(12.6, 13.1))
    for row, image_id in enumerate(examples):
        with Image.open(training / "images" / f"{image_id:02d}_training.tif") as source:
            rgb = np.asarray(source.convert("RGB"))
        fov = load_binary(training / "mask" / f"{image_id:02d}_training_mask.gif")
        truth = load_binary(training / "1st_manual" / f"{image_id:02d}_manual1.gif") & fov
        a, b = (load_binary(results / "training" / f"{image_id:02d}.png") for results in SCHEMES.values())
        for ax, image in zip(axes[row], (rgb, truth, overlay(a, truth, fov), overlay(b, truth, fov)), strict=True):
            panel(ax, image)
        axes[row, 0].set_ylabel(f"{image_id} 号图", fontsize=12)
    for ax, name in zip(axes[0], ("原图", "人工标注", "方案 A · MF-FDOG", "方案 B · Frangi + 局部阈值"), strict=True):
        ax.set_title(name, fontsize=12, pad=6)
    fig.suptitle("两种方案在带标注图像上的分割对比", fontsize=19, y=0.985)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.952),
               ncol=3, frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.015, top=0.885, wspace=0.045, hspace=0.045)
    fig.savefig(OUTPUT / "comparison_training.png", dpi=160, facecolor="white")
    plt.close(fig)

    test = DATA / "test"
    examples = (1, 20)
    fig, axes = plt.subplots(len(examples), 3, figsize=(11.0, 7.9))
    for row, image_id in enumerate(examples):
        with Image.open(test / "images" / f"{image_id:02d}_test.tif") as source:
            rgb = np.asarray(source.convert("RGB"))
        a, b = (load_binary(results / "test" / f"{image_id:02d}.png") for results in SCHEMES.values())
        for ax, image in zip(axes[row], (rgb, a, b), strict=True):
            panel(ax, image)
        axes[row, 0].set_ylabel(f"{image_id:02d} 号图", fontsize=12)
    for ax, name in zip(axes[0], ("原图", "方案 A 分割", "方案 B 分割"), strict=True):
        ax.set_title(name, fontsize=13, pad=6)
    fig.suptitle("测试图像分割示例（当前数据未附人工标注）", fontsize=17, y=0.985)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.91, bottom=0.015, wspace=0.055, hspace=0.07)
    fig.savefig(OUTPUT / "comparison_test.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    rows_by_scheme = {}
    for scheme, results_dir in SCHEMES.items():
        rows = read_rows(results_dir / "metrics.csv")
        verify_scheme(results_dir, rows)
        rows_by_scheme[scheme] = rows
        print(f"Scheme {scheme}: verified 40 masks and 20 labeled image rows", flush=True)
    summaries, comparisons = compare(rows_by_scheme)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "summary.csv", summaries)
    write_csv(OUTPUT / "per_image.csv", comparisons)
    plot_results()
    print(f"Comparison: {OUTPUT}")


if __name__ == "__main__":
    main()
