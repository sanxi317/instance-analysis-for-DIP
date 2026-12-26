"""Fixed-parameter validation of local Frangi thresholds on images 23–40."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import scheme_b_baseline as original
import scheme_b_improved as frangi_base
import scheme_b_refined as refined
import scheme_b_local_threshold as adaptive
from scheme_a import EDGE_BAND, summarize, write_csv
from validate_b_improved import changes, summarize_regions, VISUAL_DISC_CENTERS

SCHEME_DIR = Path(__file__).resolve().parent
SOURCE = SCHEME_DIR.parent / "data" / "DRIVE" / "training"
PREVIOUS_RESULTS = SCHEME_DIR / "results_refined_23_40"
OUTPUT = SCHEME_DIR / "results_local_threshold_23_40"
IMAGE_IDS = tuple(range(23, 41))
METHODS = ("previous", "fixed_control", "adaptive")


def compare_metrics(rows):
    keys = ("accuracy", "sensitivity", "specificity", "precision", "dice", "thin_centerline_recall",
            "roc_auc", "fp", "interior_false_positives", "edge_vessel_recall", "edge_false_positives",
            "disc_vessel_recall", "disc_false_positives")
    comparisons = []
    for image_id in IMAGE_IDS:
        methods = {row["method"]: row for row in rows if row["image_id"] == image_id}
        comparison = {"image_id": image_id}
        for key in keys:
            for method in METHODS:
                comparison[f"{method}_{key}"] = methods[method][key]
            comparison[f"delta_{key}"] = methods["adaptive"][key] - methods["previous"][key]
            comparison[f"delta_vs_control_{key}"] = methods["adaptive"][key] - methods["fixed_control"][key]
        comparisons.append(comparison)
    return comparisons


def plot_changes(comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    ids = [row["image_id"] for row in comparisons]
    interior = [row["delta_interior_false_positives"] for row in comparisons]
    thin = [row["delta_thin_centerline_recall"] * 100 for row in comparisons]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, values, title, ylabel in ((axes[0], interior, "内部误检：负值表示减少", "误检像素变化"),
                                      (axes[1], thin, "细血管召回率：正值表示提高", "变化（百分点）")):
        ax.bar(ids, values, color=["#E17A58" if v > 0 else "#427DA1" for v in values], width=0.75)
        ax.axhline(0, color="#333", linewidth=0.8)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#dddddd", alpha=0.65)
        ax.set_axisbelow(True)
    axes[1].set_xticks(ids)
    axes[1].set_xlabel("图号")
    fig.suptitle("18 张图局部阈值改进前后逐图变化", fontsize=17, y=0.985)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.94))
    fig.savefig(OUTPUT / "per_image_changes.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_focus(records):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"tp": (235, 241, 245), "fp": (255, 150, 53), "fn": (57, 167, 255)}

    def overlay(prediction, truth, fov):
        panel = np.zeros((*truth.shape, 3), dtype=np.uint8)
        panel[prediction & truth] = colors["tp"]
        panel[prediction & ~truth & fov] = colors["fp"]
        panel[~prediction & truth] = colors["fn"]
        return panel

    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.6))
    for row, record in enumerate(records):
        panels = [record["rgb"]] + [overlay(record[method], record["truth"], record["fov"]) for method in METHODS]
        for ax, panel in zip(axes[row], panels, strict=True):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f'{record["image_id"]} 号图', fontsize=12)
    for ax, name in zip(axes[0], ("原图", "上版固定阈值", "固定阈值对照", "局部自适应阈值"), strict=True):
        ax.set_title(name, fontsize=12, pad=6)
    fig.suptitle("26、34 号图的分割效果对比", fontsize=18, y=0.985)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.942),
               ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(top=0.86, bottom=0.02, left=0.04, right=0.985, wspace=0.045, hspace=0.085)
    fig.savefig(OUTPUT / "comparison_26_34.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig = plt.figure(figsize=(12.1, 8.4))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.045])
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(2)])
    gradient = plt.get_cmap("turbo").copy()
    gradient.set_bad("black")
    threshold_limits = (min(float(r["growth_threshold_map"][r["fov"]].min()) for r in records),
                        max(float(r["growth_threshold_map"][r["fov"]].max()) for r in records))
    artists = []
    for row, record in enumerate(records):
        for ax, panel, (vmin, vmax) in zip(axes[row],
            (record["raw"], record["local_mean"], record["growth_threshold_map"]),
            ((0, 1), (0, adaptive.MEAN_RESPONSE_CAP), threshold_limits), strict=True):
            artist = ax.imshow(np.ma.array(panel, mask=~record["fov"]), cmap=gradient,
                               vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                artists.append(artist)
        axes[row, 0].set_ylabel(f'{record["image_id"]} 号图', fontsize=12)
    for ax, title in zip(axes[0], ("共同连续响应", "局部截断均值", "局部生长阈值"), strict=True):
        ax.set_title(title, fontsize=13, pad=8)
    for col, artist in enumerate(artists):
        fig.colorbar(artist, cax=fig.add_subplot(grid[-1, col]), orientation="horizontal")
    fig.suptitle("26、34 号图的局部阈值分布", fontsize=18, y=0.98)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.91, bottom=0.08, wspace=0.10, hspace=0.10)
    fig.savefig(OUTPUT / "threshold_maps_26_34.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    for method in METHODS:
        (OUTPUT / method).mkdir(parents=True, exist_ok=True)
    with (PREVIOUS_RESULTS / "metrics.csv").open(newline="", encoding="utf-8") as source:
        expected = {int(row["image_id"]): row for row in csv.DictReader(source) if row["method"] == "refined"}
    metrics, region_rows, threshold_rows, focus = [], [], [], []
    for image_id in IMAGE_IDS:
        rgb, green, fov = refined.read_input(SOURCE, image_id)
        manual = original.load_binary(SOURCE / "1st_manual" / f"{image_id:02d}_manual1.gif")
        truth = manual & fov
        old, raw, old_stage = refined.segment_vessels(green, fov)
        assert np.array_equal(old, original.load_binary(PREVIOUS_RESULTS / "refined" / f"{image_id}.png"))
        decision, stage = adaptive.adaptive_decision_score(raw, fov, old_stage["disc_center"])
        new = adaptive.grow_from_score(decision, fov, adaptive.GROWTH_THRESHOLD, adaptive.SEED_THRESHOLD)
        control = adaptive.grow_from_score(raw, fov, adaptive.CONTROL_GROWTH_THRESHOLD, adaptive.CONTROL_SEED_THRESHOLD)
        smooth, distance = refined.prepare(green, fov)
        old_center, _, disc = frangi_base.optic_disc_neighborhood(smooth, fov, distance)
        visual_center = VISUAL_DISC_CENTERS.get(image_id, old_center)
        yy, xx = np.indices(fov.shape)
        disc_visual = fov & (np.hypot(xx - visual_center[0], yy - visual_center[1]) <= frangi_base.DISC_EVALUATION_RADIUS)
        edge = fov & (distance <= EDGE_BAND)
        interior = fov & ~edge
        thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
        for method, prediction, score in (("previous", old, raw), ("fixed_control", control, raw), ("adaptive", new, decision)):
            assert prediction.shape == fov.shape and not (prediction & ~fov).any()
            rates = frangi_base.measure(prediction, score, manual, fov, disc)
            if method == "previous":
                assert all(float(expected[image_id][key]) == float(value) for key, value in rates.items()), image_id
            metrics.append({"image_id": image_id, "method": method, **rates})
            Image.fromarray(prediction.astype(np.uint8) * 255).save(OUTPUT / method / f"{image_id}.png")
        for name, mask in (("full_fov", fov), ("thin_centerline", thin), ("interior", interior),
                           ("interior_non_disc", interior & ~disc_visual), ("disc", disc), ("disc_visual", disc_visual),
                           ("edge", edge), ("disc_visual_thin_centerline", disc_visual & thin),
                           ("edge_thin_centerline", edge & thin)):
            region_rows.append(changes(image_id, name, mask, truth, old, new))
        thresholds = stage["growth_threshold_map"][fov]
        percentiles = np.percentile(thresholds, (0, 10, 50, 90, 100))
        threshold_rows.append({"image_id": image_id, **{f"growth_threshold_p{p}": float(v)
                               for p, v in zip((0, 10, 50, 90, 100), percentiles, strict=True)}})
        if image_id in (26, 34):
            focus.append({"image_id": image_id, "rgb": rgb, "fov": fov, "truth": truth, "previous": old,
                          "fixed_control": control, "adaptive": new, "raw": raw, **stage})
        print(f"{image_id} completed", flush=True)

    summaries = []
    for method in METHODS:
        selected = [row for row in metrics if row["method"] == method]
        totals = summarize(method, selected)
        for key in ("disc_vessel_hits", "disc_vessel_pixels", "disc_false_positives"):
            totals[key] = sum(row[key] for row in selected)
        totals["disc_vessel_recall"] = totals["disc_vessel_hits"] / totals["disc_vessel_pixels"]
        summaries.append(totals)
    comparisons = compare_metrics(metrics)
    write_csv(OUTPUT / "metrics.csv", metrics)
    write_csv(OUTPUT / "summary.csv", summaries)
    write_csv(OUTPUT / "per_image_comparison.csv", comparisons)
    write_csv(OUTPUT / "region_changes.csv", region_rows)
    write_csv(OUTPUT / "region_summary.csv", summarize_regions(region_rows))
    write_csv(OUTPUT / "threshold_distribution.csv", threshold_rows)
    plot_changes(comparisons)
    plot_focus(focus)


if __name__ == "__main__":
    main()
