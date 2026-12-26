"""Validate the frozen Frangi improvement on DRIVE training images 23–40."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import scheme_b_baseline as original
import scheme_b_improved as improved
from scheme_a import EDGE_BAND, summarize, write_csv

SCHEME_DIR = Path(__file__).resolve().parent
SOURCE = SCHEME_DIR.parent / "data" / "DRIVE" / "training"
OUTPUT = SCHEME_DIR / "results_improved_23_40"
IMAGE_IDS = tuple(range(23, 41))
# Approximate centers read from the original color images when the automatic
# bright-region center missed or was visibly offset from the optic disc.
# These are used only for an additional evaluation, never for segmentation.
VISUAL_DISC_CENTERS = {23: (430, 230), 31: (390, 249), 34: (350, 230)}


def changes(image_id, region_name, region, truth, old, new):
    """Count gains and losses against the same manual annotation within a region."""
    positive = truth & region
    negative = ~truth & region
    counts = {
        "truth_pixels": int(positive.sum()),
        "baseline_tp": int((old & positive).sum()),
        "improved_tp": int((new & positive).sum()),
        "lost_tp": int((old & ~new & positive).sum()),
        "gained_tp": int((~old & new & positive).sum()),
        "baseline_fp": int((old & negative).sum()),
        "improved_fp": int((new & negative).sum()),
        "removed_fp": int((old & ~new & negative).sum()),
        "added_fp": int((~old & new & negative).sum()),
    }
    assert counts["improved_tp"] - counts["baseline_tp"] == counts["gained_tp"] - counts["lost_tp"]
    assert counts["improved_fp"] - counts["baseline_fp"] == counts["added_fp"] - counts["removed_fp"]
    return {"image_id": image_id, "region": region_name, **counts}


def summarize_regions(rows):
    summaries = []
    for region in dict.fromkeys(row["region"] for row in rows):
        selected = [row for row in rows if row["region"] == region]
        keys = [key for key in selected[0] if key not in ("image_id", "region")]
        totals = {key: sum(row[key] for row in selected) for key in keys}
        negative_count = sum(row["improved_tp"] < row["baseline_tp"] for row in selected)
        positive_count = sum(row["improved_tp"] > row["baseline_tp"] for row in selected)
        summaries.append({
            "region": region,
            **totals,
            "baseline_recall": totals["baseline_tp"] / totals["truth_pixels"],
            "improved_recall": totals["improved_tp"] / totals["truth_pixels"],
            "images_tp_decreased": negative_count,
            "images_tp_increased": positive_count,
            "images_tp_unchanged": len(selected) - negative_count - positive_count,
            "images_with_lost_tp": sum(row["lost_tp"] > 0 for row in selected),
        })
    return summaries


def make_figures(records, region_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    fig, axes = plt.subplots(3, 6, figsize=(13.6, 7.5))
    for ax, record in zip(axes.ravel(), records, strict=True):
        ax.imshow(record["rgb"])
        ax.add_patch(Circle(record["center"], improved.DISC_EVALUATION_RADIUS,
                            fill=False, color="#68F3B7", linewidth=1.4, linestyle="--"))
        ax.set_title(f'{record["image_id"]} 号图', fontsize=12)
        ax.axis("off")
    fig.suptitle("18 张验证图的自动视盘附近统计区域", fontsize=17, y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.92, wspace=0.04, hspace=0.11)
    fig.savefig(OUTPUT / "disc_regions.png", dpi=160, facecolor="white")
    plt.close(fig)

    records_by_id = {record["image_id"]: record for record in records}
    fig, axes = plt.subplots(1, len(VISUAL_DISC_CENTERS), figsize=(11.5, 4.2))
    for ax, image_id in zip(axes, VISUAL_DISC_CENTERS, strict=True):
        record = records_by_id[image_id]
        ax.imshow(record["rgb"])
        for name, color in (("center", "#68F3B7"), ("visual_center", "#F6A7FF")):
            ax.add_patch(Circle(record[name], improved.DISC_EVALUATION_RADIUS,
                                fill=False, color=color, linewidth=1.7, linestyle="--"))
        ax.set_title(f"{image_id} 号图", fontsize=12)
        ax.axis("off")
    fig.suptitle("视盘位置偏差的目视核对", fontsize=17, y=0.98)
    fig.legend(handles=[Patch(color="#68F3B7", label="自动中心"),
                        Patch(color="#F6A7FF", label="目视估计中心（仅补充评价）")],
               loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.78, wspace=0.04)
    fig.savefig(OUTPUT / "disc_locator_check.png", dpi=160, facecolor="white")
    plt.close(fig)

    colors = {"retained": (240, 241, 245), "lost": (250, 81, 82), "gained": (59, 212, 143)}
    disc_cases = sorted((row for row in region_rows if row["region"] == "disc_visual"),
                        key=lambda row: row["lost_tp"], reverse=True)[:3]
    edge_cases = sorted((row for row in region_rows if row["region"] == "edge"),
                        key=lambda row: row["lost_tp"], reverse=True)[:3]
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.0))
    for row, selected in enumerate((disc_cases, edge_cases)):
        for ax, counts in zip(axes[row], selected, strict=True):
            record = records_by_id[counts["image_id"]]
            region = record[counts["region"]]
            truth = record["truth"]
            old, new = record["old"], record["new"]
            # Show only manual vessel pixels. Mark change pixels within the selected region.
            overlay = np.zeros((*truth.shape, 3), dtype=np.uint8)
            overlay[truth] = (58, 62, 68)
            overlay[truth & region & old & new] = colors["retained"]
            overlay[truth & region & old & ~new] = colors["lost"]
            overlay[truth & region & ~old & new] = colors["gained"]
            ax.imshow(overlay, interpolation="nearest")
            if row == 0:
                cx, cy = record["visual_center"]
                radius = improved.DISC_EVALUATION_RADIUS
                ax.add_patch(Circle((cx, cy), radius, fill=False, color="#aaa", linewidth=0.8,
                                    linestyle="--"))
                ax.set_xlim(cx - radius - 8, cx + radius + 8)
                ax.set_ylim(cy + radius + 8, cy - radius - 8)
            else:
                # Outline the edge losses with small hollow markers, without changing the counts.
                y, x = np.nonzero(truth & region & old & ~new)
                ax.scatter(x, y, s=14, facecolors="none", edgecolors="#FA5152", linewidths=0.45)
            ax.set_title(f'{counts["image_id"]} 号图  丢失 {counts["lost_tp"]} / 新增 {counts["gained_tp"]}',
                         fontsize=12, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel("视盘附近" if row == 0 else "视野边缘", fontsize=12)
    fig.suptitle("真实血管像素的局部变化（丢失像素数最多的图像）", fontsize=17, y=0.985)
    legend = [Patch(color=np.array(colors[key]) / 255, label=label)
              for key, label in (("retained", "保留"), ("lost", "改后丢失"), ("gained", "改后新检出"))]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.933),
               ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.015, top=0.84, wspace=0.06, hspace=0.11)
    fig.savefig(OUTPUT / "local_vessel_changes.png", dpi=180, facecolor="white")
    plt.close(fig)


def compare_metrics(rows):
    key = ("thin_centerline_recall", "sensitivity", "roc_auc", "dice", "fp",
           "edge_vessel_recall", "edge_false_positives", "disc_vessel_recall", "disc_false_positives")
    comparisons = []
    for image_id in IMAGE_IDS:
        old, new = [row for row in rows if row["image_id"] == image_id]
        result = {"image_id": image_id}
        for metric in key:
            result[f"baseline_{metric}"] = old[metric]
            result[f"improved_{metric}"] = new[metric]
            result[f"delta_{metric}"] = new[metric] - old[metric]
        comparisons.append(result)
    return comparisons


def main():
    for method in ("baseline", "improved"):
        (OUTPUT / method).mkdir(parents=True, exist_ok=True)
    metric_rows = []
    region_rows = []
    records = []
    center_rows = []
    for image_id in IMAGE_IDS:
        with Image.open(SOURCE / "images" / f"{image_id:02d}_training.tif") as image:
            rgb = np.asarray(image.convert("RGB"))
        green = rgb[:, :, 1].astype(np.float32) / 255
        fov = original.load_binary(SOURCE / "mask" / f"{image_id:02d}_training_mask.gif")
        manual = original.load_binary(SOURCE / "1st_manual" / f"{image_id:02d}_manual1.gif")
        truth = manual & fov
        old, old_score, _ = original.segment_vessels(green, fov)
        new, new_score, stages = improved.segment_vessels(green, fov)
        edge = fov & (ndi.distance_transform_edt(fov) <= EDGE_BAND)
        disc = stages["disc_roi"]
        thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
        center = stages["disc_center"]
        visual_center = VISUAL_DISC_CENTERS.get(image_id, center)
        yy, xx = np.indices(fov.shape)
        disc_visual = fov & (np.hypot(xx - visual_center[0], yy - visual_center[1]) <= improved.DISC_EVALUATION_RADIUS)
        center_rows.append({"image_id": image_id, "auto_x": center[0], "auto_y": center[1],
                            "visual_x": visual_center[0], "visual_y": visual_center[1],
                            "adjusted_for_evaluation": int(image_id in VISUAL_DISC_CENTERS)})
        for method, prediction, score in (("baseline", old, old_score), ("improved", new, new_score)):
            assert prediction.shape == fov.shape and not (prediction & ~fov).any()
            rates = improved.measure(prediction, score, manual, fov, disc)
            metric_rows.append({"image_id": image_id, "method": method,
                                "disc_center_x": center[0], "disc_center_y": center[1], **rates})
            Image.fromarray(prediction.astype(np.uint8) * 255).save(OUTPUT / method / f"{image_id}.png")
        for name, region in (("full_fov", fov), ("thin_centerline", thin), ("disc", disc), ("edge", edge),
                             ("disc_thin_centerline", disc & thin), ("edge_thin_centerline", edge & thin),
                             ("disc_visual", disc_visual), ("disc_visual_thin_centerline", disc_visual & thin)):
            region_rows.append(changes(image_id, name, region, truth, old, new))
        records.append({"image_id": image_id, "rgb": rgb, "truth": truth, "old": old, "new": new,
                        "center": center, "disc": disc, "edge": edge,
                        "visual_center": visual_center, "disc_visual": disc_visual})
        print(f"{image_id} completed", flush=True)

    summary_rows = []
    for method in ("baseline", "improved"):
        selected = [row for row in metric_rows if row["method"] == method]
        summary = summarize(method, selected)
        for key in ("disc_vessel_hits", "disc_vessel_pixels", "disc_false_positives"):
            summary[key] = sum(row[key] for row in selected)
        summary["disc_vessel_recall"] = summary["disc_vessel_hits"] / summary["disc_vessel_pixels"]
        summary_rows.append(summary)

    write_csv(OUTPUT / "metrics.csv", metric_rows)
    write_csv(OUTPUT / "summary.csv", summary_rows)
    write_csv(OUTPUT / "per_image_comparison.csv", compare_metrics(metric_rows))
    write_csv(OUTPUT / "region_changes.csv", region_rows)
    write_csv(OUTPUT / "region_summary.csv", summarize_regions(region_rows))
    write_csv(OUTPUT / "disc_centers.csv", center_rows)
    make_figures(records, region_rows)


if __name__ == "__main__":
    main()
