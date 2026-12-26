"""Compare the two frozen Frangi improvements on DRIVE training images 23–40."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import scheme_b_baseline as original
import scheme_b_improved as previous
import scheme_b_refined as refined
from scheme_a import EDGE_BAND, summarize, write_csv
from validate_b_improved import changes, summarize_regions, VISUAL_DISC_CENTERS

SCHEME_DIR = Path(__file__).resolve().parent
SOURCE = SCHEME_DIR.parent / "data" / "DRIVE" / "training"
OUTPUT = SCHEME_DIR / "results_refined_23_40"
IMAGE_IDS = tuple(range(23, 41))


def compare_metrics(rows):
    keys = ("accuracy", "sensitivity", "specificity", "precision", "dice", "thin_centerline_recall",
            "roc_auc", "fp", "interior_false_positives", "edge_vessel_recall", "edge_false_positives",
            "disc_vessel_recall", "disc_false_positives")
    comparisons = []
    for image_id in IMAGE_IDS:
        old, new = [row for row in rows if row["image_id"] == image_id]
        comparison = {"image_id": image_id}
        for key in keys:
            comparison[f"previous_{key}"] = old[key]
            comparison[f"refined_{key}"] = new[key]
            comparison[f"delta_{key}"] = new[key] - old[key]
        comparisons.append(comparison)
    return comparisons


def plot_locations(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    fig, axes = plt.subplots(3, 6, figsize=(13.8, 7.8))
    for ax, record in zip(axes.ravel(), records, strict=True):
        ax.imshow(record["rgb"])
        for key, color in (("old_center", "#58EFAC"), ("new_center", "#F6A7FF")):
            ax.add_patch(Circle(record[key], previous.DISC_EVALUATION_RADIUS,
                                fill=False, color=color, linewidth=1.4, linestyle="--"))
        if record["image_id"] in VISUAL_DISC_CENTERS:
            ax.add_patch(Circle(record["visual_center"], previous.DISC_EVALUATION_RADIUS,
                                fill=False, color="#FFFFFF", linewidth=1.0, linestyle=":"))
        ax.set_title(f'{record["image_id"]} 号图', fontsize=11, pad=3)
        ax.axis("off")
    fig.suptitle("18 张验证图的视盘定位对比", fontsize=17, y=0.985)
    fig.legend(handles=[Patch(color="#58EFAC", label="上一版中心"),
                        Patch(color="#F6A7FF", label="本次中心"),
                        Patch(facecolor="#aaaaaa", edgecolor="#222222", label="原目视核对中心")],
               loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.86, wspace=0.045, hspace=0.15)
    fig.savefig(OUTPUT / "disc_locations.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_local_changes(records, region_rows):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    by_id = {record["image_id"]: record for record in records}
    colors = {"retained": (240, 241, 245), "lost": (250, 81, 82), "gained": (59, 212, 143)}
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.0))
    for row, region_name in enumerate(("disc_visual", "edge")):
        selected = sorted((item for item in region_rows if item["region"] == region_name),
                          key=lambda item: item["gained_tp"] - item["lost_tp"])
        # Show the two worst net changes and the greatest net improvement.
        examples = (selected[0], selected[1], selected[-1])
        for ax, counts in zip(axes[row], examples, strict=True):
            record = by_id[counts["image_id"]]
            truth, old, new = record["truth"], record["old"], record["new"]
            region = record[region_name]
            overlay = np.zeros((*truth.shape, 3), dtype=np.uint8)
            overlay[truth] = (58, 62, 68)
            overlay[truth & region & old & new] = colors["retained"]
            overlay[truth & region & old & ~new] = colors["lost"]
            overlay[truth & region & ~old & new] = colors["gained"]
            ax.imshow(overlay, interpolation="nearest")
            if row == 0:
                cx, cy = record["visual_center"]
                radius = previous.DISC_EVALUATION_RADIUS
                ax.add_patch(Circle((cx, cy), radius, fill=False, color="#aaa", linewidth=0.8, linestyle="--"))
                ax.set_xlim(cx - radius - 8, cx + radius + 8)
                ax.set_ylim(cy + radius + 8, cy - radius - 8)
            else:
                for selection, color in ((truth & region & old & ~new, "#FA5152"),
                                         (truth & region & ~old & new, "#3BD48F")):
                    y, x = np.nonzero(selection)
                    ax.scatter(x, y, s=14, facecolors="none", edgecolors=color, linewidths=0.45)
            net = counts["gained_tp"] - counts["lost_tp"]
            ax.set_title(f'{counts["image_id"]} 号图  丢失 {counts["lost_tp"]} / 新增 {counts["gained_tp"]}\n净变化 {net:+d}',
                         fontsize=11, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel("视盘附近" if row == 0 else "视野边缘", fontsize=12)
    fig.suptitle("局部真实血管变化（净变化较低与较高的案例）", fontsize=17, y=0.985)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("retained", "保留"), ("lost", "本次丢失"), ("gained", "本次新检出"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.933), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.015, top=0.83, wspace=0.06, hspace=0.20)
    fig.savefig(OUTPUT / "local_vessel_changes.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot_interior_fp(comparisons, region_rows):
    import matplotlib.pyplot as plt

    ids = [row["image_id"] for row in comparisons]
    internal = [row["delta_interior_false_positives"] for row in comparisons]
    without_disc = {row["image_id"]: row["improved_fp"] - row["baseline_fp"]
                    for row in region_rows if row["region"] == "interior_non_disc"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.3), sharex=True)
    for ax, values, title in ((axes[0], internal, "全部内部区域"),
                              (axes[1], [without_disc[i] for i in ids], "内部区域扣除视盘统计区")):
        ax.bar(ids, values, color=["#E27853" if n > 0 else "#427DA1" for n in values], width=0.75)
        ax.axhline(0, color="#333333", linewidth=0.9)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel("误检像素变化")
        ax.grid(axis="y", color="#dddddd", alpha=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xticks(ids)
    axes[1].set_xlabel("图号")
    fig.suptitle("逐图内部误检变化（本次 − 上一版）", fontsize=17, y=0.98)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.93))
    fig.savefig(OUTPUT / "interior_fp_changes.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    for method in ("previous", "refined"):
        (OUTPUT / method).mkdir(parents=True, exist_ok=True)
    metrics, regions, records, centers = [], [], [], []
    for image_id in IMAGE_IDS:
        rgb, green, fov = refined.read_input(SOURCE, image_id)
        manual = original.load_binary(SOURCE / "1st_manual" / f"{image_id:02d}_manual1.gif")
        truth = manual & fov
        old, old_score, old_stage = previous.segment_vessels(green, fov)
        new, new_score, new_stage = refined.segment_vessels(green, fov)

        old_center = old_stage["disc_center"]
        new_center = new_stage["disc_center"]
        visual_center = VISUAL_DISC_CENTERS.get(image_id, old_center)
        yy, xx = np.indices(fov.shape)
        disc_visual = fov & (np.hypot(xx - visual_center[0], yy - visual_center[1]) <= previous.DISC_EVALUATION_RADIUS)
        disc = old_stage["disc_roi"]
        edge = fov & (ndi.distance_transform_edt(fov) <= EDGE_BAND)
        interior = fov & ~edge
        thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
        centers.append({"image_id": image_id, "previous_x": old_center[0], "previous_y": old_center[1],
                        "refined_x": new_center[0], "refined_y": new_center[1], "refined_radius": new_stage["disc_radius"],
                        "evaluation_x": visual_center[0], "evaluation_y": visual_center[1],
                        "evaluation_adjusted": int(image_id in VISUAL_DISC_CENTERS)})
        for method, prediction, score in (("previous", old, old_score), ("refined", new, new_score)):
            assert prediction.shape == fov.shape and not (prediction & ~fov).any()
            rates = previous.measure(prediction, score, manual, fov, disc)
            metrics.append({"image_id": image_id, "method": method, **rates})
            Image.fromarray(prediction.astype(np.uint8) * 255).save(OUTPUT / method / f"{image_id}.png")
        for name, mask in (("full_fov", fov), ("thin_centerline", thin), ("interior", interior),
                           ("interior_non_disc", interior & ~disc_visual), ("disc", disc), ("disc_visual", disc_visual),
                           ("edge", edge), ("disc_visual_thin_centerline", disc_visual & thin),
                           ("edge_thin_centerline", edge & thin)):
            regions.append(changes(image_id, name, mask, truth, old, new))
        records.append({"image_id": image_id, "rgb": rgb, "truth": truth, "old": old, "new": new,
                        "old_center": old_center, "new_center": new_center, "visual_center": visual_center,
                        "disc_visual": disc_visual, "edge": edge})
        print(f"{image_id} completed", flush=True)

    summary = []
    for method in ("previous", "refined"):
        selected = [row for row in metrics if row["method"] == method]
        totals = summarize(method, selected)
        for key in ("disc_vessel_hits", "disc_vessel_pixels", "disc_false_positives"):
            totals[key] = sum(row[key] for row in selected)
        totals["disc_vessel_recall"] = totals["disc_vessel_hits"] / totals["disc_vessel_pixels"]
        summary.append(totals)
    comparisons = compare_metrics(metrics)
    write_csv(OUTPUT / "metrics.csv", metrics)
    write_csv(OUTPUT / "summary.csv", summary)
    write_csv(OUTPUT / "per_image_comparison.csv", comparisons)
    write_csv(OUTPUT / "region_changes.csv", regions)
    write_csv(OUTPUT / "region_summary.csv", summarize_regions(regions))
    write_csv(OUTPUT / "disc_centers.csv", centers)
    plot_locations(records)
    plot_local_changes(records, regions)
    plot_interior_fp(comparisons, regions)


if __name__ == "__main__":
    main()
