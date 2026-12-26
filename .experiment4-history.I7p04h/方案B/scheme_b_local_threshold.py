"""Development experiment: local response-dependent hysteresis thresholds for scheme B."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import scheme_b_baseline as original
import scheme_b_improved as frangi_base
import scheme_b_refined as previous
from scheme_a import EDGE_BAND, masked_local_mean

SCHEME_DIR = Path(__file__).resolve().parent
LOCAL_WINDOW = 81
MEAN_RESPONSE_CAP = 0.12
REFERENCE_MEAN = 0.04
THRESHOLD_WEIGHT = 15.0
FACTOR_LIMITS = (0.55, 2.2)
GROWTH_THRESHOLD = 0.1419
SEED_THRESHOLD = 0.2838
CONTROL_GROWTH_THRESHOLD = 0.13902
CONTROL_SEED_THRESHOLD = 0.27804


def adaptive_decision_score(response, fov, disc_center):
    """Normalize the continuous score by a bounded local threshold multiplier."""
    local_fov = ndi.uniform_filter(fov.astype(np.float32), size=LOCAL_WINDOW, mode="constant")
    local_mean = masked_local_mean(np.minimum(response, MEAN_RESPONSE_CAP), fov, local_fov, LOCAL_WINDOW)
    factor = np.clip(1 + THRESHOLD_WEIGHT * (local_mean - REFERENCE_MEAN), *FACTOR_LIMITS)

    # Fade local adaptation at the rim and around the estimated optic disc.
    distance = ndi.distance_transform_edt(fov)
    edge_weight = np.clip((distance - 5) / 10, 0, 1)
    yy, xx = np.indices(fov.shape)
    radius = np.hypot(xx - disc_center[0], yy - disc_center[1])
    disc_weight = 1 - 0.8 * np.exp(-0.5 * (radius / 35) ** 2)
    factor = 1 + edge_weight * disc_weight * (factor - 1)
    score = response / factor
    score[~fov] = 0
    return score, {"local_mean": local_mean, "threshold_factor": factor,
                   "growth_threshold_map": GROWTH_THRESHOLD * factor,
                   "seed_threshold_map": SEED_THRESHOLD * factor}


def grow_from_score(score, fov, low, high):
    candidate = (score >= low) & fov
    seed = (score >= high) & candidate
    grown = ndi.binary_propagation(seed, structure=original.EIGHT_NEIGHBORS, mask=candidate)
    labels, _ = ndi.label(grown, structure=original.EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= frangi_base.MIN_VESSEL_AREA
    keep[0] = False
    return original.remove_boundary_arcs(keep[labels] & fov, fov, ndi.distance_transform_edt(fov))


def segment_vessels(green, fov):
    """Run the preceding enhancement followed by local adaptive region growing."""
    _, response, previous_stages = previous.segment_vessels(green, fov)
    score, stages = adaptive_decision_score(response, fov, previous_stages["disc_center"])
    result = grow_from_score(score, fov, GROWTH_THRESHOLD, SEED_THRESHOLD)
    return result, score, {**previous_stages, **stages, "original_response": response}


def plot_results(output_dir, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    colors = {"tp": (235, 241, 245), "fp": (255, 150, 53), "fn": (57, 167, 255)}

    def overlay(prediction, truth, fov):
        image = np.zeros((*truth.shape, 3), dtype=np.uint8)
        image[prediction & truth] = colors["tp"]
        image[prediction & ~truth & fov] = colors["fp"]
        image[~prediction & truth] = colors["fn"]
        return image

    fig, axes = plt.subplots(len(records), 3, figsize=(11.7, 8.5), squeeze=False)
    for row, record in enumerate(records):
        image_id, rgb, fov, truth, old, new, _, _ = record
        for ax, image in zip(axes[row], (rgb, overlay(old, truth, fov), overlay(new, truth, fov)), strict=True):
            ax.imshow(image, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{image_id} 号图", fontsize=12)
    for ax, title in zip(axes[0], ("原图", "上版固定阈值", "本次局部自适应阈值"), strict=True):
        ax.set_title(title, fontsize=13, pad=7)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))]
    fig.suptitle("方案 B 局部阈值改进前后分割对比", fontsize=18, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.933),
               ncol=3, frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.85, bottom=0.015, wspace=0.055, hspace=0.06)
    fig.savefig(output_dir / "comparison.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig = plt.figure(figsize=(12.1, 8.4))
    grid = fig.add_gridspec(len(records) + 1, 3, height_ratios=[1] * len(records) + [0.045])
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)]
                     for row in range(len(records))])
    gradient = plt.get_cmap("turbo").copy()
    gradient.set_bad("black")
    panels = []
    for row, record in enumerate(records):
        image_id, _, fov, _, _, _, response, stages = record
        maps = (response, stages["local_mean"], stages["growth_threshold_map"])
        limits = ((0, 1), (0, MEAN_RESPONSE_CAP), (0.07, 0.21))
        for ax, panel, (vmin, vmax) in zip(axes[row], maps, limits, strict=True):
            artist = ax.imshow(np.ma.array(panel, mask=~fov), cmap=gradient, vmin=vmin, vmax=vmax,
                               interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                panels.append(artist)
        axes[row, 0].set_ylabel(f"{image_id} 号图", fontsize=12)
    for ax, title in zip(axes[0], ("上一版连续响应", "局部截断均值", "自适应生长阈值"), strict=True):
        ax.set_title(title, fontsize=13, pad=8)
    for col, artist in enumerate(panels):
        colorbar_ax = fig.add_subplot(grid[-1, col])
        fig.colorbar(artist, cax=colorbar_ax, orientation="horizontal")
    fig.suptitle("局部响应与生长阈值的空间分布", fontsize=18, y=0.98)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.91, bottom=0.08, wspace=0.07, hspace=0.10)
    fig.savefig(output_dir / "threshold_maps.png", dpi=160, facecolor="white")
    plt.close(fig)


def run(data_dir, output_dir, image_ids):
    folder = data_dir / "training"
    masks_dir = output_dir / "training"
    masks_dir.mkdir(parents=True, exist_ok=True)
    metrics, changes, records, threshold_rows = [], [], [], []
    for image_id in image_ids:
        rgb, green, fov = previous.read_input(folder, image_id)
        manual = original.load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
        truth = manual & fov
        old, raw, old_stages = previous.segment_vessels(green, fov)
        decision, stages = adaptive_decision_score(raw, fov, old_stages["disc_center"])
        new = grow_from_score(decision, fov, GROWTH_THRESHOLD, SEED_THRESHOLD)
        # Compare a re-tuned fixed-threshold control using the same seed/growth ratio.
        fixed_control = grow_from_score(raw, fov, CONTROL_GROWTH_THRESHOLD, CONTROL_SEED_THRESHOLD)
        smooth, distance = previous.prepare(green, fov)
        _, _, disc = frangi_base.optic_disc_neighborhood(smooth, fov, distance)
        for method, prediction, score in (("previous", old, raw), ("adaptive", new, decision),
                                          ("fixed_control", fixed_control, raw)):
            rates = frangi_base.measure(prediction, score, manual, fov, disc)
            metrics.append({"image_id": image_id, "method": method, **rates})
            print(f"{image_id} {method}: thin={rates['thin_centerline_recall']:.2%}, "
                  f"recall={rates['sensitivity']:.2%}, Precision={rates['precision']:.2%}, "
                  f"Dice={rates['dice']:.2%}, AUC={rates['roc_auc']:.6f}, "
                  f"FP={rates['fp']}, interior FP={rates['interior_false_positives']}")
        Image.fromarray(new.astype(np.uint8) * 255).save(masks_dir / f"{image_id:02d}.png")
        edge = fov & (distance <= EDGE_BAND)
        thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
        changes.extend(previous.local_changes(image_id, truth, old, new,
                                              (("full_fov", fov), ("interior", fov & ~edge),
                                               ("interior_non_disc", fov & ~edge & ~disc),
                                               ("edge", edge), ("disc", disc), ("thin_centerline", thin))))
        values = stages["growth_threshold_map"][fov]
        percentiles = np.percentile(values, (0, 10, 50, 90, 100))
        threshold_rows.append({"image_id": image_id, **{f"growth_threshold_p{p}": float(v)
                               for p, v in zip((0, 10, 50, 90, 100), percentiles, strict=True)}})
        records.append((image_id, rgb, fov, truth, old, new, raw, stages))
    original.write_csv(output_dir / "metrics.csv", metrics)
    original.write_csv(output_dir / "local_changes.csv", changes)
    original.write_csv(output_dir / "threshold_distribution.csv", threshold_rows)
    plot_results(output_dir, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCHEME_DIR.parent / "data" / "DRIVE")
    parser.add_argument("--output-dir", type=Path, default=SCHEME_DIR / "results_local_threshold_21_22")
    parser.add_argument("--images", type=int, nargs="+", default=(21, 22))
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.images)


if __name__ == "__main__":
    main()
