"""Development experiment: locally adaptive Frangi and directional edge suppression."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import scheme_b_baseline as baseline

SCHEME_DIR = Path(__file__).resolve().parent
GAUSSIAN_SIGMA = 0.6
FRANGI_SCALES = (0.65, 0.8, 1.0, 1.4, 2.0, 2.8, 4.0)
BETA = 0.75
STRENGTH_FACTOR = 0.25
STRENGTH_PERCENTILE = 99
SCALE_POWER = 0.5
LOCAL_POWER = 0.25
LOCAL_SIGMA = 15
LOCAL_CLIP = (0.4, 2.5)
DISC_DETECTION_SIGMA = 10
DISC_DETECTION_MARGIN = 20
DISC_WEIGHT_SIGMA = 32
DISC_ASYMMETRY_WEIGHT = 0.95
ASYMMETRY_SIGMA = 0.65
DISC_EVALUATION_RADIUS = 45
EDGE_NORMAL_SIGMA = 2
EDGE_WEIGHT_SIGMA = 5
EDGE_TANGENCY_WEIGHT = 0.98
GROWTH_THRESHOLD = 0.1425
SEED_THRESHOLD = 0.21375
MIN_VESSEL_AREA = 12


def hessian_fields(image, sigma):
    """Return the Frangi terms, transverse Hessian direction and first-derivative ratio."""
    radius = int(np.ceil(4 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    gaussian = np.exp(-0.5 * (x / sigma) ** 2)
    gaussian /= gaussian.sum()
    first = -x / sigma**2 * gaussian
    second = (x**2 / sigma**4 - 1 / sigma**2) * gaussian
    second -= second.sum() * gaussian
    first /= -(x * first).sum()
    second *= 2 / (x**2 * second).sum()

    gx = sigma * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=0), first, axis=1
    )
    gy = sigma * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=1), first, axis=0
    )
    hxx = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=0), second, axis=1
    )
    hyy = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=1), second, axis=0
    )
    hxy = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, first, axis=0), first, axis=1
    )
    angle = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
    midpoint = 0.5 * (hxx + hyy)
    radius = np.hypot(0.5 * (hxx - hyy), hxy)
    plus, minus = midpoint + radius, midpoint - radius
    swap = np.abs(plus) < np.abs(minus)
    large = np.where(swap, minus, plus)
    small = np.where(swap, plus, minus)
    angle[swap] += np.pi / 2
    nx, ny = np.cos(angle), np.sin(angle)

    ratio = np.abs(small) / np.maximum(np.abs(large), 1e-12)
    strength = np.hypot(small, large)
    # A symmetric dark ridge has a small first derivative across its center.
    asymmetry = np.abs(nx * gx + ny * gy) / np.maximum(np.abs(large), 1e-6)
    return ratio, strength, large > 0, nx, ny, asymmetry


def optic_disc_neighborhood(smooth, fov, distance):
    """Estimate a bright optic-disc neighborhood directly from the input image."""
    brightness = ndi.gaussian_filter(smooth, DISC_DETECTION_SIGMA)
    search = distance > DISC_DETECTION_MARGIN
    if not search.any():
        search = fov
    cy, cx = np.unravel_index(np.argmax(np.where(search, brightness, -np.inf)), smooth.shape)
    yy, xx = np.indices(fov.shape)
    radius = np.hypot(yy - cy, xx - cx)
    weight = np.exp(-0.5 * (radius / DISC_WEIGHT_SIGMA) ** 2)
    roi = (radius <= DISC_EVALUATION_RADIUS) & fov
    return (int(cx), int(cy)), weight, roi


def frangi_enhancement(smooth, fov, distance):
    fields = [hessian_fields(smooth, sigma) for sigma in FRANGI_SCALES]
    max_strength = np.maximum.reduce([field[1] for field in fields])
    interior = (distance > 5) if (distance > 5).any() else fov
    global_reference = max(float(np.percentile(max_strength[interior], STRENGTH_PERCENTILE)), 1e-12)
    scale_references = [
        float(np.percentile(field[1][interior], STRENGTH_PERCENTILE)) for field in fields
    ]
    local_strength = ndi.gaussian_filter(max_strength, LOCAL_SIGMA)
    local_interior = (distance > 10) if (distance > 10).any() else fov
    local_reference = max(float(np.median(local_strength[local_interior])), 1e-6)
    local_factor = np.clip(local_strength / local_reference, *LOCAL_CLIP)

    disc_center, disc_weight, disc_roi = optic_disc_neighborhood(smooth, fov, distance)
    signed_distance = distance - ndi.distance_transform_edt(~fov)
    edge_ny, edge_nx = np.gradient(ndi.gaussian_filter(signed_distance, EDGE_NORMAL_SIGMA))
    length = np.maximum(np.hypot(edge_nx, edge_ny), 1e-6)
    edge_nx /= length
    edge_ny /= length
    edge_weight = np.exp(-0.5 * ((distance - 1) / EDGE_WEIGHT_SIGMA) ** 2)

    score = np.zeros_like(smooth)
    for field, scale_reference in zip(fields, scale_references, strict=True):
        ratio, strength, dark_ridge, nx, ny, asymmetry = field
        c = STRENGTH_FACTOR * global_reference * (
            max(scale_reference, 1e-12) / global_reference
        ) ** SCALE_POWER * local_factor**LOCAL_POWER
        response = np.exp(-ratio**2 / (2 * BETA**2)) * (
            -np.expm1(-strength**2 / (2 * c**2))
        )
        # The one-sided disc contour yields a large transverse first derivative.
        disc_penalty = DISC_ASYMMETRY_WEIGHT * disc_weight * (
            -np.expm1(-asymmetry**2 / (2 * ASYMMETRY_SIGMA**2))
        )
        response *= 1 - disc_penalty
        # Hessian normal parallel to the FOV normal means the ridge is tangent to the rim.
        tangency = (nx * edge_nx + ny * edge_ny) ** 4
        response *= 1 - EDGE_TANGENCY_WEIGHT * edge_weight * tangency
        np.maximum(score, np.where(dark_ridge, response, 0), out=score)

    score[~fov] = 0
    return score, {"disc_center": disc_center, "disc_roi": disc_roi}


def segment_vessels(green, fov):
    if green.shape != fov.shape or not fov.any():
        raise ValueError("The FOV mask must match the image and contain a valid region.")
    nearest = ndi.distance_transform_edt(~fov, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(green[tuple(nearest)], sigma=GAUSSIAN_SIGMA)
    distance = ndi.distance_transform_edt(fov)
    score, stages = frangi_enhancement(smooth, fov, distance)

    candidate = (score >= GROWTH_THRESHOLD) & fov
    seed = (score >= SEED_THRESHOLD) & candidate
    grown = ndi.binary_propagation(seed, structure=baseline.EIGHT_NEIGHBORS, mask=candidate)
    labels, _ = ndi.label(grown, structure=baseline.EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= MIN_VESSEL_AREA
    keep[0] = False
    final = baseline.remove_boundary_arcs(keep[labels] & fov, fov, distance)
    return final, score, stages


def measure(prediction, score, manual, fov, disc_roi):
    rates = baseline.evaluate(prediction, score, manual, fov)
    disc_truth = manual & disc_roi
    disc_tp = int((prediction & disc_truth).sum())
    disc_total = int(disc_truth.sum())
    return {
        **rates,
        "disc_false_positives": int((prediction & ~manual & disc_roi).sum()),
        "disc_vessel_hits": disc_tp,
        "disc_vessel_pixels": disc_total,
        "disc_vessel_recall": disc_tp / disc_total if disc_total else float("nan"),
    }


def make_comparison(output_dir, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    colors = {"tp": (235, 241, 245), "fp": (255, 150, 53), "fn": (57, 167, 255)}

    def overlay(prediction, truth, fov):
        rgb = np.zeros((*truth.shape, 3), dtype=np.uint8)
        rgb[prediction & truth] = colors["tp"]
        rgb[prediction & ~truth & fov] = colors["fp"]
        rgb[~prediction & truth] = colors["fn"]
        return rgb

    fig, axes = plt.subplots(len(comparisons), 3, figsize=(11.6, 8.5), squeeze=False)
    for row, (image_id, rgb, fov, manual, old, new, center) in enumerate(comparisons):
        truth = manual & fov
        data = (rgb, overlay(old, truth, fov), overlay(new, truth, fov))
        for ax, panel in zip(axes[row], data, strict=True):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{image_id} 号图", fontsize=12)
        axes[row, 0].add_patch(Circle(center, DISC_EVALUATION_RADIUS, fill=False,
                                      color="#58EFAC", linewidth=1.7, linestyle="--"))
    for ax, title in zip(axes[0], ("原图（虚线为视盘附近统计区）", "改前：原方案 B", "改后：自适应 Frangi"), strict=True):
        ax.set_title(title, fontsize=12, pad=7)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))]
    fig.suptitle("Frangi 方案改进前后血管分割对比", fontsize=18, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.933),
               ncol=3, frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.85, bottom=0.015, wspace=0.055, hspace=0.06)
    fig.savefig(output_dir / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


def run(data_dir, output_dir, image_ids):
    folder = data_dir / "training"
    masks_dir = output_dir / "training"
    masks_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    comparisons = []
    for image_id in image_ids:
        with Image.open(folder / "images" / f"{image_id:02d}_training.tif") as image:
            rgb = np.asarray(image.convert("RGB"))
        green = rgb[:, :, 1].astype(np.float32) / 255
        fov = baseline.load_binary(folder / "mask" / f"{image_id:02d}_training_mask.gif")
        manual = baseline.load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
        old, old_score, _ = baseline.segment_vessels(green, fov)
        new, new_score, stages = segment_vessels(green, fov)
        Image.fromarray(new.astype(np.uint8) * 255).save(masks_dir / f"{image_id:02d}.png")

        center = stages["disc_center"]
        for method, pred, score in (("baseline", old, old_score), ("improved", new, new_score)):
            rates = measure(pred, score, manual, fov, stages["disc_roi"])
            rows.append({"image_id": image_id, "method": method,
                         "disc_center_x": center[0], "disc_center_y": center[1], **rates})
            print(f"{image_id} {method}: thin={rates['thin_centerline_recall']:.2%}, "
                  f"recall={rates['sensitivity']:.2%}, AUC={rates['roc_auc']:.6f}, "
                  f"Dice={rates['dice']:.2%}, FP={rates['fp']}, "
                  f"edge FP={rates['edge_false_positives']}, disc FP={rates['disc_false_positives']}")
        comparisons.append((image_id, rgb, fov, manual, old, new, center))
    baseline.write_csv(output_dir / "metrics.csv", rows)
    make_comparison(output_dir, comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCHEME_DIR.parent / "data" / "DRIVE")
    parser.add_argument("--output-dir", type=Path, default=SCHEME_DIR / "results_improved_21_22")
    parser.add_argument("--images", type=int, nargs="+", default=(21, 22))
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.images)


if __name__ == "__main__":
    main()
