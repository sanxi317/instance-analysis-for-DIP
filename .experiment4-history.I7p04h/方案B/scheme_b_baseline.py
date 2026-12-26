"""Initial scheme B development experiment, retained for historical comparisons."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SCHEME_DIR = Path(__file__).resolve().parent
# Use the established evaluation and rim cleanup from scheme A for comparison.
sys.path.insert(0, str(SCHEME_DIR.parent / "方案A"))
from scheme_a import evaluate, load_binary, remove_boundary_arcs, write_csv

GAUSSIAN_SIGMA = 0.6
FRANGI_SCALES = (0.8, 1.0, 1.4, 2.0, 2.8, 4.0)
BETA = 0.5
STRENGTH_PERCENTILE = 99
STRENGTH_FACTOR = 0.25
STRENGTH_BORDER = 5
GROWTH_THRESHOLD = 0.1004
SEED_THRESHOLD = 0.1506
MIN_VESSEL_AREA = 12
DEVELOPMENT_IMAGES = (21, 22)
EIGHT_NEIGHBORS = np.ones((3, 3), dtype=bool)


def hessian_eigenvalues(image, sigma):
    """Gaussian-derivative Hessian, normalized by sigma squared."""
    radius = int(np.ceil(4 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    gaussian = np.exp(-0.5 * (x / sigma) ** 2)
    gaussian /= gaussian.sum()
    first = -x / sigma**2 * gaussian
    second = (x**2 / sigma**4 - 1 / sigma**2) * gaussian
    # Enforce zero response to a constant and correct the sampled derivative moments.
    second -= second.sum() * gaussian
    first /= -(x * first).sum()
    second *= 2 / (x**2 * second).sum()

    hxx = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=0), second, axis=1
    )
    hyy = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, gaussian, axis=1), second, axis=0
    )
    hxy = sigma**2 * ndi.correlate1d(
        ndi.correlate1d(image, first, axis=0), first, axis=1
    )
    center = (hxx + hyy) * 0.5
    radius = np.hypot((hxx - hyy) * 0.5, hxy)
    plus, minus = center + radius, center - radius
    swap = np.abs(plus) < np.abs(minus)
    return np.where(swap, plus, minus), np.where(swap, minus, plus)


def frangi_enhancement(smooth, fov, distance):
    """Compute a score in [0, 1] for dark ridges over all scales."""
    fields = []
    for sigma in FRANGI_SCALES:
        small, large = hessian_eigenvalues(smooth, sigma)
        ratio = np.abs(small) / np.maximum(np.abs(large), 1e-12)
        strength = np.hypot(small, large)
        fields.append((ratio, strength, large > 0))

    max_strength = np.maximum.reduce([field[1] for field in fields])
    interior = distance > STRENGTH_BORDER
    strength_sample = max_strength[interior] if interior.any() else max_strength[fov]
    c = max(STRENGTH_FACTOR * float(np.percentile(strength_sample, STRENGTH_PERCENTILE)), 1e-12)
    score = np.zeros_like(smooth)
    for ratio, strength, dark_ridge in fields:
        response = np.exp(-ratio**2 / (2 * BETA**2)) * (
            -np.expm1(-strength**2 / (2 * c**2))
        )
        np.maximum(score, np.where(dark_ridge, response, 0), out=score)
    score[~fov] = 0
    return score, c


def region_grow(score, fov):
    """Propagate high-confidence seeds inside the low-threshold candidate mask."""
    candidate = (score >= GROWTH_THRESHOLD) & fov
    seeds = (score >= SEED_THRESHOLD) & candidate
    grown = ndi.binary_propagation(seeds, structure=EIGHT_NEIGHBORS, mask=candidate)
    return seeds, grown


def segment_vessels(green, fov):
    """Return the binary mask, continuous score and intermediate steps."""
    if green.shape != fov.shape or not fov.any():
        raise ValueError("The FOV mask must match the image and contain a valid region.")

    # Extend the nearest retinal pixel outside the FOV before filtering.
    nearest = ndi.distance_transform_edt(~fov, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(green[tuple(nearest)], sigma=GAUSSIAN_SIGMA)
    distance = ndi.distance_transform_edt(fov)
    score, c = frangi_enhancement(smooth, fov, distance)
    seeds, grown = region_grow(score, fov)

    labels, _ = ndi.label(grown, structure=EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= MIN_VESSEL_AREA
    keep[0] = False
    final = remove_boundary_arcs(keep[labels] & fov, fov, distance)
    return final, score, {"smooth": smooth, "seeds": seeds, "grown": grown, "c": c}


def run(data_dir, output_dir, image_ids):
    folder = data_dir / "training"
    masks_dir = output_dir / "training"
    masks_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id in image_ids:
        with Image.open(folder / "images" / f"{image_id:02d}_training.tif") as image:
            green = np.asarray(image.convert("RGB"))[:, :, 1].astype(np.float32) / 255
        fov = load_binary(folder / "mask" / f"{image_id:02d}_training_mask.gif")
        manual = load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
        prediction, score, stages = segment_vessels(green, fov)
        Image.fromarray(prediction.astype(np.uint8) * 255).save(masks_dir / f"{image_id:02d}.png")
        group = "development" if image_id in DEVELOPMENT_IMAGES else "held_out"
        rates = evaluate(prediction, score, manual, fov)
        rows.append({"image_id": image_id, "group": group, **rates})
        print(f"{image_id}: c={stages['c']:.6f}  recall={rates['sensitivity']:.4%} "
              f"Dice={rates['dice']:.4%}  AUC={rates['roc_auc']:.6f}  FP={rates['fp']}")
    write_csv(output_dir / "metrics.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCHEME_DIR.parent / "data" / "DRIVE")
    parser.add_argument("--output-dir", type=Path, default=SCHEME_DIR / "results_baseline_21_22")
    parser.add_argument("--images", type=int, nargs="+", default=DEVELOPMENT_IMAGES,
                        help="Labeled training image IDs (default: 21 22).")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.images)


if __name__ == "__main__":
    main()
