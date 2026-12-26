"""Run DRIVE scheme A with four-scale MF-FDOG, lowered threshold and edge cleanup."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import rankdata
from skimage.morphology import skeletonize


SCHEME_DIR = Path(__file__).resolve().parent
GAUSSIAN_SIGMA = 0.6
TEMPLATE_LENGTH = 9
ANGLES = np.deg2rad(np.arange(0, 180, 15))
SCALES_AND_OFFSETS = ((1.50, 0.035), (1.05, 0.04), (0.85, 0.04), (0.70, 0.04))
LOCAL_WINDOW = 31
FDOG_LOCAL_WINDOW = 15
FDOG_WEIGHT = 0.45
MF_LOCAL_MEAN_WEIGHT = 0.55
FDOG_THRESHOLD_OFFSET = 0.0074
FDOG_MIX_START = 5
FDOG_MIX_END = 12
DECISION_THRESHOLD = -0.007340645790100098
MIN_VESSEL_AREA = 40
EDGE_PENALTY = 0.72
ARC_BAND_WIDTH = 5
ARC_MIN_SPAN = 24
ARC_PROTECTION_STEPS = 8
EDGE_BAND = 5
TUNING_IMAGES = (21, 22)
CROSS = ndi.generate_binary_structure(2, 1)
EIGHT_NEIGHBORS = np.ones((3, 3), dtype=bool)


def matched_filter_bank(sigma, derivative=False):
    half_length = TEMPLATE_LENGTH / 2
    radius = int(np.ceil(np.hypot(half_length, 3 * sigma)))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernels = []
    for angle in ANGLES:
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        support = (np.abs(along) <= half_length) & (np.abs(across) <= 3 * sigma)
        cross = across[support]
        gaussian = np.exp(-0.5 * (cross / sigma) ** 2)
        if derivative:
            profile = -cross / sigma ** 2 * gaussian
        else:
            profile = -gaussian
            profile -= profile.mean()
        kernel = np.zeros(x.shape, dtype=np.float32)
        kernel[support] = profile / np.linalg.norm(profile)
        kernels.append(kernel)
    return kernels


FILTER_BANKS = [(matched_filter_bank(sigma), offset) for sigma, offset in SCALES_AND_OFFSETS]
FDOG_BANKS = [matched_filter_bank(sigma, derivative=True) for sigma, _ in SCALES_AND_OFFSETS]


def edge_penalties(fov, distance):
    """Penalize templates tangent to the FOV boundary, fading toward the interior."""
    signed_distance = distance - ndi.distance_transform_edt(~fov)
    normal_y, normal_x = np.gradient(ndi.gaussian_filter(signed_distance, sigma=2))
    length = np.hypot(normal_x, normal_y)
    normal_x = np.divide(normal_x, length, out=np.zeros_like(normal_x), where=length > 0)
    normal_y = np.divide(normal_y, length, out=np.zeros_like(normal_y), where=length > 0)
    border_weight = np.clip(1 - (distance - 1) / 8, 0, 1) * fov
    for angle in ANGLES:
        normal_alignment = normal_x * np.cos(angle) + normal_y * np.sin(angle)
        tangency = np.maximum(0, 1 - normal_alignment ** 2) ** 2
        yield EDGE_PENALTY * border_weight * tangency


def remove_boundary_arcs(prediction, fov, distance):
    """Remove long rim components while protecting connections to inner vessels."""
    rim = fov & (distance <= ARC_BAND_WIDTH)
    labels, count = ndi.label(prediction & rim, structure=EIGHT_NEIGHBORS)
    arc_candidates = np.zeros(count + 1, dtype=bool)
    for component_id, slices in enumerate(ndi.find_objects(labels), start=1):
        span = max(interval.stop - interval.start for interval in slices)
        arc_candidates[component_id] = span >= ARC_MIN_SPAN

    # Limit protection to pixels reachable along the existing prediction.
    anchors = prediction & fov & ~rim
    protected = ndi.binary_dilation(
        anchors,
        structure=EIGHT_NEIGHBORS,
        iterations=ARC_PROTECTION_STEPS,
        mask=prediction & fov,
    )
    return prediction & ~(arc_candidates[labels] & ~protected)


def masked_local_mean(response, fov, local_fov, window):
    """Average a response over valid pixels only, including near the FOV border."""
    total = ndi.uniform_filter(np.where(fov, response, 0), size=window, mode="constant")
    return np.divide(total, local_fov, out=np.zeros_like(total), where=local_fov > 0)


def segment_vessels(green, fov):
    """Return the final binary mask and the continuous score before thresholding."""
    if green.shape != fov.shape or not fov.any():
        raise ValueError("The FOV mask must match the image and contain a valid region.")

    # Extend the nearest retinal pixels so the black surround does not enter the filter.
    nearest = ndi.distance_transform_edt(~fov, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(green[tuple(nearest)], sigma=GAUSSIAN_SIGMA)
    distance = ndi.distance_transform_edt(fov)
    penalties = tuple(edge_penalties(fov, distance))
    local_fov = ndi.uniform_filter(fov.astype(np.float32), size=LOCAL_WINDOW, mode="constant")
    fdog_local_fov = ndi.uniform_filter(fov.astype(np.float32), size=FDOG_LOCAL_WINDOW, mode="constant")
    original_score = np.full_like(smooth, -np.inf)
    fdog_score = np.full_like(smooth, -np.inf)

    for (kernels, offset), derivative_kernels in zip(FILTER_BANKS, FDOG_BANKS, strict=True):
        raw = np.full_like(smooth, -np.inf)
        corrected = np.full_like(smooth, -np.inf)
        fdog_corrected = np.full_like(smooth, -np.inf)
        for kernel, derivative_kernel, penalty in zip(kernels, derivative_kernels, penalties, strict=True):
            response = ndi.correlate(smooth, kernel)
            np.maximum(raw, response, out=raw)
            edge_corrected = (response - penalty).astype(np.float32)
            np.maximum(corrected, edge_corrected, out=corrected)

            signed_derivative = ndi.correlate(smooth, derivative_kernel)
            derivative_mean = masked_local_mean(
                signed_derivative, fov, fdog_local_fov, FDOG_LOCAL_WINDOW
            )
            adjusted = edge_corrected - FDOG_WEIGHT * np.abs(derivative_mean)
            np.maximum(fdog_corrected, adjusted, out=fdog_corrected)

        local_mean = masked_local_mean(raw, fov, local_fov, LOCAL_WINDOW)
        np.maximum(original_score, (corrected - local_mean) - offset, out=original_score)
        np.maximum(fdog_score, (fdog_corrected - MF_LOCAL_MEAN_WEIGHT * local_mean) - offset, out=fdog_score)

    # Blend the original and MF-FDOG scores smoothly across the boundary band.
    new_inner_score = fdog_score - FDOG_THRESHOLD_OFFSET
    weight = np.clip((distance - FDOG_MIX_START) / (FDOG_MIX_END - FDOG_MIX_START), 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    score = (original_score + weight * (new_inner_score - original_score)).astype(np.float32)

    rough = (score - DECISION_THRESHOLD > 0) & fov
    components, _ = ndi.label(rough, structure=EIGHT_NEIGHBORS)
    large_enough = np.bincount(components.ravel()) >= MIN_VESSEL_AREA
    large_enough[0] = False
    closed = ndi.binary_closing(large_enough[components], structure=CROSS) & fov
    final = remove_boundary_arcs(closed, fov, distance)
    return final, score


def load_binary(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) == 255


def ratio(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def classification_rates(counts):
    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "precision": ratio(tp, tp + fp),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "edge_vessel_recall": ratio(counts["edge_vessel_hits"], counts["edge_vessel_pixels"]),
        "thin_centerline_recall": ratio(
            counts["thin_centerline_hits"], counts["thin_centerline_pixels"]
        ),
    }


def evaluate(prediction, score, manual, fov):
    if manual.shape != fov.shape:
        raise ValueError("The manual annotation must match the FOV mask.")
    truth = manual & fov
    background = fov & ~truth
    tp = int((prediction & truth).sum())
    fp = int((prediction & background).sum())
    positives = int(truth.sum())
    negatives = int(background.sum())
    thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
    rim = ndi.distance_transform_edt(fov) <= EDGE_BAND
    edge_truth = truth & rim
    edge_fp = int((prediction & background & rim).sum())
    counts = {
        "tp": tp,
        "tn": negatives - fp,
        "fp": fp,
        "fn": positives - tp,
        "edge_vessel_hits": int((prediction & edge_truth).sum()),
        "edge_vessel_pixels": int(edge_truth.sum()),
        "thin_centerline_hits": int((prediction & thin).sum()),
        "thin_centerline_pixels": int(thin.sum()),
        "edge_false_positives": edge_fp,
        "interior_false_positives": fp - edge_fp,
    }

    # Average ranks give the ROC AUC of the continuous score, including score ties.
    ranks = rankdata(score[fov])
    auc = ratio(ranks[truth[fov]].sum() - positives * (positives + 1) / 2, positives * negatives)
    return {**classification_rates(counts), "roc_auc": auc, **counts}


def summarize(group, rows):
    count_fields = (
        "tp", "tn", "fp", "fn", "edge_vessel_hits", "edge_vessel_pixels",
        "thin_centerline_hits", "thin_centerline_pixels",
        "edge_false_positives", "interior_false_positives",
    )
    counts = {field: sum(row[field] for row in rows) for field in count_fields}
    aucs = [row["roc_auc"] for row in rows if np.isfinite(row["roc_auc"])]
    return {
        "group": group,
        "images": len(rows),
        **classification_rates(counts),
        "mean_image_roc_auc": ratio(sum(aucs), len(aucs)),
        **counts,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir, output_dir):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scheme-a-", dir=output_dir.parent) as stage_dir:
        stage = Path(stage_dir)
        rows = []
        for split in ("training", "test"):
            folder = data_dir / split
            images = sorted((folder / "images").glob(f"*_{split}.tif"))
            if not images:
                raise FileNotFoundError(f"No DRIVE images found in {folder / 'images'}")
            (stage / split).mkdir()
            for image in images:
                image_id = int(image.stem.split("_", 1)[0])
                with Image.open(image) as source:
                    green = np.asarray(source.convert("RGB"))[:, :, 1].astype(np.float32) / 255
                fov = load_binary(folder / "mask" / f"{image_id:02d}_{split}_mask.gif")
                prediction, score = segment_vessels(green, fov)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(stage / split / f"{image_id:02d}.png")
                if split == "training":
                    manual = load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
                    group = "development" if image_id in TUNING_IMAGES else "held_out"
                    rows.append({"image_id": image_id, "group": group, **evaluate(prediction, score, manual, fov)})
            print(f"{split}: {len(images)} masks generated", flush=True)

        summary = [
            summarize(group, group_rows)
            for group in ("development", "held_out")
            if (group_rows := [row for row in rows if row["group"] == group])
        ]
        write_csv(stage / "metrics.csv", rows)
        write_csv(stage / "summary.csv", summary)
        if output_dir.exists():
            # Reruns replace generated files only after the full batch has succeeded.
            for artifact in sorted(stage.rglob("*")):
                if artifact.is_file():
                    destination = output_dir / artifact.relative_to(stage)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    artifact.replace(destination)
        else:
            stage.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCHEME_DIR.parent / "data" / "DRIVE")
    parser.add_argument("--output-dir", type=Path, default=SCHEME_DIR / "results")
    args = parser.parse_args()
    for row in run(args.data_dir, args.output_dir):
        print(
            f"{row['group']} ({row['images']} images): accuracy {row['accuracy']:.4f}, "
            f"sensitivity {row['sensitivity']:.4f}, specificity {row['specificity']:.4f}, "
            f"precision {row['precision']:.4f}, Dice {row['dice']:.4f}, "
            f"mean ROC AUC {row['mean_image_roc_auc']:.4f}"
        )
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
