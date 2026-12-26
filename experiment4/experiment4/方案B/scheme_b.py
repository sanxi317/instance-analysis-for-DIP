"""Final DRIVE scheme B: Frangi vessel enhancement and adaptive region growing."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SCHEME_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCHEME_DIR.parent / "方案A"))
from scheme_a import evaluate, load_binary, masked_local_mean, remove_boundary_arcs, summarize, write_csv

GAUSSIAN_SIGMA = 0.6
SCALES = (0.65, 0.8, 1.0, 1.4, 2.0, 2.8, 4.0)
DISC_RING_WIDTH = 24
DISC_GRADIENT_WEIGHT = 0.95
DISC_ASYMMETRY_WEIGHT = 0.95
RIDGE_PROTECTION_WEIGHT = 0.8
CONTINUITY_DISTANCE = 3
CONTINUITY_WEIGHT = 0.15
LOCAL_WINDOW = 81
MEAN_RESPONSE_CAP = 0.12
REFERENCE_MEAN = 0.04
THRESHOLD_WEIGHT = 15.0
FACTOR_LIMITS = (0.55, 2.2)
GROWTH_THRESHOLD = 0.1419
SEED_THRESHOLD = 0.2838
MIN_VESSEL_AREA = 12
EIGHT_NEIGHBORS = np.ones((3, 3), dtype=bool)
DISC_EVALUATION_RADIUS = 45
DISC_DETECTION_SIGMA = 10
DISC_DETECTION_MARGIN = 20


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


def prepare(green, fov):
    if green.shape != fov.shape or not fov.any():
        raise ValueError("The FOV mask must match the image and contain a valid region.")
    nearest = ndi.distance_transform_edt(~fov, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(green[tuple(nearest)], GAUSSIAN_SIGMA)
    distance = ndi.distance_transform_edt(fov)
    return smooth, distance


def locate_disc(smooth, fov, distance, coarse_fields):
    """Combine the convergence of differently oriented dark ridges with local brightness."""
    interior = (distance > 10) if (distance > 10).any() else fov
    ridge_scores = []
    for ratio, strength, dark, _, _, _ in coarse_fields:
        reference = max(float(np.percentile(strength[interior], 95)), 1e-6)
        ridge_scores.append(np.exp(-ratio**2 / (2 * 0.5**2)) * np.minimum(strength / reference, 1) * dark)
    stacked = np.stack(ridge_scores)
    index = np.argmax(stacked, axis=0)
    ridge_score = np.max(stacked, axis=0)
    normal_x = np.choose(index, [field[3] for field in coarse_fields])
    normal_y = np.choose(index, [field[4] for field in coarse_fields])

    selected = (ridge_score >= 0.55) & (distance > 12)
    y, x = np.nonzero(selected)
    weight = ridge_score[selected] ** 2
    tangent_x, tangent_y = -normal_y[selected], normal_x[selected]
    cos2 = tangent_x**2 - tangent_y**2
    sin2 = 2 * tangent_x * tangent_y
    votes = np.zeros(fov.size, dtype=np.float64)
    vote_cos = np.zeros_like(votes)
    vote_sin = np.zeros_like(votes)
    height, width = fov.shape
    for length in range(8, 101, 4):
        for sign in (-1, 1):
            vote_y = np.rint(y + sign * length * tangent_y).astype(int)
            vote_x = np.rint(x + sign * length * tangent_x).astype(int)
            valid = (vote_y >= 0) & (vote_y < height) & (vote_x >= 0) & (vote_x < width)
            indices = vote_y[valid] * width + vote_x[valid]
            votes += np.bincount(indices, weights=weight[valid], minlength=fov.size)
            vote_cos += np.bincount(indices, weights=weight[valid] * cos2[valid], minlength=fov.size)
            vote_sin += np.bincount(indices, weights=weight[valid] * sin2[valid], minlength=fov.size)
    votes = ndi.gaussian_filter(votes.reshape(fov.shape), 7)
    vote_cos = ndi.gaussian_filter(vote_cos.reshape(fov.shape), 7)
    vote_sin = ndi.gaussian_filter(vote_sin.reshape(fov.shape), 7)
    # Parallel lines contribute little; a mixture of vessel directions contributes more.
    convergence = np.sqrt(np.maximum(votes**2 - vote_cos**2 - vote_sin**2, 0))
    search = (distance > 35) if (distance > 35).any() else fov
    convergence /= max(float(convergence[search].max()), 1e-6)

    fine = ndi.gaussian_filter(smooth, 8)
    broad = ndi.gaussian_filter(smooth, 35)
    p20, p999 = np.percentile(fine[search], (20, 99.9))
    brightness = np.clip((fine - p20) / max(float(p999 - p20), 1e-6), 0, 1)
    prominence = np.maximum(fine - broad, 0)
    prominence = np.clip(prominence / max(float(prominence[search].max()), 1e-6), 0, 1)
    luminosity = 0.8 * prominence + 0.2 * brightness
    joint = convergence * luminosity
    if not np.any(joint[search] > 0):
        joint = luminosity
    cy, cx = np.unravel_index(np.argmax(np.where(search, joint, -np.inf)), joint.shape)

    yy, xx = np.indices(fov.shape)
    proximity = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 25**2)
    cy, cx = np.unravel_index(np.argmax(np.where(search, luminosity * proximity, -np.inf)), joint.shape)

    # Detect the strongest outward brightness decrease in a plausible radius range.
    radii = np.arange(12, 48)
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    radial_samples = ndi.map_coordinates(
        smooth,
        [cy + radii[:, None] * np.sin(angles), cx + radii[:, None] * np.cos(angles)],
        order=1, mode="nearest",
    )
    profile = ndi.gaussian_filter1d(np.median(radial_samples, axis=1), 2)
    valid = (radii >= 18) & (radii <= 43)
    radius = float(radii[np.argmax(np.where(valid, -np.gradient(profile), -np.inf))])
    return (int(cx), int(cy)), radius


def adaptive_responses(smooth, fov, distance, fields, center, disc_radius):
    """Retain the previous adaptive Frangi strength with targeted soft suppression."""
    strengths = [field[1] for field in fields]
    max_strength = np.maximum.reduce(strengths)
    interior = (distance > 5) if (distance > 5).any() else fov
    global_reference = max(float(np.percentile(max_strength[interior], 99)), 1e-12)
    scale_references = [float(np.percentile(strength[interior], 99)) for strength in strengths]
    local_strength = ndi.gaussian_filter(max_strength, 15)
    local_interior = (distance > 10) if (distance > 10).any() else fov
    local_factor = np.clip(local_strength / max(float(np.median(local_strength[local_interior])), 1e-6), 0.4, 2.5)

    signed_distance = distance - ndi.distance_transform_edt(~fov)
    edge_ny, edge_nx = np.gradient(ndi.gaussian_filter(signed_distance, 2))
    length = np.maximum(np.hypot(edge_nx, edge_ny), 1e-6)
    edge_nx /= length
    edge_ny /= length
    edge_weight = np.exp(-0.5 * ((distance - 1) / 5) ** 2)

    yy, xx = np.indices(fov.shape, dtype=np.float32)
    dx, dy = xx - center[0], yy - center[1]
    radius = np.hypot(dx, dy)
    radial_length = np.maximum(radius, 1e-6)
    ring = np.exp(-0.5 * ((radius - disc_radius) / DISC_RING_WIDTH) ** 2)
    disc_weight = np.exp(-0.5 * (radius / 35) ** 2)
    illumination = ndi.gaussian_filter(smooth, 6)
    gy, gx = np.gradient(illumination)
    gradient_size = np.hypot(gx, gy)
    gradient_length = np.maximum(gradient_size, 1e-6)
    gx /= gradient_length
    gy /= gradient_length
    gradient_reference = max(float(np.percentile(gradient_size[(radius < 60) & fov], 90)), 1e-6)
    gradient_weight = np.clip(gradient_size / gradient_reference, 0, 1)

    responses = []
    for sigma, field, scale_reference in zip(SCALES, fields, scale_references, strict=True):
        ratio, strength, dark, nx, ny, asymmetry = field
        c = 0.25 * global_reference * (max(scale_reference, 1e-12) / global_reference) ** 0.5 * local_factor**0.25
        response = np.exp(-ratio**2 / (2 * 0.75**2)) * (-np.expm1(-strength**2 / (2 * c**2)))
        response *= dark & fov
        asymmetry_penalty = -np.expm1(-asymmetry**2 / (2 * 0.65**2))

        # Strong, symmetric ridge cores protect nearby pixels belonging to the same vessel.
        symmetric = response * np.exp(-asymmetry**2 / (2 * 0.45**2))
        neighboring_core = ndi.maximum_filter(symmetric, size=2 * int(np.ceil(sigma)) + 1, mode="nearest")
        protected = np.clip(neighboring_core / 0.45, 0, 1)
        radial_tangency = (nx * dx / radial_length + ny * dy / radial_length) ** 4
        response *= 1 - 0.95 * ring * radial_tangency * (0.15 + 0.85 * asymmetry_penalty) * (1 - 0.45 * protected)
        illumination_alignment = (gx * nx + gy * ny) ** 4
        response *= 1 - DISC_GRADIENT_WEIGHT * disc_weight * gradient_weight * illumination_alignment * (0.25 + 0.75 * asymmetry_penalty) * (1 - 0.65 * protected)
        response *= 1 - DISC_ASYMMETRY_WEIGHT * disc_weight * asymmetry_penalty * (1 - RIDGE_PROTECTION_WEIGHT * protected)
        response *= 1 - 0.05 * asymmetry_penalty
        edge_tangency = (nx * edge_nx + ny * edge_ny) ** 4
        response *= 1 - 0.98 * edge_weight * edge_tangency
        responses.append(response)
    return responses


def continuity_response(responses, fields):
    """Check nearby orientations and responses along each candidate vessel tangent."""
    array = np.stack(responses)
    peak = array.max(axis=0)
    index = array.argmax(axis=0)
    nx = np.choose(index, [field[3] for field in fields])
    ny = np.choose(index, [field[4] for field in fields])
    peak_cos = nx**2 - ny**2
    peak_sin = 2 * nx * ny
    yy, xx = np.indices(peak.shape, dtype=np.float32)

    score = np.zeros_like(peak)
    for response, field in zip(responses, fields, strict=True):
        _, _, _, normal_x, normal_y, _ = field
        cos2 = normal_x**2 - normal_y**2
        sin2 = 2 * normal_x * normal_y
        neighbors = []
        for sign in (-1, 1):
            coordinates = [yy + sign * CONTINUITY_DISTANCE * normal_x,
                           xx - sign * CONTINUITY_DISTANCE * normal_y]
            sampled = ndi.map_coordinates(peak, coordinates, order=1, mode="constant", prefilter=False)
            neighbor_cos = ndi.map_coordinates(peak_cos, coordinates, order=1, mode="nearest", prefilter=False)
            neighbor_sin = ndi.map_coordinates(peak_sin, coordinates, order=1, mode="nearest", prefilter=False)
            alignment = np.clip((1 + cos2 * neighbor_cos + sin2 * neighbor_sin) / 2, 0, 1)
            neighbors.append(sampled * (0.4 + 0.6 * alignment))
        support = 0.7 * np.maximum(*neighbors) + 0.3 * np.minimum(*neighbors)
        fraction = np.clip(support / np.maximum(response, 1e-6), 0, 1)
        response = response * (1 - CONTINUITY_WEIGHT * (1 - fraction))
        np.maximum(score, response, out=score)
    return score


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
    grown = ndi.binary_propagation(seed, structure=EIGHT_NEIGHBORS, mask=candidate)
    labels, _ = ndi.label(grown, structure=EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= MIN_VESSEL_AREA
    keep[0] = False
    return remove_boundary_arcs(keep[labels] & fov, fov, ndi.distance_transform_edt(fov))


def segment_vessels(green, fov):
    """Return the final binary mask and continuous decision score."""
    smooth, distance = prepare(green, fov)
    fields = [hessian_fields(smooth, sigma) for sigma in SCALES]
    center, radius = locate_disc(smooth, fov, distance, fields[-3:])
    responses = adaptive_responses(smooth, fov, distance, fields, center, radius)
    response = continuity_response(responses, fields)
    response[~fov] = 0
    score, maps = adaptive_decision_score(response, fov, center)
    prediction = grow_from_score(score, fov, GROWTH_THRESHOLD, SEED_THRESHOLD)
    return prediction, score, {"disc_center": center, "disc_radius": radius,
                               **maps, "original_response": response}


def optic_disc_evaluation_region(smooth, fov, distance):
    """Estimate the fixed-radius bright-region neighborhood used for local scoring."""
    brightness = ndi.gaussian_filter(smooth, DISC_DETECTION_SIGMA)
    search = distance > DISC_DETECTION_MARGIN
    if not search.any():
        search = fov
    cy, cx = np.unravel_index(np.argmax(np.where(search, brightness, -np.inf)), smooth.shape)
    yy, xx = np.indices(fov.shape)
    return (np.hypot(yy - cy, xx - cx) <= DISC_EVALUATION_RADIUS) & fov


def measure(prediction, score, manual, fov, disc_roi):
    rates = evaluate(prediction, score, manual, fov)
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


def summarize_with_disc(rows):
    result = summarize("all_labeled", rows)
    result.pop("group")
    for key in ("disc_vessel_hits", "disc_vessel_pixels", "disc_false_positives"):
        result[key] = sum(row[key] for row in rows)
    result["disc_vessel_recall"] = (result["disc_vessel_hits"] / result["disc_vessel_pixels"]
                                    if result["disc_vessel_pixels"] else float("nan"))
    return result


def run(data_dir, output_dir):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scheme-b-", dir=output_dir.parent) as stage_dir:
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
                prediction, score, _ = segment_vessels(green, fov)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(stage / split / f"{image_id:02d}.png")
                if split == "training":
                    manual = load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
                    smooth, distance = prepare(green, fov)
                    disc = optic_disc_evaluation_region(smooth, fov, distance)
                    rows.append({"image_id": image_id, **measure(prediction, score, manual, fov, disc)})
            print(f"{split}: {len(images)} masks generated", flush=True)

        summary = [summarize_with_disc(rows)]
        write_csv(stage / "metrics.csv", rows)
        write_csv(stage / "summary.csv", summary)
        if output_dir.exists():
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
        print(f"All labeled ({row['images']} images): accuracy {row['accuracy']:.4f}, "
              f"sensitivity {row['sensitivity']:.4f}, specificity {row['specificity']:.4f}, "
              f"precision {row['precision']:.4f}, Dice {row['dice']:.4f}, "
              f"mean ROC AUC {row['mean_image_roc_auc']:.4f}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
