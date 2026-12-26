"""Development experiment: direction-voted optic disc and continuity-aware Frangi."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import scheme_b_baseline as original
import scheme_b_improved as previous
from scheme_a import EDGE_BAND

SCHEME_DIR = Path(__file__).resolve().parent
SCALES = previous.FRANGI_SCALES
GROWTH_THRESHOLD = 0.1384
SEED_THRESHOLD = 0.2076
DISC_RING_WIDTH = 24
DISC_GRADIENT_WEIGHT = 0.95
DISC_ASYMMETRY_WEIGHT = 0.95
RIDGE_PROTECTION_WEIGHT = 0.8
CONTINUITY_DISTANCE = 3
CONTINUITY_WEIGHT = 0.15


def prepare(green, fov):
    if green.shape != fov.shape or not fov.any():
        raise ValueError("The FOV mask must match the image and contain a valid region.")
    nearest = ndi.distance_transform_edt(~fov, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(green[tuple(nearest)], previous.GAUSSIAN_SIGMA)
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


def segment_vessels(green, fov):
    smooth, distance = prepare(green, fov)
    fields = [previous.hessian_fields(smooth, sigma) for sigma in SCALES]
    center, radius = locate_disc(smooth, fov, distance, fields[-3:])
    responses = adaptive_responses(smooth, fov, distance, fields, center, radius)
    score = continuity_response(responses, fields)
    score[~fov] = 0

    candidate = (score >= GROWTH_THRESHOLD) & fov
    seed = (score >= SEED_THRESHOLD) & candidate
    grown = ndi.binary_propagation(seed, structure=original.EIGHT_NEIGHBORS, mask=candidate)
    labels, _ = ndi.label(grown, structure=original.EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= previous.MIN_VESSEL_AREA
    keep[0] = False
    final = original.remove_boundary_arcs(keep[labels] & fov, fov, distance)
    return final, score, {"disc_center": center, "disc_radius": radius}


def read_input(folder, image_id):
    with Image.open(folder / "images" / f"{image_id:02d}_training.tif") as image:
        rgb = np.asarray(image.convert("RGB"))
    fov = original.load_binary(folder / "mask" / f"{image_id:02d}_training_mask.gif")
    return rgb, rgb[:, :, 1].astype(np.float32) / 255, fov


def local_changes(image_id, truth, old, new, regions):
    rows = []
    for name, region in regions:
        positive = truth & region
        negative = ~truth & region
        rows.append({"image_id": image_id, "region": name, "truth_pixels": int(positive.sum()),
                     "previous_tp": int((old & positive).sum()), "refined_tp": int((new & positive).sum()),
                     "lost_tp": int((old & ~new & positive).sum()), "gained_tp": int((~old & new & positive).sum()),
                     "previous_fp": int((old & negative).sum()), "refined_fp": int((new & negative).sum())})
    return rows


def plot_comparison(output_dir, records):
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

    fig, axes = plt.subplots(len(records), 3, figsize=(11.7, 8.5), squeeze=False)
    for row, record in enumerate(records):
        image_id, rgb, fov, truth, old, new, old_center, center, radius = record
        data = (rgb, overlay(old, truth, fov), overlay(new, truth, fov))
        for ax, panel in zip(axes[row], data, strict=True):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{image_id} 号图", fontsize=12)
        axes[row, 0].add_patch(Circle(old_center, previous.DISC_EVALUATION_RADIUS,
                                     fill=False, color="#58EFAC", linestyle="--", linewidth=1.5))
        axes[row, 0].add_patch(Circle(center, radius, fill=False, color="#F6A7FF", linewidth=1.6))
    titles = ("原图（绿：原统计区；粉：新定位）", "上一版自适应 Frangi", "本次改进")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=12, pad=7)
    handles = [Patch(color=np.array(colors[key]) / 255, label=label) for key, label in
               (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))]
    fig.suptitle("视盘保护与内部误检抑制的分割对比", fontsize=18, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.933), ncol=3, frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.85, bottom=0.015, wspace=0.055, hspace=0.06)
    fig.savefig(output_dir / "comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


def check_locations(folder, output_dir):
    """Image-only check of the three previously noted location failures."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4))
    rows = []
    for ax, image_id in zip(axes, (23, 31, 34), strict=True):
        rgb, green, fov = read_input(folder, image_id)
        smooth, distance = prepare(green, fov)
        old, _, _ = previous.optic_disc_neighborhood(smooth, fov, distance)
        fields = [previous.hessian_fields(smooth, sigma) for sigma in SCALES[-3:]]
        new, radius = locate_disc(smooth, fov, distance, fields)
        rows.append({"image_id": image_id, "previous_x": old[0], "previous_y": old[1],
                     "refined_x": new[0], "refined_y": new[1], "estimated_radius": radius})
        ax.imshow(rgb)
        for center, color in ((old, "#58EFAC"), (new, "#F6A7FF")):
            ax.add_patch(Circle(center, previous.DISC_EVALUATION_RADIUS, fill=False,
                                color=color, linewidth=1.7, linestyle="--"))
        ax.set_title(f"{image_id} 号图", fontsize=12)
        ax.axis("off")
    fig.suptitle("此前定位偏差图像的输入图定位检查", fontsize=17, y=0.98)
    fig.legend(handles=[Patch(color="#58EFAC", label="上一版中心"), Patch(color="#F6A7FF", label="新中心")],
               loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.76, wspace=0.04)
    fig.savefig(output_dir / "disc_location_check.png", dpi=160, facecolor="white")
    plt.close(fig)
    original.write_csv(output_dir / "disc_location_check.csv", rows)


def run(data_dir, output_dir, image_ids):
    folder = data_dir / "training"
    masks_dir = output_dir / "training"
    masks_dir.mkdir(parents=True, exist_ok=True)
    rows, changes, comparisons = [], [], []
    for image_id in image_ids:
        rgb, green, fov = read_input(folder, image_id)
        manual = original.load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
        truth = manual & fov
        old, old_score, old_stage = previous.segment_vessels(green, fov)
        new, new_score, stage = segment_vessels(green, fov)
        # Use the identical previous 45-pixel ROI for both methods' statistics.
        disc_roi = old_stage["disc_roi"]
        for method, prediction, score in (("previous", old, old_score), ("refined", new, new_score)):
            rates = previous.measure(prediction, score, manual, fov, disc_roi)
            rows.append({"image_id": image_id, "method": method, **rates})
            print(f"{image_id} {method}: thin={rates['thin_centerline_recall']:.2%}, "
                  f"recall={rates['sensitivity']:.2%}, AUC={rates['roc_auc']:.6f}, Dice={rates['dice']:.2%}, "
                  f"FP={rates['fp']}, interior FP={rates['interior_false_positives']}, "
                  f"disc FP={rates['disc_false_positives']}, disc recall={rates['disc_vessel_recall']:.2%}")
        Image.fromarray(new.astype(np.uint8) * 255).save(masks_dir / f"{image_id:02d}.png")
        edge = fov & (ndi.distance_transform_edt(fov) <= EDGE_BAND)
        thin = skeletonize(truth) & (ndi.distance_transform_edt(truth) <= 1.5)
        changes.extend(local_changes(image_id, truth, old, new,
                                     (("full_fov", fov), ("interior", fov & ~edge), ("disc", disc_roi),
                                      ("edge", edge), ("thin_centerline", thin))))
        comparisons.append((image_id, rgb, fov, truth, old, new, old_stage["disc_center"],
                            stage["disc_center"], stage["disc_radius"]))
        print(f"    disc location {old_stage['disc_center']} -> {stage['disc_center']}, radius={stage['disc_radius']}")
    original.write_csv(output_dir / "metrics.csv", rows)
    original.write_csv(output_dir / "local_changes.csv", changes)
    plot_comparison(output_dir, comparisons)
    if all((folder / "images" / f"{image_id:02d}_training.tif").exists() for image_id in (23, 31, 34)):
        check_locations(folder, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCHEME_DIR.parent / "data" / "DRIVE")
    parser.add_argument("--output-dir", type=Path, default=SCHEME_DIR / "results_refined_21_22")
    parser.add_argument("--images", type=int, nargs="+", default=(21, 22))
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.images)


if __name__ == "__main__":
    main()
