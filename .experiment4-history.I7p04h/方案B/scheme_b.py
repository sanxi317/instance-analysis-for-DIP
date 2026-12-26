"""Run the final DRIVE scheme B (adaptive Frangi and local dual thresholds)."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import scheme_b_local_threshold as final_algorithm
import scheme_b_improved as frangi_base
import scheme_b_refined as refined
from scheme_b_baseline import load_binary, write_csv, DEVELOPMENT_IMAGES
from scheme_a import summarize

SCHEME_DIR = Path(__file__).resolve().parent


def segment_vessels(green, fov):
    """Return the final binary mask, continuous decision score and intermediate maps."""
    return final_algorithm.segment_vessels(green, fov)


def summarize_with_disc(group, rows):
    result = summarize(group, rows)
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
        threshold_rows = []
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
                prediction, score, maps = segment_vessels(green, fov)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(stage / split / f"{image_id:02d}.png")

                percentiles = np.percentile(maps["growth_threshold_map"][fov], (0, 10, 50, 90, 100))
                center = maps["disc_center"]
                threshold_rows.append({"image_id": image_id, "split": split, "disc_center_x": center[0],
                                       "disc_center_y": center[1], "disc_radius": maps["disc_radius"],
                                       **{f"growth_threshold_p{p}": float(v)
                                          for p, v in zip((0, 10, 50, 90, 100), percentiles, strict=True)}})
                if split == "training":
                    manual = load_binary(folder / "1st_manual" / f"{image_id:02d}_manual1.gif")
                    # Preserve the fixed radius and earlier center used in the development comparisons.
                    smooth, distance = refined.prepare(green, fov)
                    _, _, disc = frangi_base.optic_disc_neighborhood(smooth, fov, distance)
                    group = "development" if image_id in DEVELOPMENT_IMAGES else "held_out"
                    rows.append({"image_id": image_id, "group": group,
                                 **frangi_base.measure(prediction, score, manual, fov, disc)})
            print(f"{split}: {len(images)} masks generated", flush=True)

        summary = [summarize_with_disc(group, selected)
                   for group in ("development", "held_out")
                   if (selected := [row for row in rows if row["group"] == group])]
        summary.append(summarize_with_disc("all_labeled", rows))
        write_csv(stage / "metrics.csv", rows)
        write_csv(stage / "summary.csv", summary)
        write_csv(stage / "threshold_distribution.csv", threshold_rows)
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
        print(f"{row['group']} ({row['images']} images): accuracy {row['accuracy']:.4f}, "
              f"sensitivity {row['sensitivity']:.4f}, specificity {row['specificity']:.4f}, "
              f"precision {row['precision']:.4f}, Dice {row['dice']:.4f}, "
              f"mean ROC AUC {row['mean_image_roc_auc']:.4f}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
