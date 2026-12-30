import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.common.dataset import load_pair, read_pairs

def plot_histogram(dataset_dir, row, output_dir):
    gray, gt = load_pair(dataset_dir, row, foreground_value=0)

    foreground = gray[gt]
    background = gray[~gt]

    foreground_hist = np.bincount(foreground, minlength=256)
    background_hist = np.bincount(background, minlength=256)

    gray_levels = np.arange(256)

    plt.figure(figsize=(9, 4.5))

    plt.plot(gray_levels, foreground_hist / foreground.size,
             label="GT text")

    plt.plot(gray_levels, background_hist / background.size,
             label="GT background")

    plt.title(f"DIBCO {row['year']} / Sample {row['id']}")
    plt.xlabel("Gray level")
    plt.ylabel("Fraction within class")
    plt.xlim(0, 255)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / f"histogram_{row['year']}_{row['id']}.png",
        dpi=200
    )
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--id")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[2]
    dataset_dir = project_dir / "dataset"
    output_dir = project_dir / "results" / "histograms"

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_pairs(dataset_dir, year=args.year)

    for row in rows:
        if args.id is None or row["id"] == args.id:
            plot_histogram(dataset_dir, row, output_dir)

if __name__ == "__main__":
    main()