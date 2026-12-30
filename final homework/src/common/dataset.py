import csv
from pathlib import Path

import numpy as np
from PIL import Image

def read_pairs(dataset_dir, year=None):
    with (Path(dataset_dir) / "pairs.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return [
            row
            for row in csv.DictReader(file)
            if year is None or int(row["year"]) == year
        ]

def load_pair(dataset_dir, row, *, foreground_value):
    dataset_dir = Path(dataset_dir)

    with Image.open(dataset_dir / row["image"]) as image:
        gray = np.array(image.convert("L"))

    with Image.open(dataset_dir / row["gt"]) as image:
        gt = np.array(image.convert("L"))

    return gray, gt == foreground_value