from pathlib import Path

from PIL import Image

from src.common.dataset import read_pairs

def main():
    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / "dataset"
    output_dir = root / "results" / "grayscale"
    rows = read_pairs(dataset_dir)

    for row in rows:
        year_dir = output_dir / row["year"]
        year_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(dataset_dir / row["image"]) as image:
            gray = image.convert("L")
            gray.save(year_dir / f"{row['id']}.png")

if __name__ == "__main__":
    main()