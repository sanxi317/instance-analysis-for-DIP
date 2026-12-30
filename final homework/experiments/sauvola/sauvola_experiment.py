from src.common.metrics import evaluate
from src.common.dataset import load_pair, read_pairs
from src.sauvola.sauvola import sauvola
from pathlib import Path
import csv
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "results" / "sauvola"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

examples = read_pairs(DATASET_DIR, 2017)

window_size_value = [9, 15, 25, 35, 51, 65]
k_values = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
r = 128

with open(OUTPUT_DIR / "sauvola_grid.csv", "w", newline = "", encoding = "utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["image_id", "window_size", "k", "f_measure", "psnr", "drd"])

    for example in examples:
        gray, gt_mask = load_pair(DATASET_DIR, example, foreground_value = 0)
        for window_size in window_size_value:
            for k in k_values:
                threshold, result_mask = sauvola(gray, window_size, k, r)
                scores = evaluate(result_mask, gt_mask)
                print(f"image_id = {example['id']}, window_size = {window_size}, k = {k}, f_measure = {scores['f_measure']:.4f}, psnr = {scores['psnr']:.4f}, drd = {scores['drd']:.4f}")
                writer.writerow([example['id'], window_size, k, scores['f_measure'], scores['psnr'], scores['drd']])

data = pd.read_csv(OUTPUT_DIR / "sauvola_grid.csv")
result = data.groupby(['window_size', 'k'])[['f_measure', 'psnr', 'drd']].mean()
result.sort_values('f_measure', ascending = False, inplace = True)
result.to_csv(OUTPUT_DIR / "summary.csv", encoding="utf-8-sig")