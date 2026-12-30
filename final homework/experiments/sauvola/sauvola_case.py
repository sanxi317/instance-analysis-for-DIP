from src.common.dataset import load_pair, read_pairs
from src.sauvola.sauvola import sauvola
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "results" / "sauvola"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

examples = read_pairs(DATASET_DIR, 2017)
gray, gt_mask = load_pair(DATASET_DIR, examples[9], foreground_value = 0)
fig, axes = plt.subplots(2, 3, figsize = (15, 6.5))
fig.suptitle("Comparison Window Size (k = 0.2)")
r = 128
k = 0.2
x, y = 0, 0
axes[0, 0].imshow(gray, cmap = "gray")
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")
window_size_value = [9, 35, 51, 65]
for window_size in window_size_value:
    threshold, result_mask = sauvola(gray, window_size, k, r)
    y += 1
    if y == 3:
        x, y = 1, 0
    axes[x, y].imshow(~result_mask, cmap = "gray", vmin = 0, vmax = 1)
    axes[x, y].set_title(f"window_size = {window_size}")
    axes[x, y].axis("off")
axes[1, 2].imshow(~gt_mask, cmap = "gray", vmin = 0, vmax = 1)
axes[1, 2].set_title("GT")
axes[1, 2].axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR/ "comparison9_window.png", dpi=300)
plt.close()

fig, axes = plt.subplots(2, 3, figsize = (15, 6.5))
fig.suptitle("Comparison k (Window Size = 51)")
r = 128
x,y = 0, 0
window_size = 51
axes[0, 0].imshow(gray, cmap = "gray")
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")
k_values = [0.05, 0.15, 0.2, 0.25]
for k in k_values:
    threshold, result_mask = sauvola(gray, window_size, k, r)
    y += 1
    if y == 3:
        x, y = 1, 0
    axes[x, y].imshow(~result_mask, cmap = "gray", vmin = 0, vmax = 1)
    axes[x, y].set_title(f"k = {k}")
    axes[x, y].axis("off")
axes[1, 2].imshow(~gt_mask, cmap = "gray", vmin = 0, vmax = 1)
axes[1, 2].set_title("GT")
axes[1, 2].axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR/ "comparison9_k.png", dpi=300)
plt.close()