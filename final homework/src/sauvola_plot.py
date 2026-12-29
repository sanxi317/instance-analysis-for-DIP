from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "results" / "sauvola"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(OUTPUT_DIR / "summary.csv")
matrix = data.pivot(index = "k", columns = "window_size", values = "f_measure")

plt.figure(figsize = (8, 6))
sns.heatmap(matrix, annot = True, fmt = ".4f", cmap = "Oranges")

plt.title("F-measure Heatmap")
plt.xlabel("window_size")
plt.ylabel("k")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fm_heatmap.png", dpi = 300)
plt.close()

matrix = data.pivot(index = "k", columns = "window_size", values = "psnr")

plt.figure(figsize = (8, 6))
sns.heatmap(matrix, annot = True, fmt = ".4f", cmap = "Oranges")

plt.title("PSNR Heatmap")
plt.xlabel("window_size")
plt.ylabel("k")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "psnr_heatmap.png", dpi = 300)
plt.close()

matrix = data.pivot(index = "k", columns = "window_size", values = "drd")

plt.figure(figsize = (8, 6))
sns.heatmap(matrix, annot = True, fmt = ".4f", cmap = "Oranges_r")

plt.title("DRD Heatmap")
plt.xlabel("window_size")
plt.ylabel("k")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "drd_heatmap.png", dpi = 300)
plt.close()