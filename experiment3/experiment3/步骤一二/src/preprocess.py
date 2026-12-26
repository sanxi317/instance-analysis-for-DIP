from pathlib import Path
import csv
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMG_DIR = PROJECT_ROOT / "picture"
OUT_DIR = PROJECT_ROOT / "out" / "preprocessed"
RGB_DIR = OUT_DIR / "rgb_npy"
YCC_DIR = OUT_DIR / "ycbcr_npy"

# 为后续编码/重建预留目录（空目录，本脚本不写入）
for d in [
    PROJECT_ROOT / "out" / "encoded" / "jpeg",
    PROJECT_ROOT / "out" / "encoded" / "spiht",
    PROJECT_ROOT / "out" / "reconstructed" / "jpeg",
    PROJECT_ROOT / "out" / "reconstructed" / "spiht",
]:
    d.mkdir(parents=True, exist_ok=True)

RGB_DIR.mkdir(parents=True, exist_ok=True)
YCC_DIR.mkdir(parents=True, exist_ok=True)

if not IMG_DIR.exists():
    raise FileNotFoundError(f"图片目录不存在：{IMG_DIR}")

KODAK_IDS = [f"kodim{i:02d}" for i in range(1, 25)]
records = []

for name in KODAK_IDS:
    p = IMG_DIR / f"{name}.png"
    if not p.exists():
        raise FileNotFoundError(f"找不到图片：{p}")

    img = Image.open(p).convert("RGB")
    rgb = np.array(img, dtype=np.uint8)
    H, W, C = rgb.shape

    if C != 3:
        raise ValueError(f"{name} 不是三通道 RGB，实际通道数={C}")
    if (H, W) not in [(512, 768), (768, 512)]:
        raise ValueError(f"{name} 尺寸异常：{H}x{W}")

    # 编码域参考：PIL 的 YCbCr 使用 JPEG 常用 BT.601 系数（8-bit 舍入）
    # 注意：真值始终是 rgb，最终 PSNR/SSIM 在 RGB 域计算
    ycbcr = np.array(img.convert("YCbCr"), dtype=np.uint8)

    np.save(RGB_DIR / f"{name}_rgb.npy", rgb)
    np.save(YCC_DIR / f"{name}_ycbcr.npy", ycbcr)

    rec = {
        "name": name,
        "width": W,
        "height": H,
        "rgb_mean_R": round(float(rgb[..., 0].mean()), 3),
        "rgb_mean_G": round(float(rgb[..., 1].mean()), 3),
        "rgb_mean_B": round(float(rgb[..., 2].mean()), 3),
        "y_mean": round(float(ycbcr[..., 0].mean()), 3),
        "cb_mean": round(float(ycbcr[..., 1].mean()), 3),
        "cr_mean": round(float(ycbcr[..., 2].mean()), 3),
    }
    records.append(rec)
    print(f"{name}: {W}x{H}, Y={rec['y_mean']}, "
          f"Cb={rec['cb_mean']}, Cr={rec['cr_mean']}, "
          f"RGB=({rec['rgb_mean_R']},{rec['rgb_mean_G']},{rec['rgb_mean_B']})")

if not records:
    raise RuntimeError("没有成功处理任何图片，请检查 IMG_DIR")

with open(OUT_DIR / "metadata.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

sizes = sorted(set((r["width"], r["height"]) for r in records))
print(f"\n预处理完成：{len(records)} 张图，尺寸分布 = {sizes}")
print(f"输出目录：{OUT_DIR}")