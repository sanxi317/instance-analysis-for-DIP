from pathlib import Path
import io
import csv
import time
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRE_DIR = PROJECT_ROOT / "out" / "preprocessed" / "rgb_npy"
RECON_DIR = PROJECT_ROOT / "out" / "reconstructed" / "jpeg"
ENC_DIR = PROJECT_ROOT / "out" / "encoded" / "jpeg"
METRIC_DIR = PROJECT_ROOT / "out" / "metrics"
RECON_DIR.mkdir(parents=True, exist_ok=True)
ENC_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

BPP_LIST = [0.25, 0.5, 0.75, 1.0, 1.5]
KODAK_IDS = [f"kodim{i:02d}" for i in range(1, 25)]

def search_quality(img_rgb, target_bytes, tol=0.02):
    """二分 + 局部精修，返回误差最小的 quality"""
    lo, hi = 1, 95
    best_q, best_size = None, None
    for _ in range(20):
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        Image.fromarray(img_rgb).save(buf, format="JPEG", quality=mid, subsampling=2)
        size = buf.tell()
        if best_size is None or abs(size - target_bytes) < abs(best_size - target_bytes):
            best_q, best_size = mid, size
        if abs(size - target_bytes) / target_bytes < tol:
            break
        if size > target_bytes:
            hi = mid - 1
        else:
            lo = mid + 1

    # 局部精修：best_q ±3 范围内找最接近的
    for q in range(max(1, best_q - 3), min(95, best_q + 3) + 1):
        buf = io.BytesIO()
        Image.fromarray(img_rgb).save(buf, format="JPEG", quality=q, subsampling=2)
        size = buf.tell()
        if abs(size - target_bytes) < abs(best_size - target_bytes):
            best_q, best_size = q, size
    return best_q

def encode_decode(img_rgb, q, repeat=3):
    """用固定 quality 编码/解码，重复 repeat 次取中位数耗时"""
    enc_times, dec_times = [], []
    data = None
    for _ in range(repeat):
        buf = io.BytesIO()
        t0 = time.perf_counter()
        Image.fromarray(img_rgb).save(buf, format="JPEG", quality=q, subsampling=2)
        enc_times.append((time.perf_counter() - t0) * 1000)
        data = buf.getvalue()

        t0 = time.perf_counter()
        recon = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        dec_times.append((time.perf_counter() - t0) * 1000)

    return recon, data, float(np.median(enc_times)), float(np.median(dec_times))

records = []
print(f"{'image':>9} {'target':>7} {'actual':>8} {'q':>4} {'PSNR':>7} {'SSIM':>7} {'enc_ms':>7} {'dec_ms':>7}")

for name in KODAK_IDS:
    rgb = np.load(PRE_DIR / f"{name}_rgb.npy")
    H, W, _ = rgb.shape
    total_pixels = H * W

    for target in BPP_LIST:
        target_bytes = target * total_pixels / 8.0
        q = search_quality(rgb, target_bytes)
        recon, data, enc_ms, dec_ms = encode_decode(rgb, q)

        actual_bpp = len(data) * 8 / total_pixels
        p = psnr_fn(rgb, recon, data_range=255)
        s = ssim_fn(rgb, recon, channel_axis=2, data_range=255)

        # 保存重建图（PNG 无损，避免二次损失）
        out_dir = RECON_DIR / f"bpp_{target:.2f}"
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(recon).save(out_dir / f"{name}.png")

        # 保存真实 JPEG 码流（.jpg，可用任意标准解码器打开，字节数即 actual_bpp 依据）
        enc_dir = ENC_DIR / f"bpp_{target:.2f}"
        enc_dir.mkdir(parents=True, exist_ok=True)
        (enc_dir / f"{name}.jpg").write_bytes(data)

        records.append({
            "image": name,
            "target_bpp": target,
            "actual_bpp": round(actual_bpp, 5),
            "quality": q,
            "psnr": round(float(p), 3),
            "ssim": round(float(s), 5),
            "enc_ms": round(enc_ms, 2),
            "dec_ms": round(dec_ms, 2),
        })
        print(f"{name:>9} {target:7.2f} {actual_bpp:8.4f} {q:4d} {p:7.2f} {s:7.4f} {enc_ms:7.2f} {dec_ms:7.2f}")

csv_path = METRIC_DIR / "jpeg_metrics.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

# 汇总
print("\n=== 按 target_bpp 汇总（24 张平均） ===")
for target in BPP_LIST:
    rs = [r for r in records if r["target_bpp"] == target]
    avg_bpp = np.mean([r["actual_bpp"] for r in rs])
    avg_psnr = np.mean([r["psnr"] for r in rs])
    avg_ssim = np.mean([r["ssim"] for r in rs])
    print(f"target={target:.2f}: actual={avg_bpp:.4f}, PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}")

print(f"\nCSV 已保存: {csv_path}")
print(f"重建图目录: {RECON_DIR}")