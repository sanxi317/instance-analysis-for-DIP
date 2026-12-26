from pathlib import Path
import io
import time
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRE_DIR = PROJECT_ROOT / "out" / "preprocessed"
RGB_DIR = PRE_DIR / "rgb_npy"

BPP_LIST = [0.25, 0.5, 0.75, 1.0, 1.5]
NAME = "kodim01"

rgb = np.load(RGB_DIR / f"{NAME}_rgb.npy")
H, W, _ = rgb.shape
total_pixels = H * W
print(f"{NAME}: {W}x{H}, total_pixels={total_pixels}")

def jpeg_encode_at_bpp(img_rgb, target_bpp, total_pixels, tol=0.02):
    """二分搜索 quality，逼近目标 bpp。返回 (recon, actual_bpp, q, enc_ms, dec_ms)"""
    target_bytes = target_bpp * total_pixels / 8.0
    lo, hi = 1, 95
    best = None  # (q, size)

    for _ in range(20):
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        Image.fromarray(img_rgb).save(
            buf, format="JPEG", quality=mid, subsampling=2
        )
        size = buf.tell()

        if best is None or abs(size - target_bytes) < abs(best[1] - target_bytes):
            best = (mid, size)

        if abs(size - target_bytes) / target_bytes < tol:
            break
        if size > target_bytes:
            hi = mid - 1
        else:
            lo = mid + 1

    q_best, _ = best

    # 用最终 quality 重新编码一次，单独测编码时间
    buf = io.BytesIO()
    t0 = time.perf_counter()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=q_best, subsampling=2)
    enc_ms = (time.perf_counter() - t0) * 1000
    data = buf.getvalue()
    actual_bpp = len(data) * 8 / total_pixels

    t0 = time.perf_counter()
    recon = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    dec_ms = (time.perf_counter() - t0) * 1000

    return recon, actual_bpp, q_best, enc_ms, dec_ms

print(f"{'target':>7} {'actual':>8} {'q':>4} {'PSNR':>7} {'SSIM':>7} {'enc_ms':>8} {'dec_ms':>8}")
for target in BPP_LIST:
    recon, abpp, q, enc_ms, dec_ms = jpeg_encode_at_bpp(
        rgb, target, total_pixels
    )
    p = psnr_fn(rgb, recon, data_range=255)
    s = ssim_fn(rgb, recon, channel_axis=2, data_range=255)
    print(f"{target:7.2f} {abpp:8.4f} {q:4d} {p:7.2f} {s:7.4f} "
          f"{enc_ms:8.1f} {dec_ms:8.1f}")