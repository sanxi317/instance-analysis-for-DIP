from pathlib import Path
import sys, time, csv
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

PKG_DIR = Path(__file__).resolve().parent / "spiht_pkg"
sys.path.insert(0, str(PKG_DIR.parent))
from spiht_pkg.spiht_py import encode_image_py, decode_image_py, save_encoding

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RGB_DIR = PROJECT_ROOT / "out" / "preprocessed" / "rgb_npy"
RECON_DIR = PROJECT_ROOT / "out" / "reconstructed" / "spiht"
ENC_DIR = PROJECT_ROOT / "out" / "encoded" / "spiht"
METRIC_DIR = PROJECT_ROOT / "out" / "metrics"
RECON_DIR.mkdir(parents=True, exist_ok=True)
ENC_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

BPP_LIST = [0.25, 0.5, 0.75, 1.0, 1.5]
KODAK_IDS = [f"kodim{i:02d}" for i in range(1, 25)]
WAVELET = "bior2.2"
MODE = "reflect"
QUANT_SCALE = 1.0
LEVEL = 4

records = []
print(f"{'image':>9} {'target':>7} {'actual':>8} {'PSNR':>7} {'SSIM':>7} {'enc_ms':>7} {'dec_ms':>7}")

for name in KODAK_IDS:
    rgb = np.load(RGB_DIR / f"{name}_rgb.npy")
    H, W, _ = rgb.shape

    for target_bpp in BPP_LIST:
        total_bits = int(H * W * target_bpp)
        bits_Y = int(total_bits * 0.85)
        bits_Cb = int(total_bits * 0.075)
        bits_Cr = int(total_bits * 0.075)

        # --- 编码计时开始：包含色彩转换和下采样 ---
        t_enc_start = time.perf_counter()
        
        ycbcr = np.array(Image.fromarray(rgb).convert('YCbCr')).astype(np.float32)
        Y = ycbcr[..., 0:1].transpose(2, 0, 1)
        Cb_down = ycbcr[..., 1].reshape(H//2, 2, W//2, 2).mean(axis=(1, 3))
        Cr_down = ycbcr[..., 2].reshape(H//2, 2, W//2, 2).mean(axis=(1, 3))
        Cb = Cb_down[None, ...]
        Cr = Cr_down[None, ...]
        
        enc_Y = encode_image_py(Y, wavelet=WAVELET, level=LEVEL, max_bits=bits_Y, quantization_scale=QUANT_SCALE, mode=MODE)
        enc_Cb = encode_image_py(Cb, wavelet=WAVELET, level=LEVEL, max_bits=bits_Cb, quantization_scale=QUANT_SCALE, mode=MODE)
        enc_Cr = encode_image_py(Cr, wavelet=WAVELET, level=LEVEL, max_bits=bits_Cr, quantization_scale=QUANT_SCALE, mode=MODE)
        
        enc_ms = (time.perf_counter() - t_enc_start) * 1000
        # --- 编码计时结束 ---

        # 保存 SPIHT 嵌入式码流（每图每档 3 个 .npz：Y / Cb / Cr，可回读解码）
        enc_dir = ENC_DIR / f"bpp_{target_bpp:.2f}"
        enc_dir.mkdir(parents=True, exist_ok=True)
        save_encoding(enc_Y, enc_dir / f"{name}.Y.npz", level=LEVEL, img_h=H, img_w=W)
        save_encoding(enc_Cb, enc_dir / f"{name}.Cb.npz", level=LEVEL, img_h=H // 2, img_w=W // 2)
        save_encoding(enc_Cr, enc_dir / f"{name}.Cr.npz", level=LEVEL, img_h=H // 2, img_w=W // 2)

        # --- 解码计时开始：包含上采样和转回RGB ---
        t_dec_start = time.perf_counter()
        
        dec_Y = decode_image_py(enc_Y)
        dec_Cb = decode_image_py(enc_Cb)
        dec_Cr = decode_image_py(enc_Cr)
        
        # 修复 P2：使用 PIL 的双线性插值进行上采样
        cb_img = Image.fromarray(dec_Cb[0]).resize((W, H), Image.BILINEAR)
        cr_img = Image.fromarray(dec_Cr[0]).resize((W, H), Image.BILINEAR)
        dec_Cb_full = np.array(cb_img)
        dec_Cr_full = np.array(cr_img)
        
        recon_ycbcr = np.stack([dec_Y[0], dec_Cb_full, dec_Cr_full], axis=-1)
        
        # 修复 P2：加入 np.round 避免直接截断偏暗
        recon_ycbcr = np.round(recon_ycbcr).clip(0, 255).astype(np.uint8)
        recon_rgb = np.array(Image.fromarray(recon_ycbcr, mode='YCbCr').convert('RGB'))
        
        dec_ms = (time.perf_counter() - t_dec_start) * 1000
        # --- 解码计时结束 ---

        # 纯 Python 版输出本身就是比特数，不需要乘 8
        actual_bpp = (len(enc_Y.encoded_bytes) + len(enc_Cb.encoded_bytes) + len(enc_Cr.encoded_bytes)) / (H * W)
        p = psnr_fn(rgb, recon_rgb, data_range=255)
        s = ssim_fn(rgb, recon_rgb, channel_axis=2, data_range=255)

        out_dir = RECON_DIR / f"bpp_{target_bpp:.2f}"
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(recon_rgb).save(out_dir / f"{name}.png")

        records.append({
            "image": name,
            "target_bpp": target_bpp,
            "actual_bpp": round(actual_bpp, 5),
            "psnr": round(float(p), 3),
            "ssim": round(float(s), 5),
            "enc_ms": round(enc_ms, 1),
            "dec_ms": round(dec_ms, 1),
        })
        print(f"{name:>9} {target_bpp:7.2f} {actual_bpp:8.4f} {p:7.2f} {s:7.4f} {enc_ms:7.1f} {dec_ms:7.1f}")

csv_path = METRIC_DIR / "spiht_metrics.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print("\n=== 按 target_bpp 汇总（24 张平均） ===")
for target in BPP_LIST:
    rs = [r for r in records if r["target_bpp"] == target]
    print(f"target={target:.2f}: actual={np.mean([r['actual_bpp'] for r in rs]):.4f}, "
          f"PSNR={np.mean([r['psnr'] for r in rs]):.2f}, "
          f"SSIM={np.mean([r['ssim'] for r in rs]):.4f}")

print(f"\nCSV: {csv_path}")
print(f"重建图: {RECON_DIR}")