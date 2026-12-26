from pathlib import Path
import sys, time
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

PKG_DIR = Path(__file__).resolve().parent / "spiht_pkg"
sys.path.insert(0, str(PKG_DIR.parent))
from spiht_pkg.spiht_py import encode_image_py, decode_image_py

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RGB_DIR = PROJECT_ROOT / "out" / "preprocessed" / "rgb_npy"

BPP_LIST = [0.25, 0.5, 0.75, 1.0, 1.5]
NAME = "kodim01"
WAVELET = "bior2.2"
MODE = "reflect"
QUANT_SCALE = 1.0
LEVEL = 4

rgb = np.load(RGB_DIR / f"{NAME}_rgb.npy")
H, W, _ = rgb.shape
print(f"{NAME}: {W}x{H}")

ycbcr = np.array(Image.fromarray(rgb).convert('YCbCr')).astype(np.float32)
Y = ycbcr[..., 0:1].transpose(2, 0, 1)

# 对 Cb 和 Cr 进行 2x2 下采样 (模仿 4:2:0)
Cb_full = ycbcr[..., 1]
Cr_full = ycbcr[..., 2]
Cb_down = Cb_full.reshape(H//2, 2, W//2, 2).mean(axis=(1, 3))
Cr_down = Cr_full.reshape(H//2, 2, W//2, 2).mean(axis=(1, 3))
Cb = Cb_down[None, ...]
Cr = Cr_down[None, ...]

print(f"{'target':>7} {'actual':>8} {'PSNR':>7} {'SSIM':>7}")
for target_bpp in BPP_LIST:
    # 总码率预算，Y分 85%，Cb和Cr各分 7.5%
    total_bits = int(H * W * target_bpp)
    bits_Y = int(total_bits * 0.85)
    bits_Cb = int(total_bits * 0.075)
    bits_Cr = int(total_bits * 0.075)
    
    # 编码 Y
    enc_Y = encode_image_py(Y, wavelet=WAVELET, level=LEVEL, max_bits=bits_Y, quantization_scale=QUANT_SCALE, mode=MODE)
    dec_Y = decode_image_py(enc_Y)
    
    # 编码 Cb, Cr
    enc_Cb = encode_image_py(Cb, wavelet=WAVELET, level=LEVEL, max_bits=bits_Cb, quantization_scale=QUANT_SCALE, mode=MODE)
    dec_Cb = decode_image_py(enc_Cb)
    enc_Cr = encode_image_py(Cr, wavelet=WAVELET, level=LEVEL, max_bits=bits_Cr, quantization_scale=QUANT_SCALE, mode=MODE)
    dec_Cr = decode_image_py(enc_Cr)
    
    # 将 Cb 和 Cr 上采样回原尺寸
    dec_Cb_full = np.repeat(np.repeat(dec_Cb[0], 2, axis=0), 2, axis=1)
    dec_Cr_full = np.repeat(np.repeat(dec_Cr[0], 2, axis=0), 2, axis=1)
    
    # 合并并转回 RGB
    recon_ycbcr = np.stack([dec_Y[0], dec_Cb_full, dec_Cr_full], axis=-1)
    recon_ycbcr = recon_ycbcr.clip(0, 255).astype(np.uint8)
    recon_rgb = np.array(Image.fromarray(recon_ycbcr, mode='YCbCr').convert('RGB'))
    
    actual_bpp = (len(enc_Y.encoded_bytes) + len(enc_Cb.encoded_bytes) + len(enc_Cr.encoded_bytes)) / (H * W)
    p = psnr_fn(rgb, recon_rgb, data_range=255)
    s = ssim_fn(rgb, recon_rgb, channel_axis=2, data_range=255)
    print(f"{target_bpp:7.2f} {actual_bpp:8.4f} {p:7.2f} {s:7.4f}")