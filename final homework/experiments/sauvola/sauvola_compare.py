from src.common.dataset import load_pair, read_pairs
from src.sauvola.sauvola import sauvola_base, sauvola_fast, sauvola
from pathlib import Path
from PIL import Image
import numpy as np
import time

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "results" / "sauvola"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

examples = read_pairs(DATASET_DIR, 2017)

gray, gt_mask = load_pair(DATASET_DIR, examples[0], foreground_value = 0)


window_size = 15
k = 0.1
r = 128
start = time.perf_counter()
threshold1, result_mask1 = sauvola_base(gray, window_size, k, r)
end = time.perf_counter()
print(f"sauvola_base 运行时间：{end - start : .4f} 秒")

start = time.perf_counter()
threshold2, result_mask2 = sauvola_fast(gray, window_size, k, r)
end = time.perf_counter()
print(f"sauvola_fast 运行时间：{end - start : .4f} 秒")

start = time.perf_counter()
threshold3, result_mask3 = sauvola(gray, window_size, k, r)
end = time.perf_counter()
print(f"sauvola 运行时间：{end - start : .4f} 秒")

print(f"图像大小：{gray.shape}")

if np.array_equal(result_mask1, result_mask2) and np.array_equal(result_mask1, result_mask3) and np.max(np.abs(threshold1 - threshold2)) < 0.001 and np.max(np.abs(threshold1 - threshold3)) < 0.001:
    print("版本一致性校验通过")
else:
    raise AssertionError("版本一致性校验失败")

result = Image.fromarray(
    (~result_mask3).astype("uint8") * 255
)
result.save(OUTPUT_DIR / "sauvola.png")

gt = Image.fromarray(
    (~gt_mask).astype("uint8") * 255
)
gt.save(OUTPUT_DIR / "gt.png")

original = Image.fromarray(gray)
original.save(OUTPUT_DIR / "original.png")