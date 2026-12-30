import numpy as np

def otsu(gray: np.ndarray) -> tuple[int | None, np.ndarray]:

    histogram = np.bincount(gray.ravel(), minlength=256)
    total_count = np.sum(histogram)
    total_sum = 0
    for intensity, count in enumerate(histogram):
        total_sum += intensity * int(count)

    # 暗像素类别中的像素总数
    dark_count = 0
    # 暗像素类别中的像素值总和
    dark_sum = 0
    # 最佳阈值
    best_threshold = None
    # 目前找到的最大类间方差
    best_score = -1.0

    for threshold in range(255):
        count = int(histogram[threshold])
        dark_count += count
        dark_sum += threshold * count
        light_count = total_count - dark_count

        if dark_count == 0 or light_count == 0:
            continue

        light_sum = total_sum - dark_sum
        dark_mean = dark_sum / dark_count
        light_mean = light_sum / light_count
        dark_weight = dark_count / total_count
        light_weight = light_count / total_count

        score = dark_weight * light_weight * (dark_mean - light_mean) ** 2

        if score > best_score:
            best_score = score
            best_threshold = threshold

    # 整张图只有一种灰度时，无法分成两组。
    if best_threshold is None:
        return None, np.zeros_like(gray, dtype=bool)                   

    # 二值化
    text_mask = gray <= best_threshold
    return best_threshold, text_mask