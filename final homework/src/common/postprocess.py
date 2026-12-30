import cv2
import numpy as np

def remove_small_components(mask, min_area=3):
    mask = mask.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    return mask.astype(np.bool_)

def repair_strokes(mask, close_size=3):
    mask = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (close_size, close_size))
    result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE)
    return result.astype(np.bool_)

def postprocess(mask, min_area=3, close_size=3):
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("输入应为二维布尔数组")

    if min_area > 1:
        mask = remove_small_components(mask, min_area)
    if close_size > 1:
        mask = repair_strokes(mask, close_size)

    return mask