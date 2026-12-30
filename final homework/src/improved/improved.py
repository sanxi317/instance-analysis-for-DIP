import cv2
import numpy as np

def estimate_background(gray,kernel_size=31):
    if gray.ndim != 2:
        raise ValueError("gray为二维灰度图像")
    
    kernel = np.ones((kernel_size, kernel_size), dtype = np.uint8)
    return cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_REPLICATE)

def normalize_background(gray,background):
    if gray.shape != background.shape:
        raise ValueError("灰度图与背景图尺寸必须一致")
    
    gray_ = gray.astype(np.float32)
    background_ = background.astype(np.float32)
    norm = 255 * (gray_ / np.maximum(background_, 1.0))
    norm = np.rint(norm)
    norm = np.clip(norm, 0, 255)
    return norm.astype(np.uint8)

def improved(gray,otsu_func,kernel_size=31):

    background = estimate_background(gray, kernel_size)
    normalized = normalize_background(gray, background)
    threshold, prediction = otsu_func(normalized)
    return prediction, background, normalized, threshold