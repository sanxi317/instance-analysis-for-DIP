import cv2
import numpy as np

def estimate_background(gray,kernel_size=31):
    if gray.ndim!=2 or gray.dtype!=np.uint8 or gray.size==0:
        raise ValueError("gray必须是非空二维灰度图")
    if not isinstance(kernel_size,int) or kernel_size<3 or kernel_size%2==0:
        raise ValueError("kernel_size必须是大于等于3的奇数")
    kernel=np.ones((kernel_size,kernel_size),dtype=np.uint8)
    return cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_REPLICATE)

def normalize_background(gray,backgroud):
    if gray.shape!=backgroud.shape:
        raise ValueError("灰度图与背景图尺寸必须一致")
    ratio=gray.astype(np.float32)/np.maximum(backgroud.astype(np.float32),1.0)
    return np.clip(np.rint(255.0*ratio),0,255).astype(np.uint8)

def improved(gray,otsu_func,kernel_size=31):
    background=estimate_background(gray,kernel_size)
    normalized=normalize_background(gray,background)
    threshold,prediction=otsu_func(normalized)
    return prediction,background,normalized,threshold