import cv2
import numpy as np

def postprocess(mask,min_area=3,close_size=3):
    if mask.dtype!=np.bool_ or mask.ndim!=2:
        raise ValueError("mask必须为二维布尔掩膜")
    image=mask.astype(np.uint8)
    if min_area>1:
        _,labels,stats,_=cv2.connectedComponentsWithStats(image,connectivity=8)
        keep=stats[:,cv2.CC_STAT_AREA]>=min_area
        keep[0]=False
        image=keep[labels].astype(np.uint8)
    if close_size>1:
        kernel=cv2.getStructuringElement(cv2.MORPH_CROSS,(close_size,close_size))
        image=cv2.morphologyEx(image,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_REPLICATE)
    return image.astype(bool)