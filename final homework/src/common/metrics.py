import numpy as np

def validate_inputs(prediction, gt):
    if prediction.ndim != 2 or gt.ndim != 2:
        raise ValueError("输入必须是二维图像")
    
    if prediction.shape!=gt.shape or prediction.size==0:
        raise ValueError("预测与GT的尺寸必须一致且非空")
    
    if prediction.dtype!=np.bool_ or gt.dtype!=np.bool_:
        raise TypeError("输入必须为bool")

def confusion_matrix(prediction, gt):
    validate_inputs(prediction, gt)

    tp=int(np.count_nonzero(prediction & gt))
    tn=int(np.count_nonzero(~prediction & ~gt))
    fp=int(np.count_nonzero(prediction & ~gt))
    fn=int(np.count_nonzero(~prediction & gt))
    return tp, fp, tn, fn

def f_measure(prediction, gt):
    tp,fp,_,fn = confusion_matrix(prediction, gt)
    mid = 2 * tp + fp + fn
    if mid != 0:
        return (2 * tp) / mid
    else:
        return 1.0

def psnr(prediction, gt):
    validate_inputs(prediction, gt)

    mse = np.count_nonzero(prediction != gt) / gt.size
    if mse == 0:
        return np.inf
    else:
        psnr_= -10 * np.log10(mse)
        return psnr_

def drd_weight():
    matrix = np.zeros((5,5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            distance = np.sqrt((i - 2)**2 + (j - 2)**2)
            if distance != 0:
                matrix[i, j] = 1 / distance
    return matrix / np.sum(matrix)

def non_uniform_blocks(gt):
    nubn = 0
    h,w=gt.shape
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = gt[i : i + 8, j : j + 8]
            if np.any(block) != 0 and np.all(block) == 0:
                nubn += 1
    return nubn

def drd(prediction,gt):
    validate_inputs(prediction,gt)
    wrong = prediction != gt
    if not wrong.any():
        return 0.0
    nubn = non_uniform_blocks(gt)
    if nubn == 0:
        return np.inf
    h, w = gt.shape
    weights = drd_weight()
    total = 0.0
    for dy in range(-2,3):
        for dx in range(-2,3):
            if dx==0 and dy==0:
                continue
            y0, y1 = max(0, -dy), min(h, h-dy)
            x0, x1 = max(0, -dx), min(w, w-dx)
            if y0>=y1 or x0>=x1:
                continue
            center = (slice(y0, y1), slice(x0, x1))
            neighbor = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
            mismatch = wrong[center] & (prediction[center] != gt[neighbor])
            total += weights[dy+2,dx+2] * np.count_nonzero(mismatch)
    return float(total / nubn)

def evaluate(prediction,gt):
    return{
        "f_measure":f_measure(prediction,gt),
        "psnr":psnr(prediction,gt),
        "drd":drd(prediction,gt),
    }