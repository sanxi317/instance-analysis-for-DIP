import numpy as np

def validate_inputs(prediction,gt):
    if not isinstance(prediction,np.ndarray) or not isinstance(gt,np.ndarray):
        raise ValueError("输入必须是numpy.ndarray")
    if prediction.ndim != 2 or gt.ndim != 2:
        raise ValueError("输入必须是二值图像")
    if prediction.shape!=gt.shape or prediction.size==0:
        raise ValueError("预测与GT的尺寸必须一致且非空")
    if prediction.dtype!=np.bool_ or gt.dtype!=np.bool_:
        raise TypeError("输入必须为bool,True表示文字")

def confusion_matrix(prediction,gt):
    validate_inputs(prediction,gt)
    tp=int(np.count_nonzero(prediction&gt))
    tn=int(np.count_nonzero(~prediction&~gt))
    fp=int(np.count_nonzero(prediction&~gt))
    fn=int(np.count_nonzero(~prediction&gt))
    return tp,fp,tn,fn

def f_measure(prediction,gt):
    tp,fp,_,fn=confusion_matrix(prediction,gt)
    denominator=2*tp+fp+fn
    return 2*tp/denominator if denominator else 1.0

def psnr(prediction,gt):
    validate_inputs(prediction,gt)
    mse=np.count_nonzero(prediction!=gt)/gt.size
    return -10*np.log10(mse) if mse else np.inf

def drd_weight():
    y,x=np.mgrid[-2:3,-2:3]
    distance=np.sqrt(x*x+y*y)
    weights=np.zeros((5,5),dtype=np.float64)
    np.divide(1.0,distance,out=weights,where=distance>0)
    return weights/weights.sum()

def non_uniform_blocks(gt):
    h,w=gt.shape
    ys=np.arange(0,h,8)
    xs=np.arange(0,w,8)
    sums=np.add.reduceat(np.add.reduceat(gt.astype(np.int32),ys,axis=0),xs,axis=1)
    sizes=np.minimum(8,h-ys)[:,None]*np.minimum(8,w-xs)[None,:]
    return int(np.count_nonzero((sums>0)&(sums<sizes)))

def drd(prediction,gt):
    validate_inputs(prediction,gt)
    wrong=prediction!=gt
    if not wrong.any():
        return 0.0
    nubn=non_uniform_blocks(gt)
    if nubn==0:
        return np.inf
    h,w=gt.shape
    weights=drd_weight()
    total=0.0
    for dy in range(-2,3):
        for dx in range(-2,3):
            if dx==0 and dy==0:
                continue
            y0,y1=max(0,-dy),min(h,h-dy)
            x0,x1=max(0,-dx),min(w,w-dx)
            if y0>=y1 or x0>=x1:
                continue
            center=(slice(y0,y1),slice(x0,x1))
            neighbor=(slice(y0+dy,y1+dy),slice(x0+dx,x1+dx))
            mismatch=wrong[center]&(prediction[center]!=gt[neighbor])
            total+=weights[dy+2,dx+2]*np.count_nonzero(mismatch)
    return float(total/nubn)

def evaluate(prediction,gt):
    return{
        "f_measure":f_measure(prediction,gt),
        "psnr":psnr(prediction,gt),
        "drd":drd(prediction,gt),
    }