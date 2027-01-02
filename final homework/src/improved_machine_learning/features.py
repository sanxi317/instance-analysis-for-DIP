import numpy as np
import cv2
from  pathlib import Path
import src.common.dataset
import argparse
import json
import time


#全参数配置--------------------------------------
PROJECT_DIR=Path(__file__).resolve().parents[2]


DATASET_DIR=PROJECT_DIR/"dataset"
#数据集路径
FEATURE_DIMS={"statistics":19,"relative_darkness":6,"gradient":10,"gabor":12,"structure_tensor":6}
#特征表配置
GRAY_DIR=PROJECT_DIR/"results"/"grayscale"
#灰度图路径
OUTPUT_DIR = PROJECT_DIR / "results" / "feature_for_rondom_forest"
#输出路径

FEATURE_DTYPE=np.float32

LABEL_DTYPE=np.bool_


#对尺度窗口       
WINDOWS= (5,15,31)

#Relative Darkness 灰度差阀值
DELTAS=(5,15)

#Gabor 滤波参数
GABOR_ANGLES=(0,45,90,135)
GABOR_WAVELENGTHS=(4,8,12)
GABOR_GAMMA=0.5
GABOR_SIGMA_RATIO=0.56
GABOR_ENERGY_WINDOW=5


EPS=1E-6

#边界处理：镜像延拓
BORDER=cv2.BORDER_REFLECT_101


#局部均值与标准差公共函数


#计算均值与标准差
def local_mean_std(
        image:np.ndarray,
        window_size:int
)->tuple[np.ndarray,np.ndarray]:
    image=image.astype(np.float64,copy=False)
    mean=cv2.boxFilter(
    image,
    ddepth=cv2.CV_64F,
    ksize=(window_size,window_size),
    normalize=True,
    borderType=cv2.BORDER_REFLECT_101
    )

    mean_square=cv2.boxFilter(
    image*image,
    ddepth=cv2.CV_64F,
    ksize=(window_size,window_size),
    normalize=True,
    borderType=cv2.BORDER_REFLECT_101
)
    variance=np.maximum(
        mean_square-mean*mean,
        0.0
    )
    std=np.sqrt(variance)
    return mean,std


#局部统计特征提取---------------------------------------

#函数接口
def extract_statistics(gray: np.ndarray)-> np.ndarray:
    I=gray.astype(np.float32,copy=False)
    h,w=I.shape
    n=len(WINDOWS)
    features=np.empty(
        (h,w,1+6*n),
        dtype=np.float32
    )
    features[:,:,0]=I
    for i,size in enumerate(WINDOWS):
        mean,std=local_mean_std(I,size)
        diff=I-mean

        kernel=np.ones(
                (size,size),
                dtype=np.uint8  
            )
        low=cv2.erode(
                I,
                kernel,
                borderType=BORDER
        )
        high=cv2.dilate(
                I,
                kernel,
                borderType=BORDER
        )
        span=high-low
        features[:,:,1+i]=mean
        features[:,:,1+n+i]=std
        # 局部灰度差
        features[:, :, 1 + 2*n + i] = diff
        # 标准化局部灰度
        features[:, :, 1 + 3*n + i] = np.divide(diff,std,out=np.zeros_like(diff),where=std>EPS)
        # 局部极差
        features[:, :, 1 + 4*n + i] = span
        # 局部归一化灰度
        features[:, :, 1 + 5*n + i] = (
            (I - low) / (span + EPS)
        )
    return features

#相对暗度特征提取
def extract_rd(gray:np.ndarray) -> np.ndarray:
    if gray.ndim !=2 or gray.dtype!=np.uint8:
        raise ValueError("需要二维 uint8灰度图")

    h,w =gray.shape
    features=np.zeros(
        (h,w,len(WINDOWS)*len(DELTAS)),
        dtype=np.float32
    )

    pad=max(WINDOWS)//2
    padded =cv2.copyMakeBorder(
        gray,
        pad,pad,
        pad,pad,
        BORDER
    )
    flat=gray.ravel()
    order=np.argsort(
        flat,
        kind="stable"
    )

    counts=np.bincount(
        flat,minlength=256
    )
    starts=np.r_[0,counts.cumsum()]

    for v in np.unique(flat):
        v=int(v)
        idx=order[starts[v]:starts[v+1]]
        y,x=np.divmod(idx,w)

        for j,delta in enumerate(DELTAS):
                threshold=v+delta
                if threshold>=255:
                    continue
                mask=(padded>threshold).astype(np.uint8)
        
                integral=cv2.integral(
                    mask,
                    sdepth=cv2.CV_32S
                )
                for i, size in enumerate(WINDOWS):
                
                        radius = size // 2
                
                        y0 = y + pad - radius
                        x0 = x + pad - radius
                
                        y1 = y0 + size
                        x1 = x0 + size
                        count = (
                                integral[y1, x1]
                                - integral[y0, x1]
                                - integral[y1, x0]
                                + integral[y0, x0]
                                )
                        channel = i * len(DELTAS) + j
                
                        features[y, x, channel] = (
                        count / (size * size)
                        )

    return features

#梯度与边缘特征提取

#Sobel梯度计算
def sobel_xy(gray:np.ndarray)->tuple[np.ndarray,np.ndarray]:
     gx=cv2.Sobel(
          gray,cv2.CV_32F,1,0,
          ksize=3,borderType=BORDER
     )

     gy=cv2.Sobel(
          gray,cv2.CV_32F,0,1,ksize=3,borderType=BORDER
     )

     return gx,gy


#函数接口与内存分配
def extract_gradient(gray:np.ndarray,gx:np.ndarray,gy:np.ndarray)->np.ndarray:
    h,w=gray.shape
    n=len(WINDOWS)
    features=np.empty((h,w,4+2*n),dtype=np.float32)

    magnitude=np.hypot(gx,gy)
    features[:,:,0]=np.abs(gx)
    features[:,:,1]=np.abs(gy)
    features[:,:,2]=magnitude

    features[:,:,3]=cv2.Laplacian(gray,cv2.CV_32F,ksize=3,borderType=BORDER)

    for i,size in enumerate(WINDOWS):
         mean,std=local_mean_std(magnitude,size)
         features[:,:,4+i]=mean
         features[:,:,4+n+i]=std

    return features

#Gabor滤波特征提取

#单方向、单波长的Gabor能量函数
def gabor_energy(image: np.ndarray,angle: float,wavelength: float) -> np.ndarray:
    theta=np.deg2rad(angle)
    sigma = GABOR_SIGMA_RATIO * wavelength


    radius=int(np.ceil(3*sigma*max(1,1/GABOR_GAMMA)))

    size=2*radius+1
    power=np.zeros(image.shape,dtype=np.float32)
    for phase in (0.0, -np.pi / 2):
        kernel = cv2.getGaborKernel(
            (size, size),
            sigma,
            theta,
            wavelength,
            GABOR_GAMMA,
            phase,
            ktype=cv2.CV_32F
        )
        response=cv2.filter2D(image,cv2.CV_32F,kernel,borderType=BORDER)
        power+=response*response

    w=GABOR_ENERGY_WINDOW
    energy=cv2.blur(power,(w,w),borderType=BORDER)

    return energy

#Gabor特征提取
def extract_gabor(gray:np.ndarray)->np.ndarray:
    image=gray.astype(np.float32,copy=False)
    h,w=image.shape

    n_angles=len(GABOR_ANGLES)
    n_waves=len(GABOR_WAVELENGTHS)
    features = np.empty(
        (h, w, n_angles * n_waves),
        dtype=np.float32
    )
    for i, angle in enumerate(GABOR_ANGLES):
        for j, wavelength in enumerate(GABOR_WAVELENGTHS):
            channel = i * n_waves + j
            features[:, :, channel] = gabor_energy(
                image,
                angle,
                wavelength
            )

    return features

#结构张量提取
def extract_structure_tensor(gx:np.ndarray,gy:np.ndarray)->np.ndarray:
    h,w=gx.shape
    n=len(WINDOWS)
    features=np.empty((h,w,2*n),dtype=np.float32)
    
    xx = gx * gx
    xy = gx * gy
    yy = gy * gy

    for i,size in enumerate(WINDOWS):
        sigma=size/6.0
        ksize=(size,size)
        a = cv2.GaussianBlur(
            xx,
            ksize,
            sigma,
            borderType=BORDER
        )
        b = cv2.GaussianBlur(
            xy,
            ksize,
            sigma,
            borderType=BORDER
        )
        c = cv2.GaussianBlur(
            yy,
            ksize,
            sigma,
            borderType=BORDER
        )
        energy=a+c
        gap=np.hypot(a-c,2*b)
        coherence=gap/(energy+EPS)
        coherence=np.clip(coherence,0.0,1.0)

        features[:, :, i] = energy
        features[:, :, n + i] = coherence

    return features


#构建图片索引表
def build_metadata(year:int=2017)->tuple[list,int]:
     pairs=src.common.dataset.read_pairs(DATASET_DIR,year=year)
     pairs=sorted(pairs,key=lambda row: int(row["id"]))

     if not pairs:
          raise ValueError(f"未找到 DIBCO{year}数据")

     metadata=[]
     offset=0
     for row in pairs:
          image_id=int(row["id"])
          height=int(row["height"])
          width=int(row["width"])

          if height<=0 or width<=0:
               raise ValueError(f"图片{image_id}尺寸异常")

          num_pixels=height*width
          start=offset
          end=start +num_pixels

          metadata.append({
            "year": year,
            "id": image_id,
            "track": row["track"],
            "height": height,
            "width": width,
            "num_pixels": num_pixels,
            "start": start,
            "end": end,
            "image": row["image"],
            "gt": row["gt"]
        })

          offset=end

     return metadata,offset




#创建五张特征表
def create_feature_tables(
        output_dir:Path,
        total_pixels:int
)->tuple[dict,np.memmap]:
    output_dir.mkdir(parents=True,exist_ok=False)
    tables={}

    for name,dim in FEATURE_DIMS.items():
        file_path = output_dir / f"{name}.npy"
        tables[name] = np.lib.format.open_memmap(
            file_path,
            mode="w+",
            dtype=FEATURE_DTYPE,
            shape=(total_pixels, dim)
        )

    labels=np.lib.format.open_memmap(
         output_dir/"labels.npy",
         mode="w+",
         dtype=LABEL_DTYPE,
         shape=(total_pixels,)
    )

    return tables,labels

# 保存特征表元数据
def save_metadata(
    output_dir: Path,
    metadata: list,
    total_pixels: int
) -> None:

    info = {
        "total_images": len(metadata),
        "total_pixels": total_pixels,
        "total_features": sum(FEATURE_DIMS.values()),

        "feature_dims": FEATURE_DIMS,

        "feature_dtype": np.dtype(FEATURE_DTYPE).name,
        "label_dtype": np.dtype(LABEL_DTYPE).name,

        "parameters": {
            "windows": WINDOWS,
            "deltas": DELTAS,
            "gabor_angles": GABOR_ANGLES,
            "gabor_wavelengths": GABOR_WAVELENGTHS,
            "gabor_gamma": GABOR_GAMMA,
            "gabor_sigma_ratio": GABOR_SIGMA_RATIO,
            "gabor_energy_window": GABOR_ENERGY_WINDOW
        },

        "images": metadata
    }

    file_path = output_dir / "metadata.json"

    with open(file_path, "w", encoding="utf-8") as f:

        json.dump(
            info,
            f,
            ensure_ascii=False,
            indent=4
        )

# 将单组特征写入对应特征表
def write_feature(
    tables: dict,
    name: str,
    features: np.ndarray,
    row: dict
) -> None:

    start = row["start"]
    end = row["end"]

    h = row["height"]
    w = row["width"]

    dim = FEATURE_DIMS[name]

    # 检查特征矩阵形状
    if features.shape != (h, w, dim):
        raise ValueError(
            f"{name} 特征维度错误: {features.shape}"
        )

    # 检查是否存在 NaN 或 Inf
    if not np.isfinite(features).all():
        raise ValueError(
            f"{name} 存在非法数值"
        )

    tables[name][start:end, :] = features.reshape(
        -1, dim
    )

# 提取单张图片的全部特征
def extract_single_image(
    row: dict,
    tables: dict,
    labels: np.memmap
) -> None:

    gray, gt = src.common.dataset.load_pair(
        DATASET_DIR,
        row,
        foreground_value=0
    )

    h = row["height"]
    w = row["width"]

    start = row["start"]
    end = row["end"]

    if gray.shape != (h, w):
        raise ValueError(
            f"图片 {row['id']} 尺寸异常"
        )

    if gt.shape != (h, w):
        raise ValueError(
            f"图片 {row['id']} GT尺寸异常"
        )

    # 1. 统计特征
    write_feature(
        tables,
        "statistics",
        extract_statistics(gray),
        row
    )

    # 2. 相对暗度特征
    write_feature(
        tables,
        "relative_darkness",
        extract_rd(gray),
        row
    )

    # 计算公共Sobel梯度
    gx, gy = sobel_xy(gray)

    # 3. 梯度特征
    write_feature(
        tables,
        "gradient",
        extract_gradient(gray, gx, gy),
        row
    )

    # 4. 结构张量特征
    write_feature(
        tables,
        "structure_tensor",
        extract_structure_tensor(gx, gy),
        row
    )

    # 释放梯度数组引用
    del gx, gy

    # 5. Gabor特征
    write_feature(
        tables,
        "gabor",
        extract_gabor(gray),
        row
    )

    # 写入真实标签
    labels[start:end] = gt.reshape(-1)

def extract_all_images(year:int=2017)->None:
    start_time=time.perf_counter()

    metadata,total_pixels=build_metadata(year)

    output_dir=OUTPUT_DIR/f"DIBCO{year}"
    total_features=sum(FEATURE_DIMS.values())

    storage=(total_pixels*total_features*np.dtype(FEATURE_DTYPE).itemsize/(1024**3))

    print("-" * 60)
    print(f"数据集: DIBCO{year}")
    print(f"图片数量: {len(metadata)}")
    print(f"像素数量: {total_pixels:,}")
    print(f"特征维度: {total_features}")
    print(f"预计特征存储空间: {storage:.2f} GiB")
    print(f"输出目录: {output_dir}")
    print("-"* 60)

    # 创建特征表和标签表
    tables, labels = create_feature_tables(
        output_dir,
        total_pixels
    )

    # 逐张图片提取
    for i, row in enumerate(metadata, start=1):

        image_start = time.perf_counter()

        print(
            f"[{i}/{len(metadata)}] "
            f"正在处理图片 {row['id']} "
            f"({row['height']} × {row['width']})",
            flush=True
        )

        extract_single_image(
            row,
            tables,
            labels
        )

        # 将数据刷新到磁盘
        for table in tables.values():
            table.flush()

        labels.flush()
        image_time = time.perf_counter() - image_start
        elapsed = time.perf_counter() - start_time

        # 按已处理的像素数量估算剩余时间
        processed = row["end"]
        remaining = (
            elapsed
            * (total_pixels - processed)
            / processed
        )

        print(
            f"本张耗时: {image_time:.2f}s | "
            f"累计耗时: {elapsed:.2f}s | "
            f"预计剩余: {remaining / 60:.2f}min",
            flush=True
        )
    # 全部提取成功后保存元数据
    save_metadata(
        output_dir,
        metadata,
        total_pixels
    )
    total_time = time.perf_counter() - start_time
    print("-" * 60)
    print("全部特征提取完成")
    print(f"总耗时: {total_time:.2f}s")
    print(f"总耗时: {total_time / 60:.2f}min")
    print("-" * 60)

# 程序入口
def main():

    parser = argparse.ArgumentParser(
        description="DIBCO文档图像随机森林特征提取"
    )

    parser.add_argument(
        "--year",
        type=int,
        default=2017,
        choices=[2017, 2019],
        help="选择数据集年份"
    )

    args = parser.parse_args()

    extract_all_images(args.year)


if __name__ == "__main__":
    main()
          
     