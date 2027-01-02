import numpy as np
import json 
import time
import cv2
from src.common.metrics import evaluate
from pathlib import Path
from .features import (OUTPUT_DIR,FEATURE_DIMS)
from sklearn.ensemble import RandomForestClassifier
from .features import (WINDOWS,DELTAS,GABOR_ANGLES,GABOR_WAVELENGTHS)
from src.common.postprocess import postprocess

# 参数配置
POST_PARAMS = {
    "min_area": 3,
    "close_size": 3
}
PREDICT_BATCH_SIZE = 200000
RANDOM_SEED=42  #随机种子
RF_PARAMS = {
    "n_estimators": 50,
    "max_depth": 12,
    "min_samples_split": 20,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "criterion": "gini",
    "bootstrap": True,
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}

EXPERIMENTS = {
    "RF-1": (
        "statistics",
    ),
    "RF-2": (
        "statistics",
        "relative_darkness"
    ),
    "RF-3": (
        "statistics",
        "relative_darkness",
        "gradient"
    ),
    "RF-4": (
        "statistics",
        "relative_darkness",
        "gradient",
        "gabor"
    ),
    "RF-5": (
        "statistics",
        "relative_darkness",
        "gradient",
        "structure_tensor"
    ),
    "RF-6": (
        "statistics",
        "relative_darkness",
        "gradient",
        "gabor",
        "structure_tensor"
    )
}
YEAR=2017
FEATURE_DIR=OUTPUT_DIR/f"DIBCO{YEAR}"
FG_SAMPLES = 19900
BG_SAMPLES = 79600
SAMPLES_PER_IMAGE = FG_SAMPLES + BG_SAMPLES
N_SPLITS=5


#读取元数据与标签表
def load_metadata_labels(feature_dir:Path)->tuple[dict,np.memmap]:
    metadata_path=feature_dir/"metadata.json"
    labels_path=feature_dir/"labels.npy"

    with open(metadata_path,"r",encoding="utf-8") as f:
        metadata=json.load(f)
        labels=np.load(labels_path,mmap_mode="r")

        if labels.shape!=(metadata["total_pixels"],):
            raise ValueError("标签数量与元数据不一致")

        if labels.dtype!=np.bool_:
            raise ValueError("标签类型错误")

        return metadata,labels




#单层图片分层随机采样
def stratified_sample_image(
        row:dict,
        labels:np.ndarray,
        sample_size:int,
        seed:int
    )->np.ndarray:
    start=row["start"]
    end=row["end"]

    y=labels[start:end]
    n_pixels=y.size
    if not 0<sample_size<=n_pixels:
        raise ValueError(f"图片{row['id']}采样数量异常")
    fg_indices=np.flatnonzero(y)
    bg_indices=np.flatnonzero(~y)
    # 固定类别采样数量
    n_fg = FG_SAMPLES
    n_bg = BG_SAMPLES

    # 检查采样总量
    if sample_size != n_fg + n_bg:
        raise ValueError("采样参数不一致")

    # 检查前景数量
    if fg_indices.size < n_fg:
        raise ValueError(f"图片{row['id']}前景像素不足")

    # 检查背景数量
    if bg_indices.size < n_bg:
        raise ValueError(
            f"图片{row['id']}背景像素不足"
        )
    #随机生成器
    rng=np.random.default_rng([seed,row["id"]])

    #无放回随机采样
    sampled_fg=rng.choice(fg_indices,size=n_fg,replace=False)
    sampled_bg=rng.choice(bg_indices,size=n_bg,replace=False)

    # 合并前景和背景索引
    sampled_indices = np.concatenate(
        [sampled_fg, sampled_bg]
    )
    # 随机打乱
    rng.shuffle(sampled_indices)

    sampled_indices+=start
    return sampled_indices

# 批量分层随机采样
def stratified_sample_all(
    metadata: dict,
    labels: np.ndarray,
    sample_size: int,
    seed: int
) -> np.ndarray:

    images = metadata["images"]

    n_images = len(images)

    # 预分配采样索引矩阵
    sample_indices = np.empty(
        (n_images, sample_size),
        dtype=np.int64
    )

    for i, row in enumerate(images):

        # 对单张图片进行分层采样
        indices = stratified_sample_image(
            row,
            labels,
            sample_size,
            seed
        )

        # 写入对应行
        sample_indices[i, :] = indices

        # 统计采样结果
        n_fg = np.count_nonzero(labels[indices])

        n_bg = sample_size - n_fg

        print(
            f"图片 {row['id']:2d} | "
            f"前景: {n_fg:5d} | "
            f"背景: {n_bg:5d} | "
            f"前景比例: {n_fg/sample_size:.2%}"
        )

    return sample_indices


# 检查采样结果
def validate_samples(
    sample_indices: np.ndarray,
    metadata: dict,
    labels: np.ndarray,
    sample_size: int
) -> None:

    images = metadata["images"]

    # 检查矩阵形状
    if sample_indices.shape != (
        len(images), sample_size
    ):
        raise ValueError("采样矩阵形状错误")

    for i, row in enumerate(images):

        indices = sample_indices[i]

        start = row["start"]
        end = row["end"]

        # 检查索引范围
        if np.any(indices < start) or np.any(indices >= end):
            raise ValueError(
                f"图片 {row['id']} 存在越界索引"
            )

        # 检查重复采样
        if np.unique(indices).size != sample_size:
            raise ValueError(
                f"图片 {row['id']} 存在重复采样"
            )

        # 实际前景数量
        actual_fg = np.count_nonzero(
            labels[indices]
        )
        # 实际背景数量
        actual_bg = indices.size - actual_fg
       # 检查前景采样数量
        if actual_fg != FG_SAMPLES:
            raise ValueError(
                f"图片 {row['id']} 前景采样数量错误"
            )
        # 检查背景采样数量
        if actual_bg != BG_SAMPLES:
            raise ValueError(
                f"图片 {row['id']} 背景采样数量错误"
            )

    print("采样正确性检查通过")

def prepare_samples()->None:
    metadata,labels=load_metadata_labels(FEATURE_DIR)

    sample_indices=stratified_sample_all(metadata,labels,SAMPLES_PER_IMAGE,RANDOM_SEED)
    validate_samples(sample_indices,metadata,labels,SAMPLES_PER_IMAGE)

    output_path=FEATURE_DIR/"sample_indices.npy"
    np.save(output_path,sample_indices)

    total=sample_indices.size
    n_fg=np.count_nonzero(labels[sample_indices])

    print("-" * 50)
    print(f"采样矩阵形状: {sample_indices.shape}")
    print(f"总采样数量: {total:,}")
    print(f"前景数量: {n_fg:,}")
    print(f"背景数量: {total-n_fg:,}")
    print(f"前景比例: {n_fg/total:.2%}")
    print(f"保存路径: {output_path}")
    print("-" * 50)



# 构建以图片为单位的交叉验证划分
def build_fold(metadata:dict,n_splits:int,seed:int)->list:
    images=metadata["images"]
    n_images=len(images)
    if not 2<=n_splits<=n_images:
        raise ValueError("交叉验证折数异常")

    image_indices=np.arange(n_images)
    rng=np.random.default_rng(seed)

    shuffled=rng.permutation(image_indices)

    groups=np.array_split(shuffled,n_splits)

    folds=[]
    for i,val_indices in enumerate(groups):
        train_indices=np.setdiff1d(image_indices,val_indices)
        folds.append({"fold":i+1,"train_indices":train_indices,"val_indices":val_indices})
    return folds

# 获取某一折的训练像素索引
def get_train_indices(
    sample_indices: np.ndarray,
    fold: dict
) -> np.ndarray:

    train_images = fold["train_indices"]

    # 选取训练图片对应的采样行
    train_samples = sample_indices[train_images]

    # 展平为一维数组
    train_indices = train_samples.reshape(-1)

    return train_indices

#获取验证集图片的元数据
def get_validation_images(metadata:dict,fold:dict)->list:
    images=metadata["images"]
    val_indices=fold["val_indices"]
    val_images=[images[i] for i in val_indices]
    return val_images 



# 加载全部特征表
def load_feature_tables(
    feature_dir: Path,
    metadata: dict
) -> dict:

    tables = {}

    total_pixels = metadata["total_pixels"]

    for name, dim in FEATURE_DIMS.items():

        file_path = feature_dir / f"{name}.npy"

        # 只读内存映射
        table = np.load(
            file_path,
            mmap_mode="r"
        )

        # 检查矩阵维度
        if table.shape != (total_pixels, dim):
            raise ValueError(
                f"{name} 特征表形状错误"
            )

        # 检查数据类型
        if table.dtype != np.float32:
            raise ValueError(
                f"{name} 特征表数据类型错误"
            )

        tables[name] = table

    return tables

#根据实验配置构建特征矩阵
def build_feature_matrix(tables:dict,indices:np.ndarray,feature_name:tuple)->np.ndarray:
    n_samples=indices.size
    total_dim=sum(FEATURE_DIMS[name] for name in feature_name)

    X=np.empty((n_samples,total_dim),dtype=np.float32)

    start=0
    for name in feature_name:
        dim=FEATURE_DIMS[name]
        end=start+dim
        X[:,start:end]=tables[name][indices]
        start=end
    return X


# 构建某一折的训练数据
def build_train_data(
    tables: dict,
    labels: np.ndarray,
    sample_indices: np.ndarray,
    fold: dict,
    experiment: str
) -> tuple[np.ndarray, np.ndarray]:

    train_indices = get_train_indices(
        sample_indices,
        fold
    )
    feature_names = EXPERIMENTS[experiment]

    X_train = build_feature_matrix(
        tables,
        train_indices,
        feature_names
    )

    y_train = labels[train_indices]

    return X_train, y_train

#随机森林------------------------------------------
# 构建随机森林分类器
def build_random_forest() -> RandomForestClassifier:

    model = RandomForestClassifier(
        **RF_PARAMS
    )

    return model

#训练
def train_random_forest(X_train:np.ndarray,y_train:np.ndarray)->tuple[RandomForestClassifier,float]:
    if X_train.shape[0]!=y_train.shape[0]:raise ValueError("特征与标签数量不一致")
    if not np.isfinite(X_train).all():raise ValueError("训练特征存在非法数值")

    model=build_random_forest()
    start_time=time.perf_counter()

    model.fit(X_train,y_train)

    train_time=time.perf_counter()-start_time
    return model,train_time


#预测---------------------------------------------
# 单张图片分批预测
def predict_single_image(
    model: RandomForestClassifier,
    tables: dict,
    row: dict,
    experiment: str,
    batch_size: int = PREDICT_BATCH_SIZE
) -> tuple[np.ndarray, float]:

    # 获取图片信息
    h = row["height"]
    w = row["width"]
    start = row["start"]
    end = row["end"]
    # 图片总像素数量
    n_pixels = end - start
    feature_names = EXPERIMENTS[experiment]
    if batch_size <= 0:
        raise ValueError("批次大小必须大于0")
    if n_pixels != h * w:
        raise ValueError("图片像素数量异常")
    total_dim = sum(
        FEATURE_DIMS[name]
        for name in feature_names
    )

    if model.n_features_in_ != total_dim:
        raise ValueError("模型与预测特征维度不一致")

    predictions = np.empty(
        n_pixels,
        dtype=np.bool_
    )
    # 开始计时
    start_time = time.perf_counter()
    # 分批预测
    for left in range(0, n_pixels, batch_size):

        right = min(
            left + batch_size,
            n_pixels
        )
        indices = np.arange(
            start + left,
            start + right,
            dtype=np.int64
        )
        # 构建当前批次的特征矩阵
        X_batch = build_feature_matrix(
            tables,
            indices,
            feature_names
        )
        # 随机森林预测
        predictions[left:right] = model.predict(
            X_batch
        )
        del X_batch  # 释放当前批次特征矩阵

    #恢复二维图像
    binary_image=predictions.reshape(h,w)
    predict_time=time.perf_counter()-start_time
    return binary_image,predict_time

# 将布尔分类结果转换为黑字白底图像
def binary_to_image(
    binary: np.ndarray
) -> np.ndarray:

    image = np.where(
        binary,
        0,
        255
    ).astype(np.uint8)

    return image

# 获取单张图片的真实标签
def get_image_gt(
    labels: np.ndarray,
    row: dict
) -> np.ndarray:

    start = row["start"]
    end = row["end"]

    h = row["height"]
    w = row["width"]

    gt = labels[start:end].reshape(h, w)

    return gt

# 单张验证图片的预测与评价
def evaluate_single_image(
    model: RandomForestClassifier,
    tables: dict,
    labels: np.ndarray,
    row: dict,
    experiment: str
) -> tuple[np.ndarray, dict]:
    # 随机森林预测
    prediction, predict_time = predict_single_image(
        model,
        tables,
        row,
        experiment
    )
    # 统一后处理
    post_start = time.perf_counter()
    prediction = postprocess(
        prediction,
        **POST_PARAMS
    )
    post_time = time.perf_counter() - post_start
    # 获取真实标签
    gt = get_image_gt(labels, row)
    # 计算评价指标
    metrics = evaluate(prediction, gt)
    metrics["image_id"] = row["id"]
    metrics["predict_time"] = predict_time
    metrics["postprocess_time"] = post_time
    return prediction, metrics

# 执行单折实验
def run_single_fold(
    tables: dict,
    labels: np.ndarray,
    metadata: dict,
    sample_indices: np.ndarray,
    fold: dict,
    experiment: str,
    save_images: bool = False
) -> tuple[list, float,list]:
    print("=" * 60)
    print(
        f"实验组: {experiment} | "
        f"Fold: {fold['fold']}"
    )
    X_train, y_train = build_train_data(
        tables,
        labels,
        sample_indices,
        fold,
        experiment
    )
    print(f"训练矩阵: {X_train.shape}")
    print(f"标签矩阵: {y_train.shape}")
    # 训练随机森林
    model, train_time = train_random_forest(
        X_train,
        y_train
    )

    importance_results=extract_feature_importance(model,experiment,fold["fold"])

    print(f"训练耗时: {train_time:.2f}s")
    del X_train, y_train

    val_images = get_validation_images(
        metadata,
        fold
    )
    results = []
    # 可选的图片输出目录
    if save_images:

        output_dir = (
            OUTPUT_DIR.parent
            / "random_forest"
            / experiment
            / f"fold_{fold['fold']}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )
    for row in val_images:

        prediction, metrics = evaluate_single_image(
            model,
            tables,
            labels,
            row,
            experiment
        )

        # 添加实验信息
        metrics["experiment"] = experiment
        metrics["fold"] = fold["fold"]

        results.append(metrics)

        # 输出评价结果
        print(
            f"图片 {row['id']:2d} | "
            f"FM: {metrics['f_measure']:.4f} | "
            f"PSNR: {metrics['psnr']:.4f} | "
            f"DRD: {metrics['drd']:.4f} | "
            f"预测耗时: {metrics['predict_time']:.2f}s"
        )

        # 保存预测图片
        if save_images:

            image = binary_to_image(prediction)

            output_path = (
                output_dir / f"{row['id']}.png"
            )

            if not cv2.imwrite(str(output_path), image):
                raise IOError(
                    f"图片保存失败: {output_path}"
                )  

    # 计算各图片评价指标的算术平均值
    mean_fm = np.mean([
        r["f_measure"] for r in results
    ])
    mean_psnr = np.mean([
        r["psnr"] for r in results
    ])
    mean_drd = np.mean([
        r["drd"] for r in results
    ])
    print("-" * 60)
    print(f"平均 FM:   {mean_fm:.4f}")
    print(f"平均 PSNR: {mean_psnr:.4f}")
    print(f"平均 DRD:  {mean_drd:.4f}")
    print("-" * 60)
    return results,train_time,importance_results

# 构建特征名称
def build_feature_names() -> dict:
    names = {}
    # 1. 统计特征，19维
    names["statistics"] = (
        ["gray"]
        + [f"mean_{w}" for w in WINDOWS]
        + [f"std_{w}" for w in WINDOWS]
        + [f"diff_{w}" for w in WINDOWS]
        + [f"zscore_{w}" for w in WINDOWS]
        + [f"range_{w}" for w in WINDOWS]
        + [f"normalized_{w}" for w in WINDOWS]
    )
    # 2. 相对暗度，6维
    names["relative_darkness"] = [
        f"rd_{w}_{delta}"
        for w in WINDOWS
        for delta in DELTAS
    ]
    # 3. 梯度特征，10维
    names["gradient"] = (
        [
            "abs_gx",
            "abs_gy",
            "gradient_magnitude",
            "laplacian"
        ]
        + [f"gradient_mean_{w}" for w in WINDOWS]
        + [f"gradient_std_{w}" for w in WINDOWS]
    )
    # 4. Gabor特征，12维
    names["gabor"] = [
        f"gabor_{angle}_{wavelength}"
        for angle in GABOR_ANGLES
        for wavelength in GABOR_WAVELENGTHS
    ]
    # 5. 结构张量，6维
    names["structure_tensor"] = (
        [f"tensor_energy_{w}" for w in WINDOWS]
        + [f"tensor_coherence_{w}" for w in WINDOWS]
    )
     # 检查特征名称数量
    for group, dim in FEATURE_DIMS.items():

        if len(names[group]) != dim:
            raise ValueError(
                f"{group} 特征名称数量错误"
            )
    return names

#提取特征重要性
def extract_feature_importance(
        model:RandomForestClassifier,
        experiment:str,
        fold_id:int
)->list:
    feature_names=build_feature_names()
    groups=EXPERIMENTS[experiment]
    importances=model.feature_importances_

    total_dim=sum(FEATURE_DIMS[group]
                  for group in groups
            )
    if len(importances)!=total_dim:
        raise ValueError("特征重要性维度异常")

    results=[]
    index=0
    for group in groups:
        for name in feature_names[group]:
            results.append({"experiment":experiment,"fold":fold_id,"feature_group":group,"feature_index":index,"feature_name":name,"importance":float(importances[index])})
            index+=1
    return results





    