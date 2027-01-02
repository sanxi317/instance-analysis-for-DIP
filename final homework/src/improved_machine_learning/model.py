import numpy as np
import cv2
import json
import time
import joblib
from sklearn.ensemble import RandomForestClassifier
from .features import OUTPUT_DIR
from .train import (
    FEATURE_DIR,
    FG_SAMPLES,
    BG_SAMPLES,
    SAMPLES_PER_IMAGE,
    RANDOM_SEED,
    EXPERIMENTS,
    RF_PARAMS,
    POST_PARAMS,
    load_metadata_labels,
    load_feature_tables,
    validate_samples,
    build_feature_matrix,
    train_random_forest,
    evaluate_single_image,
    binary_to_image,
    get_image_gt
)
from .main import save_csv
from src.common.metrics import confusion_matrix

#参数配置
FINAL_EXPERIMENT = "RF-6"
# 训练集特征目录
TRAIN_FEATURE_DIR = FEATURE_DIR
# 测试集特征目录
TEST_FEATURE_DIR = OUTPUT_DIR / "DIBCO2019"
# 最终实验输出目录
RESULT_DIR = OUTPUT_DIR.parent / "random_forest_final"
# 模型保存位置
MODEL_PATH = RESULT_DIR / "rf6.joblib"


#最终的训练模型
def train_final_model(experiment: str = FINAL_EXPERIMENT)->tuple[RandomForestClassifier,dict]:
    metadata,labels=load_metadata_labels(TRAIN_FEATURE_DIR)
    if len(metadata["images"])!=20: raise ValueError("训练图片数量异常")

    tables=load_feature_tables(TRAIN_FEATURE_DIR,metadata)
    sample_indices=np.load(TRAIN_FEATURE_DIR/"sample_indices.npy",mmap_mode="r")
    validate_samples(sample_indices,metadata,labels,SAMPLES_PER_IMAGE)
    train_indices=sample_indices.reshape(-1)
    X_train=build_feature_matrix(tables,train_indices,EXPERIMENTS[experiment])
    y_train=labels[train_indices]
    print(f"训练特征矩阵: {X_train.shape}")
    print(f"训练标签矩阵: {y_train.shape}")
    # 训练最终随机森林
    model, train_time = train_random_forest(
        X_train,
        y_train
    )
    training_info = {
        "experiment": experiment,
        "train_year": 2017,
        "train_images": [
            row["id"] for row in metadata["images"]
        ],
        "train_samples": int(train_indices.size),
        "foreground_samples": FG_SAMPLES,
        "background_samples": BG_SAMPLES,
        "samples_per_image": SAMPLES_PER_IMAGE,
        "random_seed": RANDOM_SEED,
        "feature_groups": EXPERIMENTS[experiment],
        "feature_parameters": metadata["parameters"],
        "random_forest": RF_PARAMS,
        "postprocess": POST_PARAMS,
        "train_time": train_time
    }
    return model,training_info

def evaluate_final_model(model:RandomForestClassifier,training_info:dict,track: str | None = None,result_dir=RESULT_DIR)->list:
    metadata,labels=load_metadata_labels(TEST_FEATURE_DIR)
    if metadata["parameters"] != training_info["feature_parameters"]:raise ValueError("训练与测试特征参数不一致")
    tables = load_feature_tables(TEST_FEATURE_DIR, metadata)
    experiment = training_info["experiment"]
    results = []
    for row in metadata["images"]:
        # 筛选需要测试的图像
        if track is not None and row["track"] != track:
            continue

        prediction, metrics = evaluate_single_image(
            model,
            tables,
            labels,
            row,
            experiment
        )       
        # 获取GT
        gt = get_image_gt(labels, row)

        tp, fp, tn, fn = confusion_matrix(
            prediction,
            gt
        )
        # 计算Precision和Recall
        precision = (tp / (tp + fp) if tp + fp > 0 else 0.0)
        recall = (tp / (tp + fn) if tp + fn > 0 else 0.0)
        metrics["tp"] = tp
        metrics["fp"] = fp
        metrics["tn"] = tn
        metrics["fn"] = fn
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["year"] = 2019
        metrics["track"] = row["track"]
        metrics["method"] = experiment

        #保存
        results.append(metrics)
        output_dir = (
    result_dir / "predictions" / f"track_{row['track']}")
        output_dir.mkdir(parents=True,exist_ok=True)
        output_path = output_dir / f"{row['id']}.png"
        image = binary_to_image(prediction)
        if not cv2.imwrite(str(output_path), image):
            raise IOError(f"图片保存失败: {output_path}")
    return results

# 汇总独立测试结果
def summarize_test_results(results: list) -> list:
    summary = []
    for track in ("all", "A", "B"):
        if track == "all":
            group = results
        else:
            group = [
                row for row in results
                if row["track"] == track
            ]
        if not group:
            raise ValueError(f"Track {track} 无结果")

        summary.append({
            "year": 2019,
            "track": track,
            "method": FINAL_EXPERIMENT,
            "count": len(group),
            "f_measure": float(np.mean([row["f_measure"] for row in group])),
            "psnr": float(np.mean([row["psnr"] for row in group])),
            "drd": float(np.mean([row["drd"] for row in group])),
            "precision": float(np.mean([row["precision"] for row in group])),
            "recall": float(np.mean([row["recall"] for row in group])),
            "total_predict_time": float(np.sum([row["predict_time"] for row in group])),
            "total_postprocess_time": float(np.sum([ row["postprocess_time"] for row in group]))
        })

    return summary

def main()->None:
    start_time=time.perf_counter()
    RESULT_DIR.mkdir(parents=True,exist_ok=True)
    model,training_info=train_final_model()
    joblib.dump(model,MODEL_PATH)
    with open(RESULT_DIR/"settings.json","w",encoding="utf-8")as f:
        json.dump(
            training_info,
            f,
            ensure_ascii=False,
            indent=4
        )

    results = evaluate_final_model(model,training_info)
    summary=summarize_test_results(results)
    save_csv(RESULT_DIR/"per_image.csv",results)
    save_csv(RESULT_DIR/"summary.csv",summary)

    for row in summary:print(row)
    total_time = time.perf_counter() - start_time
    print(f"全部耗时: {total_time:.2f}s")

if __name__=="__main__":
    main()