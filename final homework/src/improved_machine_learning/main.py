import numpy as np
import csv
import json
import time
import sklearn
import platform
from pathlib import Path
from collections import defaultdict
from .features import (OUTPUT_DIR,FEATURE_DIMS)
from .train import (POST_PARAMS,)
from .train import (
    YEAR,
    FEATURE_DIR,
    FG_SAMPLES,        
    BG_SAMPLES,        
    SAMPLES_PER_IMAGE,
    RANDOM_SEED,
    N_SPLITS,
    RF_PARAMS,
    EXPERIMENTS,
    PREDICT_BATCH_SIZE,
    load_metadata_labels,
    load_feature_tables,
    validate_samples,
    build_fold,
    run_single_fold
)


# 实验结果根目录
RESULT_DIR = OUTPUT_DIR.parent / "random_forest"
# 每张图片的评价结果
PER_IMAGE_PATH = RESULT_DIR / "per_image.csv"
# 每折实验结果
PER_FOLD_PATH = RESULT_DIR / "per_fold.csv"
# 消融实验汇总
SUMMARY_PATH = RESULT_DIR / "summary.csv"
# 特征重要性
IMPORTANCE_PATH = RESULT_DIR / "feature_importance.csv"
# 特征重要性汇总
IMPORTANCE_SUMMARY_PATH = RESULT_DIR / "importance_summary.csv"
# 实验参数
SETTINGS_PATH = RESULT_DIR / "settings.json"

#保存csv文件
def save_csv(file_path:Path,records:list)->None:
    if not records:raise ValueError(f"没有可保存的数据：{file_path}")
    file_path.parent.mkdir(parents=True,exist_ok=True)
    fieldnames=list(records[0].keys())

    with open(file_path,"w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"已保存：{file_path}")

# 统计单折实验结果
def summarize_fold(
    results: list,
    train_time: float
) -> dict:
    if not results:
        raise ValueError("单折实验结果为空")
    # 获取实验名称和折编号
    experiment = results[0]["experiment"]
    fold_id = results[0]["fold"]
    # 提取各项评价指标
    fm = [row["f_measure"] for row in results]
    psnr = [row["psnr"] for row in results]
    drd = [row["drd"] for row in results]
    predict_times = [row["predict_time"] for row in results]
    # 汇总当前折
    summary = {
        "experiment": experiment,
        "fold": fold_id,
        "n_images": len(results),

        "mean_fm": float(np.mean(fm)),
        "mean_psnr": float(np.mean(psnr)),
        "mean_drd": float(np.mean(drd)),

        "train_time": float(train_time),

        "predict_time": float(
            np.sum(predict_times)
        ),

        "mean_predict_time": float(
            np.mean(predict_times)
        )
    }
    return summary

# 汇总某一组消融实验的五折结果
def summarize_experiment(
    experiment: str,
    fold_results: list
) -> dict:
    if len(fold_results) != N_SPLITS:
        raise ValueError(
            f"{experiment} 交叉验证折数异常"
        )
    # 获取五折的评价指标
    fm = [row["mean_fm"] for row in fold_results]
    psnr = [row["mean_psnr"] for row in fold_results]
    drd = [row["mean_drd"] for row in fold_results]
    train_times = [row["train_time"] for row in fold_results]
    predict_times = [row["predict_time"] for row in fold_results]
    # 当前实验的特征维度
    feature_dim = sum(
        FEATURE_DIMS[name]
        for name in EXPERIMENTS[experiment]
    )
    # 五折统计结果
    summary = {
        "experiment": experiment,
        "feature_dim": feature_dim,

        "fm_mean": float(np.mean(fm)),
        "fm_std": float(np.std(fm, ddof=1)),

        "psnr_mean": float(np.mean(psnr)),
        "psnr_std": float(np.std(psnr, ddof=1)),

        "drd_mean": float(np.mean(drd)),
        "drd_std": float(np.std(drd, ddof=1)),

        "mean_train_time": float(
            np.mean(train_times)
        ),

        "total_train_time": float(
            np.sum(train_times)
        ),

        "total_predict_time": float(
            np.sum(predict_times)
        )
    }
    return summary

#汇总特征重要性
def summarize_importance(importance_results:list)->list:
    grouped=defaultdict(list)
    for row in importance_results:
        key=(row["experiment"],row["feature_group"],row["feature_index"],row["feature_name"])
        grouped[key].append(row["importance"])

    summary=[]
    for key,values in grouped.items():
        experiment,group,index,name=key
        if len(values)!=N_SPLITS:
            raise ValueError(f"{experiment}{name}特征重要性记录不完整")
        summary.append({"experiment": experiment,"feature_group": group,"feature_index": index,"feature_name": name,"importance_mean": float(np.mean(values)),"importance_std": float(np.std(values, ddof=1))})

    # 先按照实验组排序，再按照特征重要性降序排列
    summary.sort(
        key=lambda row: (
            row["experiment"],
            -row["importance_mean"]
        )
    )

    return summary


# 保存实验配置
def save_settings(metadata: dict,folds: list) -> None:
    images = metadata["images"]
    fold_info = []
    for fold in folds:
        train_ids = [
            images[i]["id"]
            for i in fold["train_indices"]
        ]
        val_ids = [
            images[i]["id"]
            for i in fold["val_indices"]
        ]
        fold_info.append({
            "fold": fold["fold"],
            "train_images": train_ids,
            "validation_images": val_ids
        })
    settings = {
        # 数据集
        "dataset": f"DIBCO{YEAR}",
        "total_images": metadata["total_images"],
        "total_pixels": metadata["total_pixels"],
        # 随机森林参数
        "random_forest": RF_PARAMS,
        # 采样参数
        "sampling": {
        "method": "fixed_stratified",
        "foreground_samples": FG_SAMPLES,
        "background_samples": BG_SAMPLES,
        "samples_per_image": SAMPLES_PER_IMAGE,
        "foreground_ratio": (
            FG_SAMPLES / SAMPLES_PER_IMAGE
        ),

    "replace": False,

    "random_seed": RANDOM_SEED
},
        # 特征提取参数
        "feature_parameters": metadata["parameters"],
        "feature_dims": FEATURE_DIMS,
        # 消融实验
        "experiments": EXPERIMENTS,
        # 交叉验证
        "cross_validation": {
            "n_splits": N_SPLITS,
            "split_unit": "image",
            "folds": fold_info
        },
        # 预测参数
        "predict_batch_size": PREDICT_BATCH_SIZE,
        # 软件环境
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__
        },
        "postprocess": POST_PARAMS
    }
    SETTINGS_PATH.parent.mkdir(parents=True,exist_ok=True)
    with open(SETTINGS_PATH,"w",encoding="utf-8") as f:
        json.dump(
            settings,
            f,
            ensure_ascii=False,
            indent=4
        )
    print(f"实验配置已保存: {SETTINGS_PATH}")


# 执行全部消融实验
def run_all_experiments(save_images: bool = True) -> None:
    start_time = time.perf_counter()
    # 创建结果目录
    RESULT_DIR.mkdir(parents=True,exist_ok=True)
    # 加载元数据和标签
    metadata, labels = load_metadata_labels(FEATURE_DIR)
    # 加载特征表
    tables = load_feature_tables(FEATURE_DIR,metadata)
    sample_indices = np.load(FEATURE_DIR / "sample_indices.npy",mmap_mode="r")
    validate_samples(
        sample_indices,
        metadata,
        labels,
        SAMPLES_PER_IMAGE
    )
    # 构建五折划分
    folds = build_fold(metadata,N_SPLITS,RANDOM_SEED)
    save_settings(metadata, folds)
    # 所有逐图结果
    all_image_results = []
    # 所有逐折结果
    all_fold_results = []
    # 所有实验汇总
    all_summary_results = []
    # 全部特征重要性
    all_importance_results = []
    # 总训练次数
    total_runs = len(EXPERIMENTS) * len(folds)
    completed_runs = 0
       
    # 遍历六组消融实验
    for experiment in EXPERIMENTS:
        print("=" * 70)
        print(f"开始实验: {experiment}")
        print("=" * 70)
        experiment_folds = []
        # 遍历五折
        for fold in folds:
            results, train_time, importance = (
                run_single_fold(
                    tables,
                    labels,
                    metadata,
                    sample_indices,
                    fold,
                    experiment,
                    save_images=save_images
                )
            )
            # 当前折统计
            fold_summary = summarize_fold(
                results,
                train_time
            )
            # 保存当前实验组统计
            experiment_folds.append(
                fold_summary
            )
            # 保存全部结果
            all_image_results.extend(results)

            all_fold_results.append(
                fold_summary
            )
            all_importance_results.extend(
                importance
            )
            # 每完成一折就保存一次
            save_csv(PER_IMAGE_PATH,all_image_results)
            save_csv(PER_FOLD_PATH,all_fold_results)
            save_csv(IMPORTANCE_PATH,all_importance_results)
            # 更新进度
            completed_runs += 1
            elapsed = (time.perf_counter() - start_time)
            avg_time = elapsed / completed_runs
            remaining = (total_runs - completed_runs) * avg_time
            print("-" * 60)
            print(f"总进度: "f"{completed_runs}/{total_runs}")
            print(f"累计运行时间: "f"{elapsed / 60:.2f} min")
            print(f"预计剩余时间: "f"{remaining / 60:.2f} min")
            print("-" * 60)
                # 当前实验五折汇总
        experiment_summary = summarize_experiment(experiment,experiment_folds)
        all_summary_results.append(experiment_summary)
        # 保存实验汇总
        save_csv(SUMMARY_PATH,all_summary_results)
        print("-" * 60)
        print(f"{experiment} 五折实验完成")
        print(
            f"FM: "
            f"{experiment_summary['fm_mean']:.4f}"
            f" ± "
            f"{experiment_summary['fm_std']:.4f}"
        )
        print(
            f"PSNR: "
            f"{experiment_summary['psnr_mean']:.4f}"
            f" ± "
            f"{experiment_summary['psnr_std']:.4f}"
        )
        print(
            f"DRD: "
            f"{experiment_summary['drd_mean']:.4f}"
            f" ± "
            f"{experiment_summary['drd_std']:.4f}"
        )

            # 汇总所有特征重要性
    importance_summary = summarize_importance(
        all_importance_results
    )

    save_csv(
        IMPORTANCE_SUMMARY_PATH,
        importance_summary
    )
    # 统计总运行时间
    total_time = (time.perf_counter() - start_time)
    print("-" * 70)
    print("全部消融实验完成")
    print(f"总训练次数: {completed_runs}")
    print(f"逐图记录: {len(all_image_results)}")
    print(f"逐折记录: {len(all_fold_results)}")
    print(f"总运行时间: {total_time / 60:.2f} min")
    print("-" * 70)

def main()->None:
    run_all_experiments(save_images=True)

if __name__=="__main__":
    main()