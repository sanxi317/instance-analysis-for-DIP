import csv
import json
import time
import joblib
import numpy as np
from .features import OUTPUT_DIR
from .model import (
    train_final_model,
    evaluate_final_model,
    RESULT_DIR as RF6_RESULT_DIR
)
from .main import save_csv
from .train import (
    FEATURE_DIR,
    FG_SAMPLES,
    BG_SAMPLES,
    SAMPLES_PER_IMAGE,
    RANDOM_SEED,
    RF_PARAMS,
    POST_PARAMS,
    EXPERIMENTS
)
#实验参数配置
EXPERIMENT_NAMES = ("RF-3", "RF-4", "RF-5")
TEST_TRACK = "B"
RESULT_DIR = OUTPUT_DIR.parent / "papyrus_ablation"
REFERENCE_PATH = RF6_RESULT_DIR / "per_image.csv"

def run_single_experiment(experiment: str) -> list:
    print("-" * 70)
    print(f"开始莎草纸专项实验: {experiment}")
    print("-" * 70)
    # 创建当前实验的保存目录
    experiment_dir = RESULT_DIR / experiment
    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    model, training_info = train_final_model(experiment)
    # 保存模型
    joblib.dump(
        model,
        experiment_dir / "model.joblib"
    )
    # 保存训练参数
    with open(
        experiment_dir / "settings.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            training_info,
            f,
            ensure_ascii=False,
            indent=4
        )
    # 对莎草纸进行预测与评价
    results = evaluate_final_model(
        model,
        training_info,
        track=TEST_TRACK,
        result_dir=experiment_dir
    )
    # 检查测试图片数量及编号
    if (
        len(results) != 10
        or {int(row["image_id"]) for row in results}
        != set(range(11, 21))
    ):
        raise ValueError("莎草纸测试集异常")
    # 保存逐图结果
    save_csv(
        experiment_dir / "per_image.csv",
        results
    )
    return results

#检查实验配置一致性
def check_reference_settings() -> None:
    with open(
        RF6_RESULT_DIR / "settings.json",
        encoding="utf-8"
    ) as f:
        settings = json.load(f)
    with open(
        FEATURE_DIR / "metadata.json",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)
    expected = {
        "experiment": "RF-6",
        "train_year": 2017,
        "train_images": [
            row["id"] for row in metadata["images"]
        ],
        "train_samples": 20 * SAMPLES_PER_IMAGE,
        "foreground_samples": FG_SAMPLES,
        "background_samples": BG_SAMPLES,
        "samples_per_image": SAMPLES_PER_IMAGE,
        "random_seed": RANDOM_SEED,
        "feature_groups": list(EXPERIMENTS["RF-6"]),
        "feature_parameters": metadata["parameters"],
        "random_forest": RF_PARAMS,
        "postprocess": POST_PARAMS
    }
    for key, value in expected.items():

        if settings.get(key) != value:
            raise ValueError(
                f"RF-6 实验配置不一致: {key}"
            )

    print("RF-6 实验配置检查通过")
#读取RF-6的逐图结果
def load_rf6_results() -> list:
    check_reference_settings()
    results = []
    int_fields = (
        "image_id", "year",
        "tp", "fp", "tn", "fn"
    )
    float_fields = (
        "f_measure", "psnr", "drd",
        "precision", "recall",
        "predict_time", "postprocess_time"
    )
    with open(
        REFERENCE_PATH,
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["track"] != TEST_TRACK:
                continue
            if row["method"] != "RF-6":
                raise ValueError("参考实验名称错误")
            for key in int_fields:
                row[key] = int(row[key])
            for key in float_fields:
                row[key] = float(row[key])
            results.append(row)
    if (
        len(results) != 10
        or {row["image_id"] for row in results}
        != set(range(11, 21))
    ):
        raise ValueError("RF-6 参考结果异常")

    return results


#计算误检率与漏检率
def add_error_rates(results: list) -> None:
    for row in results:
        tp = row["tp"]
        fp = row["fp"]
        tn = row["tn"]
        fn = row["fn"]
        if fp + tn == 0 or fn + tp == 0:
            raise ValueError("图像前景或背景为空")
        row["fpr"] = fp / (fp + tn)
        row["fnr"] = fn / (fn + tp)

def summarize_results(results: list) -> list:
    summary = []
    metric_names = (
        "f_measure",
        "psnr",
        "drd",
        "precision",
        "recall",
        "fpr",
        "fnr"
    )
    for experiment in (
        "RF-3",
        "RF-4",
        "RF-5",
        "RF-6"
    ):
        group = [
            row for row in results
            if row["method"] == experiment
        ]
        if len(group) != 10:
            raise ValueError(
                f"{experiment} 的测试结果数量异常"
            )
        record = {
            "year": 2019,
            "track": TEST_TRACK,
            "method": experiment,
            "count": len(group)
        }
        for metric in metric_names:
            values = [row[metric] for row in group]
            record[metric] = float(np.mean(values))
        summary.append(record)

    return summary


def main() -> None:
    start_time = time.perf_counter()
    # 读取并校验已有 RF-6 结果
    reference_results = load_rf6_results()
    RESULT_DIR.mkdir(parents=True,exist_ok=True)
    all_results = []
    # 依次执行 RF-3、RF-4、RF-5
    for experiment in EXPERIMENT_NAMES:
        results = run_single_experiment(experiment)
        all_results.extend(results)
    all_results.extend(reference_results)
    if len(all_results) != 40:
        raise ValueError("实验结果总数异常")
    # 补充误检率与漏检率
    add_error_rates(all_results)
    # 汇总四组实验
    summary = summarize_results(all_results)
    # 保存逐图结果
    save_csv(
        RESULT_DIR / "per_image.csv",
        all_results
    )
    # 保存汇总结果
    save_csv(RESULT_DIR / "summary.csv",summary)
    # 打印评价结果
    for row in summary:
        print(row)
    total_time = time.perf_counter() - start_time

    print(f"全部实验耗时: {total_time:.2f}s")

if __name__=="__main__":
    main()