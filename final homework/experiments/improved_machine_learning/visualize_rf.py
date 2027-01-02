from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image
from matplotlib.colors import ListedColormap
from src.common.dataset import read_pairs, load_pair
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_DIR / "results"
RF_DIR = RESULT_DIR / "random_forest"
FINAL_DIR = RESULT_DIR / "random_forest_final"
PAPYRUS_DIR = RESULT_DIR / "papyrus_ablation"
TRADITIONAL_DIR = RESULT_DIR / "improved"
OUTPUT_DIR = RF_DIR / "figures"

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300
})

COLORS = {
    "normal": "#738BA4",
    "highlight": "#19856A"
}
FEATURE_COLORS = {
    "statistics": "#668DB7",
    "relative_darkness": "#287E83",
    "gradient": "#AA8C55",
    "gabor": "#AC7373",
    "structure_tensor": "#947FB1"
}
METHOD_COLORS = {
    "otsu": "#8996A5",
    "sauvola": "#527BA7",
    "improved": "#19856A",
    "RF-6": "#C67C48"
}

METHOD_LABELS = {
    "otsu": "Otsu",
    "sauvola": "Sauvola",
    "improved": "BG + Otsu",
    "RF-6": "RF-6"
}
FEATURE_GROUPS = list(FEATURE_COLORS.keys())

#绘制六组消融实验对比图
def plot_cv_ablation():
    data = pd.read_csv(
        RF_DIR / "summary.csv",
        encoding="utf-8-sig"
    )
    experiments = [
        "RF-1", "RF-2", "RF-3",
        "RF-4", "RF-5", "RF-6"
    ]
    data = (
        data.set_index("experiment")
        .loc[experiments]
        .reset_index()
    )
    x = np.arange(len(experiments))
    labels = [
        f"{name}\n({dim}D)"
        for name, dim in zip(
            experiments,
            data["feature_dim"]
        )
    ]
    metrics = [
        ("fm", "F-measure (%)", 100),
        ("psnr", "PSNR (dB)", 1),
        ("drd", "DRD", 1)
    ]
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.8),
        constrained_layout=True
    )
    for ax, (metric, ylabel, scale) in zip(
        axes, metrics
    ):
        means = data[f"{metric}_mean"].to_numpy() * scale
        stds = data[f"{metric}_std"].to_numpy() * scale
        for i, (value, std) in enumerate(
            zip(means, stds)
        ):
            color = (
                COLORS["highlight"]
                if experiments[i] == "RF-6"
                else COLORS["normal"]
            )
            ax.errorbar(
                x[i],
                value,
                yerr=std,
                fmt="o",
                color=color,
                markersize=7,
                capsize=4,
                elinewidth=1.5
            )
            ax.annotate(
                f"{value:.2f}",
                (x[i], value + std),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.2)
        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25
        )
        ax.set_axisbelow(True)
    fig.suptitle(
        "DIBCO 2017: Five-fold Feature Ablation",
        fontsize=16,
        fontweight="bold"
    )
    fig.savefig(
        OUTPUT_DIR / "01_cv_ablation.png",
        bbox_inches="tight"
    )
    plt.close(fig)

#绘制五类特征重要排名
def plot_feature_importance():
    data = pd.read_csv(
        RF_DIR / "importance_summary.csv",
        encoding="utf-8-sig"
    )
    data = data[
        data["experiment"] == "RF-6"
    ].copy()
    if len(data) != 53:
        raise ValueError("RF-6 特征数量异常")
    # 因为横向柱状图由下至上排列，
    # 所以这里按照重要性升序排列
    data = data.sort_values("importance_mean")
    colors = [
        FEATURE_COLORS[group]
        for group in data["feature_group"]
    ]
    fig, ax = plt.subplots(
        figsize=(11, 15),
        constrained_layout=True
    )
    ax.barh(
        data["feature_name"],
        data["importance_mean"] * 100,
        xerr=data["importance_std"] * 100,
        color=colors,
        capsize=2,
        error_kw={
            "elinewidth": 0.8
        }
    )
    ax.set_xlabel("Mean MDI Importance (%)")
    ax.set_title(
        "RF-6: Feature Importance Ranking",
        fontsize=16,
        fontweight="bold"
    )
    ax.tick_params(
        axis="y",
        labelsize=9
    )
    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25
    )
    ax.set_axisbelow(True)
    handles = [
        Patch(
            color=FEATURE_COLORS[group],
            label=group.replace("_", " ").title()
        )
        for group in FEATURE_GROUPS
    ]
    ax.legend(
        handles=handles,
        loc="lower right"
    )
    fig.savefig(
        OUTPUT_DIR / "02a_feature_importance.png",
        bbox_inches="tight"
    )
    plt.close(fig)

#绘制五类特征重要性对比
def plot_group_importance():

    data = pd.read_csv(
        RF_DIR / "feature_importance.csv",
        encoding="utf-8-sig"
    )

    data = data[
        data["experiment"] == "RF-6"
    ].copy()
    # 每一折分别统计各特征组
    per_fold = (
        data.groupby(
            ["fold", "feature_group"]
        )["importance"]
        .agg(
            total="sum",
            average="mean"
        )
        .reset_index()
    )
    # 五折汇总
    summary = (
        per_fold.groupby("feature_group")
        .agg(
            total_mean=("total", "mean"),
            total_std=("total", "std"),
            average_mean=("average", "mean"),
            average_std=("average", "std")
        )
        .reindex(FEATURE_GROUPS)
    )
    labels = [
        group.replace("_", " ").title()
        for group in FEATURE_GROUPS
    ]
    colors = [
        FEATURE_COLORS[group]
        for group in FEATURE_GROUPS
    ]
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        constrained_layout=True
    )
    metrics = [
        ("total", "Total Importance (%)"),
        ("average", "Mean Importance per Feature (%)")
    ]
    for ax, (metric, xlabel) in zip(
        axes, metrics
    ):
        means = summary[f"{metric}_mean"] * 100
        stds = summary[f"{metric}_std"] * 100
        bars = ax.barh(
            labels,
            means,
            xerr=stds,
            color=colors,
            capsize=4
        )
        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=5
        )
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
        ax.margins(x=0.2)
        ax.grid(
            axis="x",
            alpha=0.25,
            linestyle="--"
        )
        ax.set_axisbelow(True)
    fig.suptitle(
        "RF-6: Feature Group Importance",
        fontsize=16,
        fontweight="bold"
    )
    fig.savefig(
        OUTPUT_DIR / "02b_group_importance.png",
        bbox_inches="tight"
    )
    plt.close(fig)


#四种算法的评价结果
def load_comparison_results():
    # 三种传统算法
    traditional = pd.read_csv(
        TRADITIONAL_DIR / "summary.csv"
    )
    # RF-6 的2019年结果
    rf_final = pd.read_csv(
        FINAL_DIR / "summary.csv"
    )
    # RF-6 的2017年五折结果
    rf_cv = pd.read_csv(
        RF_DIR / "summary.csv"
    )
    rf6 = rf_cv.loc[
        rf_cv["experiment"] == "RF-6"
    ].iloc[0]
    rf_2017 = pd.DataFrame([{
        "year": 2017,
        "track": "all",
        "method": "RF-6",
        "count": 20,
        "f_measure": rf6["fm_mean"],
        "psnr": rf6["psnr_mean"],
        "drd": rf6["drd_mean"]
    }])
    columns = [
        "year",
        "track",
        "method",
        "count",
        "f_measure",
        "psnr",
        "drd"
    ]
    data = pd.concat(
        [
            traditional[columns],
            rf_2017[columns],
            rf_final[columns]
        ],
        ignore_index=True
    )
    return data

def plot_method_comparison(
    data,
    groups,
    title,
    filename,
    note=""
):
    methods = list(METHOD_COLORS.keys())
    metrics = [
        ("f_measure", "F-measure (%)", 100),
        ("psnr", "PSNR (dB)", 1),
        ("drd", "DRD", 1)
    ]
    indexed = data.set_index(
        ["year", "track", "method"]
    )
    x = np.arange(len(groups))
    width = 0.19
    labels = [
        label for year, track, label in groups
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5.4)
    )
    for ax, (metric, ylabel, scale) in zip(
        axes, metrics
    ):
        for j, method in enumerate(methods):

            values = [
                indexed.loc[
                    (year, track, method),
                    metric
                ] * scale
                for year, track, label in groups
            ]

            offset = (
                j - (len(methods) - 1) / 2
            ) * width

            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method]
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                fontsize=8,
                padding=3
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.15)
        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25
        )
        ax.set_axisbelow(True)
    handles, legend_labels = (
        axes[0].get_legend_handles_labels()
    )
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.025)
    )
    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold"
    )
    if note:
        fig.text(
            0.5,
            0.86,
            note,
            ha="center",
            fontsize=10,
            color="#555555"
        )
    fig.subplots_adjust(
        top=0.79,
        bottom=0.19,
        wspace=0.30
    )
    fig.savefig(
        OUTPUT_DIR / filename,
        bbox_inches="tight"
    )
    plt.close(fig)

#跨年泛化对比
def plot_cross_year():
    data = load_comparison_results()
    groups = [
        (2017, "all", "DIBCO 2017"),
        (2019, "all", "DIBCO 2019")
    ]
    plot_method_comparison(
        data,
        groups,
        title="Cross-year Generalization",
        filename="03a_cross_year.png",
        note=(
            "2017: RF-6 uses five-fold validation; "
            "traditional methods are evaluated on tuning data."
        )
    )

#Track A与Track B对比
def plot_track_comparison():
    data = load_comparison_results()
    groups = [
        (2019, "A", "Track A"),
        (2019, "B", "Track B")
    ]
    plot_method_comparison(
        data,
        groups,
        title="DIBCO 2019: Track A vs Track B",
        filename="03b_track_comparison.png"
    )

#绘制莎草纸专项消融
def plot_papyrus_ablation():
    data = pd.read_csv(
        PAPYRUS_DIR / "per_image.csv"
    )
    methods = ["RF-3", "RF-4", "RF-5", "RF-6"]
    data = data[
        (data["track"] == "B") &
        (data["method"].isin(methods))
    ]
    metrics = [
        ("f_measure", "FM"),
        ("fpr", "FPR"),
        ("fnr", "FNR")
    ]
    labels = [
        "RF-4\n+Gabor",
        "RF-5\n+Tensor",
        "RF-6\n+Both"
    ]
    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5),
        constrained_layout=True
    )
    for ax, (metric, ylabel) in zip(
        axes, metrics
    ):
        # 将逐图结果转换为配对数据表
        paired = data.pivot(
            index="image_id",
            columns="method",
            values=metric
        ).reindex(
            index=range(11, 21),
            columns=methods
        )
        if paired.isna().any().any():
            raise ValueError("莎草纸实验结果不完整")
        # 绘制零变化参考线
        ax.axhline(
            0,
            color="#555555",
            linestyle="--",
            linewidth=1
        )
        for i, method in enumerate(methods[1:]):
            # 每张图片相对于 RF-3 的指标变化
            delta = (
                paired[method] - paired["RF-3"]
            ).to_numpy() * 100
            mean_delta = np.mean(delta)
            # 水平错开散点，避免重叠
            jitter = np.linspace(
                -0.15, 0.15, len(delta)
            )
            # 绘制10张图片的指标变化
            ax.scatter(
                i + jitter,
                delta,
                color=COLORS["normal"],
                s=30,
                alpha=0.6,
                label="Individual images"
                if i == 0 else "_nolegend_"
            )
            # 绘制平均变化
            ax.scatter(
                i,
                mean_delta,
                color=COLORS["highlight"],
                marker="D",
                s=65,
                zorder=3,
                label="Mean change"
                if i == 0 else "_nolegend_"
            )
            ax.annotate(
                f"{mean_delta:+.2f}",
                (i, mean_delta),
                xytext=(10, 5),
                textcoords="offset points",
                fontsize=10
            )
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_ylabel(
            f"Change in {ylabel} (pp)"
        )
        direction = (
            "Higher is better"
            if metric == "f_measure"
            else "Lower is better"
        )
        ax.set_title(
            f"{ylabel}: {direction}"
        )
        ax.margins(x=0.25, y=0.15)
        ax.grid(
            axis="y",
            alpha=0.25
        )
        ax.set_axisbelow(True)
    axes[0].legend(
        fontsize=9,
        loc="best"
    )
    fig.suptitle(
        "Papyrus Ablation: Paired Changes Relative to RF-3",
        fontsize=16,
        fontweight="bold"
    )
    fig.savefig(
        OUTPUT_DIR / "04_papyrus_ablation.png",
        bbox_inches="tight"
    )
    plt.close(fig)

def load_papyrus_prediction(method: str,image_id: int) -> np.ndarray:
    if method == "RF-6":
        path = (
            FINAL_DIR / "predictions"
            / "track_B" / f"{image_id}.png"
        )
    else:
        path = (
            PAPYRUS_DIR / method
            / "predictions" / "track_B"
            / f"{image_id}.png"
        )
    with Image.open(path) as image:

        prediction = np.array(
            image.convert("L")
        )
    return prediction == 0

#构造错误分布图
def build_error_map(prediction: np.ndarray,gt: np.ndarray) -> np.ndarray:
    if prediction.shape != gt.shape:
        raise ValueError("预测与GT尺寸不一致")
    tp = prediction & gt
    fp = prediction & ~gt
    fn = ~prediction & gt
    error_map = np.zeros(
        gt.shape,
        dtype=np.uint8
    )
    error_map[tp] = 1
    error_map[fp] = 2
    error_map[fn] = 3

    return error_map

def plot_papyrus_case(
    image_id: int,
    box=None
):

    dataset_dir = PROJECT_DIR / "dataset"

    rows = read_pairs(
        dataset_dir,
        year=2019
    )
    row = next(
        row for row in rows
        if int(row["id"]) == image_id
    )
    gray, gt = load_pair(
        dataset_dir,
        row,
        foreground_value=0
    )
    # 确定展示区域
    if box is None:
        roi = np.s_[:, :]
    else:
        x0, y0, x1, y1 = box
        if not (
            0 <= x0 < x1 <= gray.shape[1]
            and 0 <= y0 < y1 <= gray.shape[0]
        ):
            raise ValueError("裁剪区域越界")
        roi = np.s_[y0:y1, x0:x1]

    gray_crop = gray[roi]
    gt_crop = gt[roi]

    methods = [
        "RF-3", "RF-4", "RF-5", "RF-6"
    ]

    data = pd.read_csv(
        PAPYRUS_DIR / "per_image.csv"
    )
    records = data[
        data["image_id"] == image_id
    ].set_index("method")

    cmap = ListedColormap([
        "#FFFFFF",
        "#182A38",
        "#DB4A22",
        "#2871D5"
    ])

    fig, axes = plt.subplots(
        2, 5,
        figsize=(16, 8)
    )

    # 原始图像
    axes[0, 0].imshow(
        gray_crop,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0, 0].set_title("Original")

    # GT真值
    axes[1, 0].imshow(
        ~gt_crop,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title("Ground Truth")

    for col, method in enumerate(
        methods,
        start=1
    ):

        prediction = load_papyrus_prediction(
            method,
            image_id
        )

        if prediction.shape != gt.shape:
            raise ValueError("预测图尺寸异常")

        pred_crop = prediction[roi]

        error_map = build_error_map(
            pred_crop,
            gt_crop
        )

        # 上排：二值化结果
        axes[0, col].imshow(
            ~pred_crop,
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        # 此处使用整页FM
        fm = records.loc[
            method, "f_measure"
        ]

        axes[0, col].set_title(
            f"{method}\nPage FM: {fm:.2%}"
        )

        # 下排：错误分布
        axes[1, col].imshow(
            error_map,
            cmap=cmap,
            vmin=0,
            vmax=3,
            interpolation="nearest"
        )
        # 计算当前展示区域的误检率和漏检率
        fp = np.count_nonzero(
            pred_crop & ~gt_crop
        )
        fn = np.count_nonzero(
            ~pred_crop & gt_crop
        )
        bg_count = np.count_nonzero(~gt_crop)
        fg_count = np.count_nonzero(gt_crop)

        fpr = (
            fp / bg_count
            if bg_count > 0 else np.nan
        )
        fnr = (
            fn / fg_count
            if fg_count > 0 else np.nan
        )
        axes[1, col].set_title(
            f"FPR: {fpr:.2%}\n"
            f"FNR: {fnr:.2%}"
        )
    for ax in axes.flat:
        ax.axis("off")
    handles = [
        Patch(
            facecolor="#FFFFFF",
            edgecolor="#999999",
            label="True Negative"
        ),
        Patch(
            facecolor="#182A38",
            label="True Positive"
        ),
        Patch(
            facecolor="#DB4A22",
            label="False Positive"
        ),
        Patch(
            facecolor="#2871D5",
            label="False Negative"
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4
    )
    fig.suptitle(
        f"DIBCO 2019 - Papyrus {image_id}\n"
        "Whole-page FM; displayed-region error rates",
        fontsize=16,
        fontweight="bold"
    )
    fig.subplots_adjust(
        top=0.86,
        bottom=0.10,
        wspace=0.08,
        hspace=0.28
    )
    fig.savefig(
        OUTPUT_DIR / f"05_papyrus_{image_id}.png",
        bbox_inches="tight"
    )
    plt.close(fig)

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    plot_cv_ablation()
    plot_feature_importance()
    plot_group_importance()
    plot_cross_year()
    plot_track_comparison()
    plot_papyrus_ablation()
    plot_papyrus_case(
        14,
        box=(1530, 1320, 2370, 1990)
    )
    plot_papyrus_case(19)
    print(f"所有图表已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()