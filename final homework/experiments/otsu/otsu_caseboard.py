from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from src.common.dataset import load_pair, read_pairs
from src.otsu.otsu import otsu


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "results" / "otsu_cases"

# 坐标格式：(左, 上, 右, 下)，右、下边界不包含在内。
CASES = [
    ("9", "Dark region", (1500, 520, 1736, 801), "FP"),
    ("10", "Stain region", (990, 640, 1250, 835), "FP"),
    ("17", "Faint text", (330, 1100, 713, 2080), "FN"),
    ("1", "Bleed-through", (45, 490, 570, 1190), "FP"),
]


def draw_case(
    panels, original, original_crop, prediction_view, gt_view,
    box, sample_id, region, threshold, metric, displayed_rate,
):
    left, top, right, bottom = box
    panels[0].imshow(original)
    panels[0].add_patch(
        Rectangle(
            (left - 0.5, top - 0.5),
            right - left,
            bottom - top,
            fill=False,
            edgecolor="red",
            linewidth=2,
        )
    )
    panels[0].set_title(f"2017 / {sample_id}: {region}")

    panels[1].imshow(original_crop)
    panels[1].set_title("Original crop")

    panels[2].imshow(prediction_view, cmap="gray", vmin=0, vmax=255)
    panels[2].set_title(f"Otsu crop (threshold = {threshold})")

    panels[3].imshow(gt_view, cmap="gray", vmin=0, vmax=255)
    rate_label = f"{displayed_rate:.2%}" if displayed_rate is not None else "N/A"
    panels[3].set_title(f"GT crop\n{metric} rate: {rate_label}")

    for panel in panels:
        panel.axis("off")


def main():
    rows = {row["id"]: row for row in read_pairs(DATASET_DIR, year=2017)}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for sample_id, region, box, metric in CASES:
        row = rows[sample_id]
        gray, gt = load_pair(DATASET_DIR, row, foreground_value=0)

        # 在整张灰度图上计算阈值，再裁剪预测和标注。
        threshold, prediction = otsu(gray)
        left, top, right, bottom = box
        roi = (slice(top, bottom), slice(left, right))
        prediction_crop = prediction[roi]
        gt_crop = gt[roi]

        background = ~gt_crop
        background_count = int(background.sum())
        false_positive_count = int((prediction_crop & background).sum())
        false_positive_rate = false_positive_count / background_count

        foreground_count = int(gt_crop.sum())
        false_negative_count = int((~prediction_crop & gt_crop).sum())
        false_negative_rate = (
            false_negative_count / foreground_count if foreground_count else None
        )
        fn_rate_label = (
            f"{false_negative_rate:.2%}" if false_negative_rate is not None else "N/A"
        )
        displayed_rate = false_negative_rate if metric == "FN" else false_positive_rate

        # 彩色图只用于展示，Otsu 仍使用 dataset.py 返回的灰度图。
        with Image.open(DATASET_DIR / row["image"]) as image_file:
            original = image_file.convert("RGB")
        original_crop = original.crop(box)

        # 布尔掩膜转成黑字白底的展示图。
        prediction_view = Image.fromarray(
            (~prediction_crop).astype("uint8") * 255
        )
        gt_view = Image.fromarray((~gt_crop).astype("uint8") * 255)

        original_crop.save(OUTPUT_DIR / f"{sample_id}_original.png")
        prediction_view.save(OUTPUT_DIR / f"{sample_id}_otsu.png")
        gt_view.save(OUTPUT_DIR / f"{sample_id}_gt.png")

        case_fig, case_panels = plt.subplots(
            1, 4, figsize=(13, 3.5), layout="constrained"
        )
        draw_case(
            case_panels, original, original_crop, prediction_view, gt_view,
            box, sample_id, region, threshold, metric, displayed_rate,
        )
        case_fig.savefig(OUTPUT_DIR / f"otsu_caseboard_{sample_id}.png", dpi=200)
        plt.close(case_fig)

        print(
            f"2017/{sample_id}: threshold={threshold}, box={box}, "
            f"FP={false_positive_count}, GT background={background_count}, "
            f"FPR={false_positive_rate:.2%}, FN={false_negative_count}, "
            f"GT foreground={foreground_count}, FNR={fn_rate_label}"
        )

if __name__ == "__main__":
    main()