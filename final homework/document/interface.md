# 文档图像二值化接口说明

## 数据读取和 Otsu

| 模块与函数 | 输入 | 返回值 |
| --- | --- | --- |
| `dataset.read_pairs(dataset_dir, year=None)` | 数据目录和可选的整数年份，例如 `2017`。目录下应有 `pairs.csv`。 | 配对记录列表。每条记录包含 `year`、`id`、`image`、`gt`、`width` 和 `height` 等字段，`id` 为字符串。 |
| `dataset.load_pair(dataset_dir, row, *, foreground_value)` | 数据目录、单条配对记录和 GT 中代表文字的像素值。当前数据调用时传入 `foreground_value=0`。 | `(gray, gt)`。`gray` 是像素范围为 0–255 的二维 `uint8` 灰度数组，`gt` 是同尺寸的布尔标注。 |
| `otsu.otsu(gray)` | 二维 `uint8` 灰度图，像素范围为 0–255。 | `(threshold, mask)`。`threshold` 是整页阈值，`mask` 是同尺寸的布尔预测掩膜。整张图只有一种灰度时，返回 `None` 和全背景掩膜。 |

## 掩膜约定

- 标注和预测掩膜中，`True` 表示文字，`False` 表示背景。保存成 PNG 时，文字显示为黑色 `0`，背景显示为白色 `255`。
- 二值化算法接收 `gray`。`gt` 用于按真实文字和背景分组统计灰度，以及评测预测结果。
- 接入 Sauvola 和改进方法时，预测掩膜沿用相同的尺寸、布尔类型和前景定义。共用后处理接收预测掩膜，评测使用处理后的掩膜和 GT。


