# 案例二 · 退化图像复原

双击汇报 PDF 即可投影。编辑使用 `case2_slides.tex`，请保留同目录的 `assets/`。在源码目录执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build case2_slides.tex
```

需要 XeLaTeX、Beamer、CTeX（Fandol 中文字体）、unicode-math 和 PGFPlots 1.18。数学优先使用 TeX Gyre Pagella Math，缺失时使用 Latin Modern Math。编译不需要 Python 或原始数据集。

## 实验记录

- 任务书为 `案例二.pdf`，正式报告为 `实验报告.pdf`。
- 正式图像评分和边界诊断分别来自 `task4/task4_metrics_summary.csv` 和 `task4/task4_artifacts_diagnostics.csv`。
- DIV2K 正则扫描来自 `task2/param/param_fixed/task2_parameter_metrics.csv`。实现修正页在同一份 15×15 反射组上复核，每次只改变所述实现。
- Radon 合成实验、实拍诊断、固定核的参数扫描和同参数核比较来自 `task3_extra/output/`。局部图用同坐标裁切，评分为整图评分。
- 各任务的实验运行入口见仓库 `task1/` 至 `task5/`，选做实验见 `task3_extra/README.md`。

## 数据集与方法参考

- [DIV2K 数据集](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- [RealBlur 数据集](https://github.com/rimchang/RealBlur)
- Gonzalez 和 Woods，《Digital Image Processing》，第 4 版第 5 章。[Pearson 目录](https://www.pearson.com/en-gb/subject-catalog/p/Gonzalez-Digital-Image-Processing-e-Book-Global-Edition-4th-Edition/P200000004313?view=educator)
- [Keys，双三次插值](https://doi.org/10.1109/TASSP.1981.1163711)
- [Buades 等，NLM](https://doi.org/10.1109/CVPR.2005.38)
- [Wang 等，SSIM](https://doi.org/10.1109/TIP.2003.819861)
