# 步骤三：指标计算与记录表整理

对应 PDF「3. 指标计算：逐幅图像统计 bpp、PSNR、SSIM、编解码耗时，填入记录表」。

步骤二的脚本（`步骤一二/src/jpeg_full.py`、`spiht_full.py`）已经把逐幅原始指标算好并存盘，本目录直接读取那两份 CSV 做整理，**不重跑任何编码**。

## 数据来源

- `步骤一二/out/metrics/jpeg_metrics.csv`（24 图 × 5 档，含 quality 列）
- `步骤一二/out/metrics/spiht_metrics.csv`（24 图 × 5 档）

## 输出文件（`out/`）

| 文件 | 内容 |
|---|---|
| `record_jpeg.md` | JPEG 逐幅记录表（120 行：bpp、压缩比、quality、PSNR、SSIM、耗时） |
| `record_spiht.md` | SPIHT 逐幅记录表（120 行，同上，无 quality 列） |
| `summary_comparison.md` | 按码率汇总（均值±标准差）+ JPEG/SPIHT 同码率对照表（含 ΔPSNR/ΔSSIM） |
| `summary_comparison.csv` | 同一汇总的**纯数值版**（mean/std 分列），供步骤四画 RD 曲线直接读取 |
| `tables.tex` | 全部表格的 **LaTeX 版**（汇总对照 2 张 + 逐幅附录 2 张），可直接复制或 `\input` 到报告 |

## 指标口径

- **bpp**：实际码率 = 码流比特数 / 总像素（JPEG 用 .jpg 字节数 ×8，SPIHT 用位流长度）。
- **PSNR / SSIM**：在 RGB 域对原图与重建图计算，`data_range=255`，SSIM 三通道平均。
- **压缩比** = 原图 bpp(24) / 实际 bpp。
- **耗时**：`enc_ms` 编码耗时，`dec_ms` 解码耗时（步骤二脚本内计时）。

## 复现

```bash
cd 步骤三/src && python3 metrics_summary.py
```
