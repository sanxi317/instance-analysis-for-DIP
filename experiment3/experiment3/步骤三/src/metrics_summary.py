#!/usr/bin/env python3
"""
步骤三：指标计算与记录表整理

依据 PDF「3. 指标计算：逐幅图像统计 bpp、PSNR、SSIM、编解码耗时，填入记录表」。
步骤二已经把逐幅原始指标算好并存盘（jpeg_metrics.csv / spiht_metrics.csv），
本脚本直接读取这两份 CSV，补充整理为报告可用的记录表：

  1. 逐幅记录表（含压缩比）         -> out/record_jpeg.md / record_spiht.md
  2. 按 bpp 汇总（均值±标准差）      -> out/summary_comparison.md / .csv
  3. JPEG vs SPIHT 对照（同码率并排）-> 并入 summary_comparison

无需重跑任何编码。
"""
from pathlib import Path
import csv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent          # 步骤三/
SRC_DIR = PROJECT_ROOT.parent / "步骤一二" / "out" / "metrics"
OUT_DIR = PROJECT_ROOT / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_BPP = 24.0      # 无损 RGB 原图：3 通道 × 8 bit = 24 bpp
BPP_LIST = [0.25, 0.5, 0.75, 1.0, 1.5]

# ---------------------------------------------------------------------------
# 读取 + 数值化
# ---------------------------------------------------------------------------
def load(name: str) -> list:
    with open(SRC_DIR / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("target_bpp", "actual_bpp", "psnr", "ssim", "enc_ms", "dec_ms"):
            r[k] = float(r[k])
        if "quality" in r:
            r["quality"] = int(r["quality"])
        r["ratio"] = ORIGINAL_BPP / r["actual_bpp"]     # 压缩比 = 原图bpp / 实际bpp
    return rows


jpeg = load("jpeg_metrics.csv")
spiht = load("spiht_metrics.csv")

def f2(x): return f"{x:.2f}"
def f4(x): return f"{x:.4f}"

def mean_std(rows, key, nd=2):
    vals = [r[key] for r in rows]
    return f"{np.mean(vals):.{nd}f}±{np.std(vals):.{nd}f}"

def mean(rows, key, nd=2):
    return f"{np.mean([r[key] for r in rows]):.{nd}f}"

# ---------------------------------------------------------------------------
# 1) 逐幅记录表
# ---------------------------------------------------------------------------
def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)

def record_rows(rows, has_quality):
    out = []
    for r in rows:
        row = [r["image"], f2(r["target_bpp"]), f4(r["actual_bpp"]), f"{r['ratio']:.1f}"]
        if has_quality:
            row.append(r["quality"])
        row += [f2(r["psnr"]), f4(r["ssim"]), f"{r['enc_ms']:.1f}", f"{r['dec_ms']:.1f}"]
        out.append(row)
    return out

jpeg_hdr = ["image", "target_bpp", "actual_bpp", "压缩比", "quality", "PSNR(dB)", "SSIM", "enc(ms)", "dec(ms)"]
spiht_hdr = ["image", "target_bpp", "actual_bpp", "压缩比", "PSNR(dB)", "SSIM", "enc(ms)", "dec(ms)"]

(OUT_DIR / "record_jpeg.md").write_text(
    "# JPEG 逐幅记录表\n\n" + md_table(jpeg_hdr, record_rows(jpeg, True)) + "\n", encoding="utf-8")
(OUT_DIR / "record_spiht.md").write_text(
    "# SPIHT 逐幅记录表\n\n" + md_table(spiht_hdr, record_rows(spiht, False)) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 2) 按 bpp 汇总 + 3) JPEG vs SPIHT 对照
# ---------------------------------------------------------------------------
def by_bpp(rows):
    d = {}
    for r in rows:
        d.setdefault(r["target_bpp"], []).append(r)
    return d

j_by = by_bpp(jpeg)
s_by = by_bpp(spiht)

def stats(rows, key):
    v = np.array([r[key] for r in rows])
    return float(np.mean(v)), float(np.std(v))

comp_rows = []   # 展示用：mean±std 字符串
csv_rows = []    # 纯数值：供画 RD 曲线直接读
latex_metrics_rows = []   # LaTeX 表1：PSNR/SSIM
latex_cost_rows = []      # LaTeX 表2：码率/压缩比/耗时
for bpp in BPP_LIST:
    jr, sr = j_by[bpp], s_by[bpp]
    j_psnr_m, j_psnr_s = stats(jr, "psnr")
    s_psnr_m, s_psnr_s = stats(sr, "psnr")
    j_ssim_m, j_ssim_s = stats(jr, "ssim")
    s_ssim_m, s_ssim_s = stats(sr, "ssim")
    j_act_m, j_act_s = stats(jr, "actual_bpp")
    s_act_m, s_act_s = stats(sr, "actual_bpp")
    j_rat_m, _ = stats(jr, "ratio")
    s_rat_m, _ = stats(sr, "ratio")
    j_enc_m, _ = stats(jr, "enc_ms")
    s_enc_m, _ = stats(sr, "enc_ms")
    j_dec_m, _ = stats(jr, "dec_ms")
    s_dec_m, _ = stats(sr, "dec_ms")

    comp_rows.append({
        "bpp": bpp,
        "jpeg_actual": f"{j_act_m:.4f}±{j_act_s:.4f}",
        "spiht_actual": f"{s_act_m:.4f}±{s_act_s:.4f}",
        "jpeg_ratio": f"{j_rat_m:.1f}",
        "spiht_ratio": f"{s_rat_m:.1f}",
        "jpeg_psnr": f"{j_psnr_m:.2f}±{j_psnr_s:.2f}",
        "spiht_psnr": f"{s_psnr_m:.2f}±{s_psnr_s:.2f}",
        "d_psnr": f"{j_psnr_m - s_psnr_m:+.2f}",
        "jpeg_ssim": f"{j_ssim_m:.4f}±{j_ssim_s:.4f}",
        "spiht_ssim": f"{s_ssim_m:.4f}±{s_ssim_s:.4f}",
        "d_ssim": f"{j_ssim_m - s_ssim_m:+.4f}",
        "jpeg_enc": f"{j_enc_m:.1f}",
        "spiht_enc": f"{s_enc_m:.0f}",
        "jpeg_dec": f"{j_dec_m:.1f}",
        "spiht_dec": f"{s_dec_m:.0f}",
    })

    csv_rows.append({
        "target_bpp": bpp,
        "jpeg_actual_bpp_mean": j_act_m, "jpeg_actual_bpp_std": j_act_s,
        "spiht_actual_bpp_mean": s_act_m, "spiht_actual_bpp_std": s_act_s,
        "jpeg_psnr_mean": j_psnr_m, "jpeg_psnr_std": j_psnr_s,
        "spiht_psnr_mean": s_psnr_m, "spiht_psnr_std": s_psnr_s,
        "jpeg_ssim_mean": j_ssim_m, "jpeg_ssim_std": j_ssim_s,
        "spiht_ssim_mean": s_ssim_m, "spiht_ssim_std": s_ssim_s,
        "jpeg_ratio_mean": j_rat_m, "spiht_ratio_mean": s_rat_m,
        "jpeg_enc_ms_mean": j_enc_m, "spiht_enc_ms_mean": s_enc_m,
        "jpeg_dec_ms_mean": j_dec_m, "spiht_dec_ms_mean": s_dec_m,
    })

    latex_metrics_rows.append([
        f"{bpp:.2f}",
        f"{j_psnr_m:.2f}$\\pm${j_psnr_s:.2f}",
        f"{s_psnr_m:.2f}$\\pm${s_psnr_s:.2f}",
        f"${j_psnr_m - s_psnr_m:+.2f}$",
        f"{j_ssim_m:.4f}$\\pm${j_ssim_s:.4f}",
        f"{s_ssim_m:.4f}$\\pm${s_ssim_s:.4f}",
        f"${j_ssim_m - s_ssim_m:+.4f}$",
    ])
    latex_cost_rows.append([
        f"{bpp:.2f}",
        f"{j_act_m:.4f}", f"{s_act_m:.4f}",
        f"{j_rat_m:.1f}", f"{s_rat_m:.1f}",
        f"{j_enc_m:.1f}", f"{s_enc_m:.0f}",
        f"{j_dec_m:.1f}", f"{s_dec_m:.0f}",
    ])

comp_hdr = ["bpp", "JPEG实际bpp", "SPIHT实际bpp", "JPEG压缩比", "SPIHT压缩比",
            "JPEG PSNR", "SPIHT PSNR", "ΔPSNR(J-S)",
            "JPEG SSIM", "SPIHT SSIM", "ΔSSIM(J-S)",
            "JPEG enc(ms)", "SPIHT enc(ms)", "JPEG dec(ms)", "SPIHT dec(ms)"]
comp_md = md_table(comp_hdr, [[r["bpp"], r["jpeg_actual"], r["spiht_actual"],
                               r["jpeg_ratio"], r["spiht_ratio"],
                               r["jpeg_psnr"], r["spiht_psnr"], r["d_psnr"],
                               r["jpeg_ssim"], r["spiht_ssim"], r["d_ssim"],
                               r["jpeg_enc"], r["spiht_enc"], r["jpeg_dec"], r["spiht_dec"]]
                              for r in comp_rows])

summary_md = (
    "# 按码率汇总与 JPEG/SPIHT 对照\n\n"
    "数值为 24 张图的 **均值±标准差**；Δ 列 = JPEG − SPIHT（正数表示 JPEG 更高）。\n\n"
    + comp_md + "\n\n"
    "注：原图无损 bpp=24，压缩比 = 24 / 实际 bpp。\n"
)
(OUT_DIR / "summary_comparison.md").write_text(summary_md, encoding="utf-8")

# 同时导出 CSV 版汇总：纯数值分列（mean / std 分开），供后续画 RD 曲线直接读
with open(OUT_DIR / "summary_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    w.writeheader()
    w.writerows(csv_rows)

# ---------------------------------------------------------------------------
# LaTeX 正式表格（报告用，可直接复制或 \input）
# ---------------------------------------------------------------------------
def latex_table(headers, rows, caption, label, note=""):
    ncol = len(headers)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        "\\begin{tabular}{" + "c" * ncol + "}",
        "\\hline",
        " & ".join(headers) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(str(c) for c in r) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    if note:
        lines.append("\\vspace{0.4em}\\noindent{\\small " + note + "}")
    lines.append("\\end{table}")
    return "\n".join(lines)

t_metrics = latex_table(
    ["目标 bpp", "JPEG PSNR(dB)", "SPIHT PSNR(dB)", "$\\Delta$PSNR",
     "JPEG SSIM", "SPIHT SSIM", "$\\Delta$SSIM"],
    latex_metrics_rows,
    "JPEG 与 SPIHT 客观质量对比（24 张 Kodak 图像，均值$\\pm$标准差）",
    "tab:psnr-ssim",
    note="$\\Delta$PSNR / $\\Delta$SSIM = JPEG $-$ SPIHT，正数表示 JPEG 更高。",
)
t_cost = latex_table(
    ["目标 bpp", "JPEG 实际 bpp", "SPIHT 实际 bpp", "JPEG 压缩比", "SPIHT 压缩比",
     "JPEG 编码(ms)", "SPIHT 编码(ms)", "JPEG 解码(ms)", "SPIHT 解码(ms)"],
    latex_cost_rows,
    "JPEG 与 SPIHT 码率、压缩比与编解码耗时对比（24 张平均）",
    "tab:cost",
    note="压缩比 = 原图 bpp(24) / 实际 bpp。",
)

# 逐幅记录表（附录用）
def latex_record(headers, rows, caption, label):
    return latex_table(headers, rows, caption, label)

jpeg_rec = latex_record(
    ["图像", "目标 bpp", "实际 bpp", "压缩比", "quality", "PSNR(dB)", "SSIM", "编码(ms)", "解码(ms)"],
    record_rows(jpeg, True),
    "JPEG 逐幅编码记录表（附录）",
    "tab:record-jpeg",
)
spiht_rec = latex_record(
    ["图像", "目标 bpp", "实际 bpp", "压缩比", "PSNR(dB)", "SSIM", "编码(ms)", "解码(ms)"],
    record_rows(spiht, False),
    "SPIHT 逐幅编码记录表（附录）",
    "tab:record-spiht",
)

tables_tex = (
    "% ===== 步骤三：指标记录表（LaTeX 版，可整段复制或 \\input 到报告）=====\n"
    "% 依赖：无需额外宏包（booktabs 可选；当前用 \\hline 通用写法）\n\n"
    + t_metrics + "\n\n"
    + t_cost + "\n\n"
    + "% -------- 附录：逐幅记录表（较长，建议附录或 longtable 排版）--------\n\n"
    + jpeg_rec + "\n\n"
    + spiht_rec + "\n"
)
(OUT_DIR / "tables.tex").write_text(tables_tex, encoding="utf-8")

# ---------------------------------------------------------------------------
# 终端汇总
# ---------------------------------------------------------------------------
print("步骤三整理完成，输出到:", OUT_DIR)
print("\n=== 按 bpp 汇总（24 张平均，PSNR/SSIM） ===")
print(f"{'bpp':>6} {'JPEG PSNR':>12} {'SPIHT PSNR':>12} {'Δ':>8} | {'JPEG SSIM':>11} {'SPIHT SSIM':>12} {'Δ':>8} | {'JPEG压比':>8} {'SPIHT压比':>8}")
for bpp in BPP_LIST:
    jr, sr = j_by[bpp], s_by[bpp]
    jp = np.mean([r["psnr"] for r in jr]); sp = np.mean([r["psnr"] for r in sr])
    js = np.mean([r["ssim"] for r in jr]); ss = np.mean([r["ssim"] for r in sr])
    jr_ = np.mean([r["ratio"] for r in jr]); sr_ = np.mean([r["ratio"] for r in sr])
    print(f"{bpp:6.2f} {jp:12.2f} {sp:12.2f} {jp-sp:+8.2f} | {js:11.4f} {ss:12.4f} {js-ss:+8.4f} | {jr_:8.1f} {sr_:8.1f}")
