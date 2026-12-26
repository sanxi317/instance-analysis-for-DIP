"""Generate report-ready figures from the existing final segmentation algorithms.

Place this file in experiment4/ (alongside compare_schemes.py) and run:
    python generate_report_assets.py
No original result file or algorithm is modified.
"""
from pathlib import Path
import sys
import csv
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "方案A"))
sys.path.insert(0, str(ROOT / "方案B"))
import scheme_a as a
import scheme_b as b

DATA = ROOT / "data" / "DRIVE"
OUT = ROOT / "report_assets"
OUT.mkdir(exist_ok=True)
from matplotlib import font_manager
known_fonts = {f.name for f in font_manager.fontManager.ttflist}
preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC", "Noto Sans CJK JP"]
font = next((name for name in preferred if name in known_fonts), "DejaVu Sans")
plt.rcParams.update({"font.family": [font],
                     "axes.unicode_minus": False, "font.size": 12, "figure.facecolor": "white"})
COLORS = {"A": "#2868AA", "B": "#D4772A"}

def get_image(i, split="training"):
    folder = DATA / split
    with Image.open(folder / "images" / f"{i:02d}_{split}.tif") as src:
        rgb = np.asarray(src.convert("RGB"))
    fov = a.load_binary(folder / "mask" / f"{i:02d}_{split}_mask.gif")
    manual = a.load_binary(folder / "1st_manual" / f"{i:02d}_manual1.gif") & fov if split == "training" else None
    return rgb, rgb[:, :, 1].astype(np.float32)/255, fov, manual

def prep_show(green, fov):
    smooth, _ = b.prepare(green, fov)
    return np.where(fov, smooth, 0)

def show_score(ax, score, fov):
    vals = score[fov]
    lo, hi = np.percentile(vals, [2, 99.8])
    # Display contrast scaling only; numerical scores remain unchanged.
    z = np.ma.masked_where(~fov, score)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("#000000")
    ax.imshow(z, cmap=cm, vmin=lo, vmax=max(hi,lo+1e-12), interpolation="nearest")

def panel(ax, arr, title, score=False, fov=None):
    if score:
        show_score(ax, arr, fov)
    elif arr.ndim == 3:
        ax.imshow(arr, interpolation="nearest")
    else:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, pad=6, fontsize=15, color="#172A46")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def make_process_a(i, rgb, green, fov, prediction, score):
    # The intermediate masks reproduce precisely scheme_a.segment_vessels' post-processing.
    rough = (score - a.DECISION_THRESHOLD > 0) & fov
    labels, _ = ndi.label(rough, structure=a.EIGHT_NEIGHBORS)
    keep = np.bincount(labels.ravel()) >= a.MIN_VESSEL_AREA
    keep[0] = False
    closed = ndi.binary_closing(keep[labels], structure=a.CROSS) & fov
    assert np.array_equal(a.remove_boundary_arcs(closed, fov, ndi.distance_transform_edt(fov)), prediction)
    data = [(rgb, "原始 RGB 图像", False),
            (prep_show(green, fov), "绿色通道与高斯平滑", False),
            (score, "MF-FDOG 连续判别分数", True),
            (rough, "局部校正后的阈值分割", False),
            (closed, "面积开运算与闭运算", False),
            (prediction, "FOV 圆弧清理后结果", False)]
    make_process(data, fov, f"方案 A · 多尺度匹配滤波与形态学（{i} 号图）", "01_方案A_处理流程.png",
                 "响应图采用伪彩色增强显示；实际阈值与分割结果不变。")

def make_process_b(i, rgb, green, fov, prediction, score, maps):
    candidate = (score >= b.GROWTH_THRESHOLD) & fov
    seed = (score >= b.SEED_THRESHOLD) & candidate
    grown = ndi.binary_propagation(seed, structure=b.EIGHT_NEIGHBORS, mask=candidate)
    assert np.array_equal(b.grow_from_score(score, fov, b.GROWTH_THRESHOLD, b.SEED_THRESHOLD), prediction)
    seed_panel = np.zeros((*fov.shape, 3), dtype=np.uint8)
    seed_panel[candidate] = (76, 145, 205)
    seed_panel[seed] = (255, 197, 66)
    data = [(rgb, "原始 RGB 图像", False),
            (prep_show(green, fov), "绿色通道与高斯平滑", False),
            (maps["original_response"], "Frangi 增强与软抑制", True),
            (seed_panel, "高阈值种子与低阈值候选区", False),
            (grown, "8 邻接区域生长", False),
            (prediction, "连通域与圆弧清理后结果", False)]
    make_process(data, fov, f"方案 B · Frangi 增强与双阈值区域生长（{i} 号图）", "02_方案B_处理流程.png",
                 "黄色：高阈值种子；蓝色：低阈值候选区域（不含种子）。")

def make_process(data, fov, title, filename, footer):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    for ax, (arr, label, is_score) in zip(axes.ravel(), data, strict=True):
        panel(ax, arr, label, is_score, fov)
    fig.suptitle(title, fontsize=22, fontweight="bold", y=.984, color="#172A46")
    fig.text(.5,.015,footer,ha="center",fontsize=11,color="#4B5563")
    fig.subplots_adjust(left=.015,right=.985,bottom=.07,top=.89,wspace=.08,hspace=.17)
    fig.savefig(OUT / filename, dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

def roc_points(truth, score, fov):
    """Exact per-image ROC points: process complete groups of equal scores."""
    y = truth[fov].astype(np.int64)
    s = score[fov].astype(np.float64)
    assert np.isfinite(s).all()
    idx = np.argsort(-s, kind="stable")
    y, s = y[idx], s[idx]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    tp = np.cumsum(y)[ends]
    fp = (ends+1) - tp
    tpr = np.r_[0, tp / tp[-1]]
    fpr = np.r_[0, fp / fp[-1]]
    # Compatible with NumPy 1.x and 2.x.
    auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
    # Cross-check with the exact average-rank AUC used in the original script.
    positives = int(y.sum()); negatives = len(y)-positives
    expected = (rankdata(score[fov])[truth[fov]].sum() - positives*(positives+1)/2) / (positives*negatives)
    assert abs(auc - expected) < 1e-10
    return fpr, tpr, auc

def original_rows(label):
    with (ROOT / f"方案{label}" / "results" / "metrics.csv").open(encoding="utf-8",newline="") as fh:
        return {int(row["image_id"]):row for row in csv.DictReader(fh)}

def mean_roc(curves, grid):
    # Interpolate each per-image ROC onto the same FPR grid, then average TPR.
    vals=[]
    for fpr,tpr,_ in curves:
        uniq,last = np.unique(fpr[::-1], return_index=True)
        vals.append(np.interp(grid,uniq,tpr[::-1][last]))
    return np.mean(vals,axis=0)

def plot_roc(curves):
    grid = np.linspace(0,1,2001)
    means = {label:mean_roc(rows,grid) for label,rows in curves.items()}
    aucs = {label:np.mean([r[2] for r in rows]) for label,rows in curves.items()}
    render_roc(grid,means,aucs)
    with (OUT / "roc_curve.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file);writer.writerow(["fpr","mean_tpr_A","mean_tpr_B"]);writer.writerows(zip(grid,means["A"],means["B"]))

def render_roc(grid,means,aucs):
    fig, ax = plt.subplots(figsize=(9.2,6.4))
    for label in ("A","B"):
        ax.plot(np.r_[0,grid],np.r_[0,means[label]],lw=2.8,color=COLORS[label],label=f"方案 {label}  平均 AUC = {aucs[label]:.4f}")
    ax.plot([0,1],[0,1],ls="--",lw=1.1,color="#8D949B",label="随机判别参考线")
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="假阳性率（1 − Specificity）",ylabel="真阳性率（Sensitivity）")
    ax.set_title("ROC 曲线对比",fontsize=23,fontweight="bold",loc="left",pad=17)
    ax.legend(loc="lower right",frameon=False,fontsize=13)
    ax.grid(alpha=.18); ax.spines[["top","right"]].set_visible(False)
    fig.text(.105,.015,"21–40 号带标注图像；FOV 内逐图计算 ROC，再等权平均。AUC 为逐图 AUC 的算术平均。",fontsize=10,color="#475569")
    fig.subplots_adjust(left=.11,bottom=.13,right=.98,top=.89)
    fig.savefig(OUT / "03_ROC曲线对比.png",dpi=190)
    plt.close(fig)

def plot_metrics():
    with (ROOT/"comparison"/"summary.csv").open(encoding="utf-8",newline="") as f: rows={r["scheme"]:r for r in csv.DictReader(f)}
    metrics=[("accuracy","Accuracy"),("sensitivity","Sensitivity"),("specificity","Specificity"),("mean_image_roc_auc","AUC"),("precision","Precision"),("dice","Dice")]
    fig, ax = plt.subplots(figsize=(11.4,5.7))
    x=np.arange(len(metrics)); w=.34
    for k,label in enumerate(("A","B")):
        values = [100*float(rows[label][m]) for m,_ in metrics]
        bars=ax.bar(x+(k-.5)*w,values,w,color=COLORS[label],label=f"方案 {label}")
        for bar,v in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,v+1.3,f"{v:.2f}",ha="center",va="bottom",fontsize=11,color="#213547")
    ax.set_title("两种方案分割性能对比",loc="left",fontsize=23,fontweight="bold",pad=15)
    ax.set_ylabel("指标值（%）");ax.set_ylim(0,110)
    ax.set_xticks(x,[t for _,t in metrics]);ax.grid(axis="y",alpha=.18); ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper right",frameon=False,ncol=2,bbox_to_anchor=(1,1.075))
    fig.text(.08,.025,"21–40 号带标注图像；像素指标合并计数，AUC 为逐图平均后乘以 100。",fontsize=11,color="#475569")
    fig.subplots_adjust(left=.085,right=.985,bottom=.14,top=.82)
    fig.savefig(OUT/"04_核心指标对比.png",dpi=190)
    plt.close(fig)

def plot_cases():
    source_rows={name:original_rows(name) for name in ("A","B")}
    fig,axes=plt.subplots(2,4,figsize=(13.5,7.6))
    colors={"tp":(235,241,245),"fp":(255,150,53),"fn":(57,167,255)}
    for row,i in enumerate((26,34)):
        rgb,green,fov,truth=get_image(i)
        panel(axes[row,0],rgb,f"{i} 号原图")
        panel(axes[row,1],truth,"人工标注")
        for col,name in enumerate(("A","B"),start=2):
            pred=a.load_binary(ROOT/f"方案{name}"/"results"/"training"/f"{i:02d}.png")
            overlay=np.zeros((*fov.shape,3),dtype=np.uint8)
            overlay[pred&truth]=colors["tp"]
            overlay[pred&~truth&fov]=colors["fp"]
            overlay[~pred&truth]=colors["fn"]
            stats=source_rows[name][i]
            panel(axes[row,col],overlay,f"方案 {name}   Sens. {float(stats['sensitivity'])*100:.1f}%\nDice {float(stats['dice'])*100:.1f}%")
    fig.suptitle("代表性案例：漏检与误检的权衡",fontsize=23,fontweight="bold",y=.988,color="#172A46")
    handles=[Patch(color=np.asarray(colors[k])/255,label=v) for k,v in (("tp","正确检出"),("fp","误检"),("fn","漏检"))]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.935),ncol=3,frameon=False,fontsize=12)
    fig.subplots_adjust(left=.025,right=.975,bottom=.02,top=.79,wspace=.07,hspace=.25)
    fig.savefig(OUT/"05_代表性案例对比.png",dpi=180,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)

def main():
    # Use one representative labeled image consistently in the pipeline figures.
    curves = {"A": [], "B": []}
    source_rows={name:original_rows(name) for name in curves}
    checks = []
    for i in range(21,41):
        rgb, green, fov, manual = get_image(i)
        pred_a, score_a = a.segment_vessels(green,fov)
        pred_b, score_b, maps_b = b.segment_vessels(green,fov)
        for name,pred,score in (("A",pred_a,score_a),("B",pred_b,score_b)):
            saved=a.load_binary(ROOT/f"方案{name}"/"results"/"training"/f"{i:02d}.png")
            difference=int(np.count_nonzero(saved!=pred))
            fpr,tpr,auc=roc_points(manual,score,fov)
            prior_auc=float(source_rows[name][i]["roc_auc"])
            curves[name].append((fpr,tpr,auc))
            checks.append({"scheme":name,"image_id":i,"mask_different_pixels":difference,"recomputed_auc":auc,"original_auc":prior_auc,"auc_difference":auc-prior_auc})
        if i==21:
            make_process_a(i,rgb,green,fov,pred_a,score_a)
            make_process_b(i,rgb,green,fov,pred_b,score_b,maps_b)
        print(f"Image {i}: masks differences A/B={checks[-2]['mask_different_pixels']}/{checks[-1]['mask_different_pixels']}; AUC A/B={checks[-2]['recomputed_auc']:.6f}/{checks[-1]['recomputed_auc']:.6f}",flush=True)
    plot_roc(curves)
    plot_metrics()
    plot_cases()
    with (OUT/"reproduction_check.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]));writer.writeheader();writer.writerows(checks)
    max_diff=max(c["mask_different_pixels"] for c in checks)
    max_auc=max(abs(c["auc_difference"]) for c in checks)
    print("max mask difference",max_diff,"max AUC difference",max_auc,flush=True)
    for label in curves:
        print("mean AUC",label,np.mean([c[2] for c in curves[label]]),flush=True)
    if max_diff != 0 or max_auc > 1e-6:
        print("CAUTION: reproduction differs from stored output; inspect reproduction_check.csv",flush=True)

if __name__ == "__main__":
    main()
