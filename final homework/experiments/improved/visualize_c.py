import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np

METHODS=("otsu","sauvola","improved")
NAMES=("Otsu","Sauvola","Improved")
COLORS=("#62758B","#3658B4","#007966")
INK,GRAY="#162F43","#455F73"
FP,FN="#DB4A22","#2871D5"
METRICS=[("f_measure","F-measure ↑",4),("psnr","PSNR ↑  (dB)",3),
           ("drd","DRD ↓",2)]

GROUPS=[(2017,"all"),(2019,"all"),(2019,"A"),(2019,"B")]

CASES=[
    (2017,10,"纸面污渍",(990,640,1250,835)),
    (2017,1,"透印区域",(45,490,570,1190)),
    (2017,9,"局部暗背景",(1500,520,1736,801)),
    (2017,17,"浅色笔画",(330,1100,713,2080)),
    (2019,14,"莎草纸纹理",(1530,1320,2370,1990)),
]

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def configure_plot():
    available={f.name for f in font_manager.fontManager.ttflist}
    choices=["Microsoft YaHei","PingFang SC","Noto Sans CJK SC","SimHei"]
    font=next((name for name in choices if name in available),None)
    if not font:
        raise RuntimeError("请安装中文字体，例如 Noto Sans CJK SC")
    plt.rcParams.update({"font.family":[font,"DejaVu Sans"],"font.size":11,
                         "text.color":INK,"axes.titlecolor":INK,
                         "axes.labelcolor":GRAY,"xtick.color":GRAY,
                         "ytick.color":GRAY,"axes.unicode_minus":False})

def heading(fig,title,detail):
    fig.text(.045,.945,title,va="top",fontsize=18,weight="bold")
    fig.text(.045,.945-.38/fig.get_figheight(),detail,va="top",
             fontsize=11,color=GRAY)

def save(fig,path):
    fig.savefig(path,dpi=170,facecolor="white")
    plt.close(fig)
    print("已生成",path.name,flush=True)

def style_axis(ax,axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#DAE3EC",linewidth=.8)
    ax.tick_params(length=0,pad=7)
    for edge in ax.spines.values():
        edge.set_visible(False)

def plot_grid(grid,best,out):

    grid=sorted(grid,key=lambda r:int(r["kernel_size"]))
    sizes=[int(r["kernel_size"]) for r in grid]
    selected=sizes.index(best)
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    fig.subplots_adjust(left=.065,right=.975,top=.68,bottom=.19,wspace=.29)
    heading(fig,"背景估计窗口对二值化结果的影响",
            f"DIBCO 2017   /   20 张图像的均值    ·    按平均 F-measure 选定 {best} × {best} 像素窗口")
    for ax,(metric,label,digits) in zip(axes,METRICS):
        values=[float(r[metric]) for r in grid]
        style_axis(ax,"y")
        ax.set_title(label,loc="left",weight="bold",pad=12)
        ax.plot(sizes,values,color=COLORS[2],linewidth=2,marker="o")
        ax.scatter(best,values[selected],color=FP,s=70,zorder=3)
        for i,(x,y) in enumerate(zip(sizes,values)):
            offset=-10 if metric=="drd" else 10
            if i==selected or i==len(sizes)-1:
                offset=0
            ax.annotate(f"{y:.{digits}f}",(x,y),xytext=(offset,10),
                        textcoords="offset points",ha="center",fontsize=9,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.4),
                        color=FP if i==selected else INK)
        ax.set_xticks(sizes)
        ax.set_xlabel("窗口边长（像素）",labelpad=9)
        ax.margins(x=.12,y=.27)
    save(fig,out/"01_kernel_sensitivity.png")

def plot_comparison(summary,out):

    fig,axes=plt.subplots(1,3,figsize=(14,7.3))
    fig.subplots_adjust(left=.14,right=.985,top=.755,bottom=.06,wspace=.08)
    heading(fig,"三种二值化方法的跨年表现",
            "每张图等权    ·    2017 年调参,2019 年测试    ·    A 组和 B 组分别为 2019 年的两个子集")
    legend=[Patch(color=c,label=n) for c,n in zip(COLORS,NAMES)]
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.986,.96),
               ncol=3,frameon=False,handlelength=1.2)
    for j,(ax,(key,label,digits)) in enumerate(zip(axes,METRICS)):
        style_axis(ax,"x")
        ax.set_title(label,loc="left",weight="bold",pad=12)
        peak=max(float(row[key]) for row in summary.values())
        for i,method in enumerate(METHODS):
            values=[float(summary[y,t,method][key]) for y,t in GROUPS]
            bars=ax.barh(np.arange(4)+(i-1)*.22,values,height=.18,color=COLORS[i])
            ax.bar_label(bars,fmt=f"%.{digits}f",padding=5,fontsize=10)
        ax.set_xlim(0,peak*1.31)
        ax.set_xticks([x for x in ax.get_xticks() if 0<=x<=peak*1.31])
        ax.set_ylim(3.48,-.48)
        ax.set_yticks(range(4))
        ax.set_yticklabels(["2017 全部(20)","2019 全部(20)",
                            "A  历史文档(10)","B  莎草纸(10)"] if j==0 else [])
        for y in [.5,1.5,2.5]:
            ax.axhline(y,color="#D3DEE7",lw=.8)
    save(fig,out/"02_method_comparison.png")

def plot_drd(detail,out):

    ids=np.arange(1,21)
    diff=[float(detail[2019,i,"improved"]["drd"])-
            float(detail[2019,i,"sauvola"]["drd"]) for i in ids]
    fig,ax=plt.subplots(figsize=(14,5.8))
    fig.subplots_adjust(left=.068,right=.98,top=.745,bottom=.18)
    heading(fig,"2019 年逐页 DRD 差值",
            "Improved 减去 Sauvola    ·    正值表示 Improved 失真更大，负值表示 Improved 失真更小")
    style_axis(ax,"y")
    bars=ax.bar(ids,diff,color=[FP if v>0 else COLORS[2] for v in diff],width=.66)
    ax.bar_label(bars,fmt="%+.1f",padding=4,fontsize=9)
    ax.axhline(0,color=INK,lw=1)
    ax.axvline(10.5,color=GRAY,ls="--",lw=.9)
    ax.set_xticks(ids)
    ax.set_xlim(.4,20.6)
    ax.margins(y=.17)
    ax.set_ylabel("DRD 差值")
    for x,label in [(.25,"A 组 · 历史文档"),(.75,"B 组 · 莎草纸")]:
        ax.text(x,-.18,label,transform=ax.transAxes,ha="center",color=GRAY)
    save(fig,out/"03_drd_by_page.png")

def show_panel(ax,data,title,cmap="gray",limit=255):
    ax.imshow(data,cmap=cmap,vmin=0,vmax=limit,interpolation="nearest")
    ax.set_title(title,pad=9,fontsize=12,weight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_color("#CDD9E2")
        edge.set_linewidth(.7)

def plot_process(gray,bg,normalized,final,gt,roi,kernel,threshold,out):
    fig,axes=plt.subplots(1,5,figsize=(15,4.6))
    fig.subplots_adjust(left=.04,right=.96,wspace=.08,top=.72,bottom=.08)
    heading(fig,"污渍区域的背景校正过程",
            f"DIBCO 2017 / 10    ·    背景窗口 {kernel} × {kernel}    ·    归一化后整页 Otsu 阈值 {threshold}    ·    灰度图统一显示范围 0–255")
    panels=[(gray[roi],"原始灰度"),(bg[roi],"估计背景"),
              (normalized[roi],"归一化灰度"),(~final[roi]*255,"后处理后二值图"),
              (~gt[roi]*255,"真实标注")]
    for ax,(data,name) in zip(axes,panels):
        show_panel(ax,data,name)
    save(fig,out/"04_background_process.png")

def rate(errors,total):
    return f"{errors/total:.2%}" if total else "不适用"

def plot_case(year,sample,name,box,gray,gt,masks,detail,out):

    x0,y0,x1,y1=box

    panel_h=min(5.25,3.15*(y1-y0)/(x1-x0))
    height=2*panel_h+3.15
    fig,axes=plt.subplots(2,4,figsize=(14,height))
    fig.subplots_adjust(left=.035,right=.965,top=1-1.72/height,
                        bottom=.68/height,wspace=.08,hspace=.75/panel_h)
    heading(fig,f"{year} / {sample:02d}    {name}",
            f"整页预测后裁剪    ·    左上 ({x0}, {y0})，右下 ({x1}, {y1})    ·    上排为整页 DRD，下排为框内误检率和漏检率")
    show_panel(axes[0,0],gray,"原始灰度")
    show_panel(axes[1,0],~gt,"真实标注",limit=1)

    cmap=ListedColormap(["white","#182A38",FP,FN])
    for col,(method,label) in enumerate(zip(METHODS,NAMES),start=1):
        pred=masks[method]
        drd=float(detail[year,sample,method]["drd"])
        show_panel(axes[0,col],~pred,f"{label}   ·   DRD {drd:.2f}",limit=1)
        fp,fn=pred&~gt,~pred&gt
        codes=np.select([pred&gt,fp,fn],[1,2,3],default=0)
        caption=f"误检 {rate(fp.sum(),(~gt).sum())}   /   漏检 {rate(fn.sum(),gt.sum())}"
        show_panel(axes[1,col],codes,caption,cmap=cmap,limit=3)
    legend=[Patch(color=FP,label="误检 FP(背景判成文字)"),
              Patch(color=FN,label="漏检 FN(文字判成背景)"),
              Patch(color="#182A38",label="正确文字"),Patch(facecolor="white",
                  edgecolor=GRAY,label="正确背景")]
    fig.legend(handles=legend,loc="lower center",ncol=4,frameon=False,
               bbox_to_anchor=(.5,.08/height),fontsize=11)
    save(fig,out/f"case_{year}_{sample:02d}.png")

def generate_cases(project,settings,detail,out):

    from src.common.dataset import load_pair,read_pairs
    from src.improved.improved import improved
    from src.common.metrics import confusion_matrix,evaluate
    from src.otsu.otsu import otsu
    from src.common.postprocess import postprocess
    from src.sauvola.sauvola import sauvola

    folder=project/"dataset"
    pairs={(int(r["year"]),int(r["id"])):r for r in read_pairs(folder)}
    kernel=settings["best_kernel_size"]
    for year,sample,name,box in CASES:
        row=pairs[year,sample]
        gray,gt=load_pair(folder,row,foreground_value=settings["foreground_value"])
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=gray.shape[1] and 0<=y0<y1<=gray.shape[0]):
            raise ValueError(f"{year}/{sample} 的裁剪框越界")
        roi=np.s_[y0:y1,x0:x1]
        raw={}
        raw["otsu"]=otsu(gray)[1]
        raw["sauvola"]=sauvola(gray,**settings["sauvola"])[1]
        raw["improved"],bg,norm,threshold=improved(gray,otsu,kernel_size=kernel)
        masks={}
        for method,mask in raw.items():
            pred=postprocess(mask,**settings["postprocess"])

            record=detail[year,sample,method]
            counts=tuple(int(record[key]) for key in ("tp","fp","tn","fn"))
            if confusion_matrix(pred,gt)!=counts:
                raise ValueError(f"{year}/{sample} {method} 与 per_image.csv 不符")
            scores=evaluate(pred,gt)
            for metric,value in scores.items():
                if not np.isclose(value,float(record[metric]),rtol=1e-9):
                    raise ValueError(f"{year}/{sample} {method} 的 {metric} 与实验记录不符")
            masks[method]=pred[roi].copy()
            if (year,sample,method)==(2017,10,"improved"):
                plot_process(gray,bg,norm,pred,gt,roi,kernel,threshold,out)
        plot_case(year,sample,name,box,gray[roi],gt[roi],masks,detail,out)

def load_results(results):

    for name in ("settings.json","grid_summary.csv","summary.csv","per_image.csv"):
        if not (results/name).is_file():
            raise FileNotFoundError(f"缺少 {results/name}，请先运行 python -m experiments.improved.experiment_c")
    settings=json.loads((results/"settings.json").read_text(encoding="utf-8-sig"))
    grid=read_csv(results/"grid_summary.csv")
    if not grid or sorted(int(r["kernel_size"]) for r in grid)!=sorted(settings["kernel_sizes"]):
        raise ValueError("窗口列表与 settings.json 不一致")

    groups=read_csv(results/"summary.csv")
    summary={(int(r["year"]),r["track"],r["method"]):r for r in groups}
    expected={(y,t,m) for y,t in GROUPS for m in METHODS}
    if len(groups)!=len(expected) or set(summary)!=expected:
        raise ValueError("summary.csv 分组缺失、重复或方法名称错误")

    rows=read_csv(results/"per_image.csv")
    detail={(int(r["year"]),int(r["id"]),r["method"]):r for r in rows}
    keys={(y,i,m) for y in (2017,2019) for i in range(1,21) for m in METHODS}
    if len(rows)!=len(keys) or set(detail)!=keys:
        raise ValueError("per_image.csv 应含两年各 20 张图、每张 3 种算法的记录")
    for (year,sample,method),row in detail.items():
        if year==2019 and row["track"]!=("A" if sample<=10 else "B"):
            raise ValueError(f"2019/{sample} 分组与页码不符")
        if method=="improved" and int(row["kernel_size"])!=settings["best_kernel_size"]:
            raise ValueError(f"{year}/{sample} 背景窗口与 settings.json 不一致")

    best=settings["best_kernel_size"]
    winner=max(grid,key=lambda r:(float(r["f_measure"]),-int(r["kernel_size"])))
    if int(winner["kernel_size"])!=best:
        raise ValueError("窗口汇总与 settings.json 不一致")
    for (year,track,method),row in summary.items():
        group=[v for (y,_,m),v in detail.items() if y==year and m==method
                 and (track=="all" or v["track"]==track)]
        if len(group)!=int(row["count"]):
            raise ValueError("分组样本数与 summary.csv 不一致")
        for key,_,_ in METRICS:
            if not np.isclose(mean(float(v[key]) for v in group),float(row[key])):
                raise ValueError(f"{year} {track} {method} 的 {key} 均值不一致")

    return settings,grid,summary,detail

def main():
    project=Path(__file__).resolve().parents[2]
    results=project/"results"/"improved"
    parser=argparse.ArgumentParser(description="绘制任务 C 的参数曲线、跨年对比和误差图")
    parser.add_argument("--output",type=Path,default=results/"figures",help="输出目录")
    parser.add_argument("--charts-only",action="store_true",help="只生成三张统计图")
    args=parser.parse_args()
    settings,grid,summary,detail=load_results(results)
    out=args.output.resolve()
    configure_plot()
    out.mkdir(parents=True,exist_ok=True)
    plot_grid(grid,settings["best_kernel_size"],out)
    plot_comparison(summary,out)
    plot_drd(detail,out)
    if not args.charts_only:
        generate_cases(project,settings,detail,out)
    print("图表目录",out)

if __name__=="__main__":
    main()
