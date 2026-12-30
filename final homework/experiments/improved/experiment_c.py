import csv
import json
from pathlib import Path
from statistics import mean

KERNELS=(15,31,51,71,101)
SAUVOLA={"window_size":51,"k":0.2,"r":128.0}
POST={"min_area":3,"close_size":3}
METRICS=("f_measure","psnr","drd")

def get_pairs(dataset_dir,year):
    from src.common.dataset import read_pairs
    rows=read_pairs(dataset_dir,year=year)
    if len(rows)!=20 or len({row["id"] for row in rows})!=20:
        raise ValueError(f"{year}年应有20条编号互不重复的记录,请检查")
    for row in rows:
        for key in ("image","gt"):
            path = dataset_dir/row[key]
            if not path.is_file():
                raise FileNotFoundError(path)
    return rows

def score(row,method,mask,gt,kernel_size=None,threshold=None):
    from src.common.metrics import confusion_matrix,evaluate
    from src.common.postprocess import postprocess
    prediction=postprocess(mask,**POST)
    tp,fp,tn,fn=confusion_matrix(prediction,gt)
    return{
        "year":int(row["year"]),"track":row["track"],"id":row["id"],
        "method":method,"kernel_size":kernel_size,"threshold":threshold,
        "tp":tp,"fp":fp,"tn":tn,"fn":fn,
        "fpr":fp/(fp+tn) if fp+tn else None,
        "fnr":fn/(fn+tp) if fn+tp else None,
        **evaluate(prediction,gt),
    }

def average_scores(records):
    return {key:mean(float(row[key]) for row in records) for key in METRICS}

def run_grid_search(dataset_dir):
    from src.common.dataset import load_pair
    from src.improved.improved import improved
    from src.otsu.otsu import otsu

    grid=[]
    for row in get_pairs(dataset_dir,2017):
        gray,gt=load_pair(dataset_dir,row,foreground_value=0)
        for size in KERNELS:
            mask,_,_,threshold=improved(gray,otsu,kernel_size=size)
            grid.append(score(row,"improved",mask,gt,size,threshold))
        print(f"调参 2017/{row['id']}完成",flush=True)
    return grid

def select_best_kernel(grid):
    if any(row["year"]!=2017 for row in grid):
        raise ValueError("调参中混入了其他年份")
    summary=[]
    for size in KERNELS:
        group=[row for row in grid if row["kernel_size"]==size]
        if len(group)!=20 or len({row["id"] for row in group})!=20:
            raise ValueError(f"窗口{size}的调参记录缺失或重复")
        summary.append({"kernel_size":size,**average_scores(group)})
    best=max(summary,key=lambda row:(row["f_measure"],-row["kernel_size"]))
    return best["kernel_size"],summary

def run_comparison(dataset_dir,year,best_size):
    from src.common.dataset import load_pair
    from src.improved.improved import improved
    from src.otsu.otsu import otsu
    from src.sauvola.sauvola import sauvola

    records=[]
    for row in get_pairs(dataset_dir,year):
        gray,gt=load_pair(dataset_dir,row,foreground_value=0)
        threshold,mask=otsu(gray)
        records.append(score(row,"otsu",mask,gt,threshold=threshold))
        
        threshold_map,mask=sauvola(gray,**SAUVOLA)
        del threshold_map
        records.append(score(row,"sauvola",mask,gt))
        mask,_,_,threshold=improved(gray,otsu,kernel_size=best_size)
        records.append(score(row,"improved",mask,gt,best_size,threshold))
        print(f"对比{year}/{row['id']}完成",flush=True)
    return records

def summarize(records):
    result=[]
    for year,track in [(2017,"all"),(2019,"all"),(2019,"A"),(2019,"B")]:
        for method in ("otsu","sauvola","improved"):
            group=[
                row for row in records
                if row["year"]==year and row["method"]==method and (track =="all" or row["track"]==track)
            ]
            if len(group)!=(20 if track=="all" else 10):
                raise ValueError(f"请核对{year}{track}{method}的样本数量")
            result.append({"year":year,"track":track,"method":method,"count":len(group),**average_scores(group)})
    return result

def save_result(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    PROJECT_DIR=Path(__file__).resolve().parents[2]
    DATASET_DIR=PROJECT_DIR/"dataset"
    OUTPUT_DIR=PROJECT_DIR/"results"/"improved"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    grid=run_grid_search(DATASET_DIR)
    best_size,grid_summary=select_best_kernel(grid)
    save_result(OUTPUT_DIR/"grid_2017.csv",grid)
    save_result(OUTPUT_DIR/"grid_summary.csv",grid_summary)
    print(f"最优背景估计窗口:{best_size}")

    settings={
        "tuning_year":2017,
        "test_year":2019,
        "foreground_value":0,
        "kernel_sizes":KERNELS,
        "best_kernel_size":best_size,
        "selection":"maximum mean F-measure",
        "sauvola":SAUVOLA,
        "postprocess":POST
    }
    with(OUTPUT_DIR/"settings.json").open("w",encoding="utf-8") as file:
        json.dump(settings,file,indent=4,ensure_ascii=False)

    records_2017=run_comparison(DATASET_DIR,2017,best_size)
    records_2019=run_comparison(DATASET_DIR,2019,best_size)
    records=records_2017+records_2019
    summary=summarize(records)
    save_result(OUTPUT_DIR/"per_image.csv",records)
    save_result(OUTPUT_DIR/"summary.csv",summary)
    for row in summary:
        print(
            f"{row['year']} {row['track']} {row['method']}"
            f"F-measure={row['f_measure']:.4f}"
            f"PSNR={row['psnr']:.4f}"
            f"DRD={row['drd']:.4f}"
        )
    print(f"实验完成,结果保存至:{OUTPUT_DIR}")

if __name__=="__main__":
    main()