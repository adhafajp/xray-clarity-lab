"""Reproducible *classical* filtering benchmark.

Independent image-level quality records are NOT duplicated across timing repeats.
DICOM/unknown-provenance examples are excluded by default. Use --include-extra
only after verifying their provenance and redistribution terms.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.filters import run_all_methods, apply_median_filter, apply_bilateral_filter, apply_clahe
from src.metrics import evaluate_enhancement
from src.advanced import combined_pipeline, supplemental_metrics
from src.noise import apply_noise

WARMUP_RUNS=1
MEASURED_RUNS=5

def image_paths(data_dir:Path, include_extra:bool)->list[Path]:
    paths=sorted(p for p in data_dir.glob("sample_xray_*.png") if p.is_file())
    if include_extra:
        paths+=sorted(p for p in data_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg") and p.is_file())
    return paths

def scenarios(multilevel:bool):
    if multilevel:
        return [(f"Gaussian (sigma={x})","gaussian",float(x)) for x in (5,10,20,30,40)] + [
            (f"Salt-and-Pepper ({int(x*100)}%)","salt_pepper",x) for x in (.01,.03,.05,.10,.15)]
    return [("Gaussian (sigma=20)","gaussian",20.0),("Salt-and-Pepper (5%)","salt_pepper",.05)]

def methods(image:np.ndarray, include_pipeline=False):
    m=run_all_methods(image)
    if include_pipeline:
        for name in ("Median → CLAHE","Bilateral → CLAHE"):
            out,ms=combined_pipeline(image,name)
            m[name]={"image":out,"elapsed_ms":ms}
    return m

def timing_call(img:np.ndarray,name:str):
    if name=="Median Filter":return apply_median_filter(img)
    if name=="Bilateral Filter":return apply_bilateral_filter(img)
    if name=="CLAHE":return apply_clahe(img)
    if name in ("Median → CLAHE","Bilateral → CLAHE"):
        return combined_pipeline(img,name)
    raise ValueError(name)

def save_grid(ref,noisy,outs,mm,title,out_path):
    items=[("Asli",ref,None),("Berderau",noisy,mm["Citra Berderau"])] + [(k,v["image"],mm[k]) for k,v in outs.items()]
    fig, axes=plt.subplots(1,len(items),figsize=(3.2*len(items),3.6),dpi=120)
    for ax,(label,img,m) in zip(axes,items):
        ax.imshow(img,cmap="gray",vmin=0,vmax=255);ax.axis("off")
        ax.set_title(label if m is None else f"{label}\nPSNR {m['PSNR (dB)']:.2f} dB\nSSIM {m['SSIM']:.3f}",fontsize=9)
    fig.suptitle(title,fontsize=11);fig.tight_layout();fig.savefig(out_path,bbox_inches="tight");plt.close(fig)

def save_chart(summary:pd.DataFrame,path:Path):
    scenarios_unique=list(summary["Skenario"].unique())
    fig,axes=plt.subplots(len(scenarios_unique),2,figsize=(13,3.8*len(scenarios_unique)),dpi=120,squeeze=False)
    for i,s in enumerate(scenarios_unique):
        sub=summary[summary["Skenario"]==s]
        for j,col in enumerate(("PSNR_mean","SSIM_mean")):
            vals=sub[col].to_numpy()
            axes[i,j].bar(range(len(sub)),vals,color="#6954e8")
            axes[i,j].set_xticks(range(len(sub)),sub["Metode"],rotation=25,ha="right",fontsize=8)
            axes[i,j].set_title(f"{s} — {col.split('_')[0]}")
            axes[i,j].grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(path,bbox_inches="tight");plt.close(fig)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multilevel",action="store_true",help="5 Gaussian + 5 impuls levels")
    parser.add_argument("--include-extra",action="store_true",help="Include JPG whose provenance must be verified")
    parser.add_argument("--pipelines",action="store_true",help="Also benchmark two denoise→CLAHE pipelines")
    parser.add_argument("--repeats",type=int,default=MEASURED_RUNS)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"results")
    args=parser.parse_args(argv)
    if not 1<=args.repeats<=100:
        parser.error("repeats harus 1..100")
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    files=image_paths(ROOT/"data"/"sample_xray",args.include_extra)
    if not files:parser.error("Tidak ada gambar sintetis yang dapat diuji")
    quality_rows=[]; timing_rows=[];first_grid=set()
    for sc,n_type,lv in scenarios(args.multilevel):
        for path in files:
            ref=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if ref is None:continue
            noisy=apply_noise(ref,noise_type=n_type,intensity=lv,seed=args.seed)
            outputs=methods(noisy,args.pipelines)
            mm={"Citra Berderau":evaluate_enhancement(ref,noisy,0.0)}
            mm.update({name:evaluate_enhancement(ref, item["image"],0.0) for name,item in outputs.items()})
            for name,img in [("Citra Berderau",noisy)]+[(n,v["image"]) for n,v in outputs.items()]:
                quality_rows.append({"Skenario":sc,"Citra":path.name,"Metode":name,
                                     "Seed":args.seed,"Tingkat Derau":lv,
                                     **{k:v for k,v in mm[name].items() if k != "Waktu (ms)"},
                                     **supplemental_metrics(ref,img)})
            for name in outputs:
                for _ in range(WARMUP_RUNS):timing_call(noisy,name)
                for i in range(args.repeats):
                    _,elapsed=timing_call(noisy,name)
                    timing_rows.append({"Skenario":sc,"Citra":path.name,"Metode":name,
                                        "Pengulangan":i+1,"Waktu (ms)":round(elapsed,6)})
            if sc not in first_grid and not args.multilevel:
                save_grid(ref,noisy,outputs,mm,sc,out/f"comparison_grid_{n_type}.png")
                first_grid.add(sc)
    q=pd.DataFrame(quality_rows);t=pd.DataFrame(timing_rows)
    q.to_csv(out/"benchmark_detail.csv",index=False)
    t.to_csv(out/"benchmark_timing.csv",index=False)
    # Average timing *within each image*, then across independent images.
    t_per_image=t.groupby(["Skenario","Citra","Metode"],as_index=False)["Waktu (ms)"].agg(["mean","std"]).reset_index()
    t_per_image.to_csv(out/"benchmark_timing_per_image.csv",index=False)
    group_cols=["Skenario","Metode"]
    stats=q.groupby(group_cols,sort=False)[["PSNR (dB)","SSIM","MSE","Kontras RMS","Entropi (bit)","Tenengrad","Korelasi Tepi"]].agg(["mean","std"])
    stats.columns=[f"{a.split(' ')[0]}_{b}" for a,b in stats.columns]
    summary=stats.reset_index()
    tp=t_per_image.groupby(group_cols,sort=False)["mean"].agg(["mean","std"]).reset_index().rename(columns={"mean":"Waktu_mean","std":"Waktu_std"})
    summary=summary.merge(tp,on=group_cols,how="left")
    summary["Jumlah_Citra"]=len(files)
    summary=summary.round(5)
    summary.to_csv(out/"benchmark_summary.csv",index=False)
    if not args.multilevel:save_chart(summary,out/"metrics_chart.png")
    manifest={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"python":sys.version.split()[0],
              "os":platform.platform(),"cpu":platform.processor() or "unknown",
              "logical_cpu_count":os.cpu_count(),"opencv":cv2.__version__,
              "numpy":np.__version__,"pandas":pd.__version__,"matplotlib":matplotlib.__version__,
              "seed":args.seed,"repeats":args.repeats,"warmup":WARMUP_RUNS,
              "multilevel":args.multilevel,"include_extra":args.include_extra,
              "pipelines":args.pipelines,"image_count":len(files),"images":{
                  p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              "disclaimer":"Unknown-provenance JPG excluded unless --include-extra; no clinical validation."}
    (out/"experiment_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Quality records: {len(q)}, timing records: {len(t)}, images: {len(files)}")
    print(summary.to_string(index=False))
    return summary

if __name__=="__main__":main()
