#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt

def _line(x,y,p,xl,yl):
    plt.figure(figsize=(8,5)); plt.plot(x,y,linewidth=2); plt.xlabel(xl); plt.ylabel(yl); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(p,dpi=300); plt.close()
def _bar(labels,values,p,yl):
    plt.figure(figsize=(8,5)); plt.bar(labels,values); plt.ylabel(yl); plt.tight_layout(); plt.savefig(p,dpi=300); plt.close()

def generate_charts(result_json_path: Path, output_dir: Path):
    with result_json_path.open("r",encoding="utf-8") as f: data=json.load(f)
    enc=data.get("encrypted_subset_results",{}); subsets=enc.get("subsets",{}); difficulty=enc.get("difficulty_groups",{}); single=data.get("single_sample_comparison",{})
    zh=output_dir/"figures_zh"; en=output_dir/"figures_en"; zh.mkdir(parents=True,exist_ok=True); en.mkdir(parents=True,exist_ok=True)
    sizes=sorted([int(k) for k in subsets.keys()]) if subsets else []
    enc_acc=[subsets[str(s)].get("encrypted_accuracy",0.0) for s in sizes] if sizes else []; match=[subsets[str(s)].get("prediction_match_rate",0.0) for s in sizes] if sizes else []; tol=[subsets[str(s)].get("within_tolerance_rate",0.0) for s in sizes] if sizes else []
    plt.figure(figsize=(8,5)); plt.plot(sizes,enc_acc,linewidth=2,label="Encrypted Accuracy"); plt.plot(sizes,match,linewidth=2,label="Prediction Match"); plt.plot(sizes,tol,linewidth=2,label="Within-Tolerance"); plt.xlabel("Subset Size"); plt.ylabel("Rate"); plt.legend(); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(en/"chart_rates_by_subset_en.png",dpi=300); plt.savefig(zh/"chart_rates_by_subset_zh.png",dpi=300); plt.close()
    subset_time=[subsets[str(s)].get("avg_pipeline_time_per_sample_seconds",0.0) for s in sizes] if sizes else []
    _line(sizes,subset_time,en/"chart_time_by_subset_en.png","Subset Size","Avg Time (s/sample)"); _line(sizes,subset_time,zh/"chart_time_by_subset_zh.png","Subset Size","Avg Time (s/sample)")
    subset_max=[subsets[str(s)].get("avg_max_abs_diff",0.0) for s in sizes] if sizes else []; subset_mean=[subsets[str(s)].get("avg_mean_abs_diff",0.0) for s in sizes] if sizes else []
    plt.figure(figsize=(8,5)); plt.plot(sizes,subset_max,linewidth=2,label="Avg Max Abs Diff"); plt.plot(sizes,subset_mean,linewidth=2,label="Avg Mean Abs Diff"); plt.xlabel("Subset Size"); plt.ylabel("Error"); plt.legend(); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(en/"chart_error_by_subset_en.png",dpi=300); plt.savefig(zh/"chart_error_by_subset_zh.png",dpi=300); plt.close()
    if single:
        plain=single.get("plaintext_output",[]); enc_out=single.get("encrypted_output",[]); n=min(len(plain),len(enc_out)); x=list(range(n))
        plt.figure(figsize=(8,5)); plt.plot(x,plain[:n],linewidth=2,label="Plain"); plt.plot(x,enc_out[:n],linewidth=2,label="Encrypted"); plt.xlabel("Class Index"); plt.ylabel("Logit"); plt.legend(); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(en/"chart_single_sample_logits_en.png",dpi=300); plt.savefig(zh/"chart_single_sample_logits_zh.png",dpi=300); plt.close()
    levels=["easy","medium","hard"]; d_acc=[difficulty.get(k,{}).get("encrypted_accuracy",0.0) for k in levels]; d_match=[difficulty.get(k,{}).get("prediction_match_rate",0.0) for k in levels]; d_tol=[difficulty.get(k,{}).get("within_tolerance_rate",0.0) for k in levels]
    plt.figure(figsize=(8,5)); plt.plot(levels,d_acc,linewidth=2,label="Encrypted Accuracy"); plt.plot(levels,d_match,linewidth=2,label="Prediction Match"); plt.plot(levels,d_tol,linewidth=2,label="Within-Tolerance"); plt.xlabel("Difficulty"); plt.ylabel("Rate"); plt.legend(); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(en/"chart_difficulty_rates_en.png",dpi=300); plt.savefig(zh/"chart_difficulty_rates_zh.png",dpi=300); plt.close()
    d_drop=[difficulty.get(k,{}).get("avg_confidence_drop",0.0) for k in levels]; _bar(levels,d_drop,en/"chart_confidence_drop_en.png","Mean Confidence Drop"); _bar(levels,d_drop,zh/"chart_confidence_drop_zh.png","Mean Confidence Drop")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--result-json",default="experiments/_testC/result/c_optimized_results.json"); p.add_argument("--output-dir",default="experiments/_testC/result"); a=p.parse_args(); generate_charts(Path(a.result_json),Path(a.output_dir))

if __name__ == "__main__":
    main()
