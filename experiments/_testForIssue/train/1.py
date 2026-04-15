#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load_data(base: Path):
    candidates=[base.parent/"result"/"c_optimized_results.json",Path("experiments/_testAll/result/_all/2_ckks_evaluation/route_b_ckks_results.json")]
    for p in candidates:
        if p.exists():
            with p.open("r",encoding="utf-8") as f: return json.load(f)
    raise FileNotFoundError("No CKKS result json found")

def main():
    base=Path(__file__).resolve().parent; out=base.parent/"result"; out.mkdir(parents=True,exist_ok=True)
    data=load_data(base); enc=data.get("encrypted_subset_results",{}); overall=enc.get("overall",{}); subsets=enc.get("subsets",{}); difficulty=enc.get("difficulty_groups",{})
    labels=["encrypted_accuracy","prediction_match_rate","within_tolerance_rate"]; vals=[overall.get(k,0.0) for k in labels]
    plt.figure(figsize=(8,5)); plt.bar(labels,vals); plt.ylabel("Rate"); plt.tight_layout(); plt.savefig(out/"classification_performance.png",dpi=300); plt.close()
    e_labels=["avg_max_abs_diff","avg_mean_abs_diff","avg_rmse"]; e_vals=[overall.get(k,0.0) for k in e_labels]
    plt.figure(figsize=(8,5)); plt.bar(e_labels,e_vals); plt.ylabel("Error"); plt.tight_layout(); plt.savefig(out/"numerical_error_analysis.png",dpi=300); plt.close()
    sizes=sorted([int(k) for k in subsets.keys()]) if subsets else []; s_acc=[subsets[str(s)].get("encrypted_accuracy",0.0) for s in sizes] if sizes else []
    plt.figure(figsize=(8,5)); plt.plot(sizes,s_acc,linewidth=2); plt.xlabel("Subset Size"); plt.ylabel("Encrypted Accuracy"); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(out/"sample_size_impact.png",dpi=300); plt.close()
    groups=["easy","medium","hard"]; g_vals=[difficulty.get(g,{}).get("within_tolerance_rate",0.0) for g in groups]
    plt.figure(figsize=(8,5)); plt.bar(groups,g_vals); plt.ylabel("Within-Tolerance Rate"); plt.tight_layout(); plt.savefig(out/"difficulty_analysis.png",dpi=300); plt.close()
    t_labels=["pipeline","encryption","encrypted_conv","post_conv_plain"]; t_vals=[overall.get("avg_pipeline_time_per_sample_seconds",0.0),overall.get("avg_encryption_time_seconds",0.0),overall.get("avg_encrypted_conv_stage_time_seconds",0.0),overall.get("avg_post_conv_plain_stage_time_seconds",0.0)]
    plt.figure(figsize=(8,5)); plt.bar(t_labels,t_vals); plt.ylabel("Time (s)"); plt.tight_layout(); plt.savefig(out/"time_performance_analysis.png",dpi=300); plt.close()
    p_labels=["num_samples","encrypted_accuracy","within_tolerance_rate","avg_rmse"]; p_vals=[overall.get("num_samples",0),overall.get("encrypted_accuracy",0.0),overall.get("within_tolerance_rate",0.0),overall.get("avg_rmse",0.0)]
    plt.figure(figsize=(8,5)); plt.bar(p_labels,p_vals); plt.ylabel("Value"); plt.tight_layout(); plt.savefig(out/"performance_summary.png",dpi=300); plt.close()
    with (out/"performance_summary.txt").open("w",encoding="utf-8") as f:
        for k in sorted(overall.keys()): f.write(f"{k}: {overall[k]}\n")

if __name__ == "__main__":
    main()
