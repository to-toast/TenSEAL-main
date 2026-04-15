#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    base=Path(__file__).resolve().parent; json_path=base/"2_ckks_evaluation"/"route_b_ckks_results.json"; fig_dir=base/"figures"; fig_dir.mkdir(parents=True,exist_ok=True)
    with json_path.open("r",encoding="utf-8") as f: data=json.load(f)
    enc=data.get("encrypted_subset_results",{}); overall=enc.get("overall",{}); subsets=enc.get("subsets",{}); difficulty=enc.get("difficulty_groups",{}); details=enc.get("details",[])
    sizes=sorted([int(k) for k in subsets.keys()]) if subsets else []; acc=[subsets[str(s)].get("encrypted_accuracy",0.0) for s in sizes] if sizes else []
    plt.figure(figsize=(8,5)); plt.plot(sizes,acc,linewidth=2); plt.xlabel("Subset Size"); plt.ylabel("Encrypted Accuracy"); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(fig_dir/"accuracy_vs_samples.png",dpi=300); plt.close()
    groups=["easy","medium","hard"]; g_acc=[difficulty.get(g,{}).get("encrypted_accuracy",0.0) for g in groups]
    plt.figure(figsize=(8,5)); plt.bar(groups,g_acc); plt.ylabel("Encrypted Accuracy"); plt.tight_layout(); plt.savefig(fig_dir/"difficulty_groups_accuracy.png",dpi=300); plt.close()
    e_labels=["avg_max_abs_diff","avg_mean_abs_diff","avg_rmse"]; e_vals=[overall.get(k,0.0) for k in e_labels]
    plt.figure(figsize=(8,5)); plt.bar(e_labels,e_vals); plt.ylabel("Error"); plt.tight_layout(); plt.savefig(fig_dir/"error_metrics.png",dpi=300); plt.close()
    t_labels=["pipeline","encryption","encrypted_conv","post_conv_plain"]; t_vals=[overall.get("avg_pipeline_time_per_sample_seconds",0.0),overall.get("avg_encryption_time_seconds",0.0),overall.get("avg_encrypted_conv_stage_time_seconds",0.0),overall.get("avg_post_conv_plain_stage_time_seconds",0.0)]
    plt.figure(figsize=(8,5)); plt.bar(t_labels,t_vals); plt.ylabel("Time (s)"); plt.tight_layout(); plt.savefig(fig_dir/"time_breakdown.png",dpi=300); plt.close()
    cg_labels=["avg_confidence_drop","avg_gap_ratio"]; cg_vals=[overall.get("avg_confidence_drop",0.0),overall.get("avg_gap_ratio",0.0)]
    plt.figure(figsize=(8,5)); plt.bar(cg_labels,cg_vals); plt.ylabel("Value"); plt.tight_layout(); plt.savefig(fig_dir/"confidence_gap.png",dpi=300); plt.close()
    if details:
        x=list(range(len(details))); y=[d.get("max_abs_diff",0.0) for d in details]
        plt.figure(figsize=(8,5)); plt.plot(x,y,linewidth=1.5); plt.xlabel("Sample Index"); plt.ylabel("Max Abs Diff"); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(fig_dir/"sample_error_distribution.png",dpi=300); plt.close()
    pm=[subsets[str(s)].get("prediction_match_rate",0.0) for s in sizes] if sizes else []
    plt.figure(figsize=(8,5)); plt.plot(sizes,pm,linewidth=2); plt.xlabel("Subset Size"); plt.ylabel("Prediction Match Rate"); plt.grid(True,alpha=0.3); plt.tight_layout(); plt.savefig(fig_dir/"prediction_match_rate.png",dpi=300); plt.close()

if __name__ == "__main__":
    main()
