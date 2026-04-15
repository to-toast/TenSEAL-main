#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument("--csv",default="experiments/_testCNN/train/CNN/tenseal_models/comparison_output/comparison_results.csv"); p.add_argument("--output-dir",default="experiments/_testCNN/train/CNN/tenseal_models/comparison_output"); a=p.parse_args()
    csv_path=Path(a.csv); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(csv_path)
    fig,axes=plt.subplots(2,2,figsize=(12,8)); x=df["class"].astype(int)
    axes[0,0].plot(x,df["plaintext"],linewidth=2,label="Plain"); axes[0,0].plot(x,df["encrypted"],linewidth=2,label="Encrypted"); axes[0,0].set_xlabel("Class"); axes[0,0].set_ylabel("Logit"); axes[0,0].legend(); axes[0,0].grid(True,alpha=0.3)
    axes[0,1].bar(x,df["abs_diff"]); axes[0,1].set_xlabel("Class"); axes[0,1].set_ylabel("Abs Diff")
    axes[1,0].scatter(df["plaintext"],df["encrypted"]); axes[1,0].set_xlabel("Plain"); axes[1,0].set_ylabel("Encrypted"); axes[1,0].grid(True,alpha=0.3)
    axes[1,1].hist(df["rel_diff_percent"],bins=20); axes[1,1].set_xlabel("Relative Diff (%)"); axes[1,1].set_ylabel("Count")
    fig.tight_layout(); fig.savefig(out/"inference_comparison_plots.png",dpi=150); plt.close(fig)
    plt.figure(figsize=(8,5)); plt.hist(df["rel_diff_percent"],bins=20); plt.xlabel("Relative Diff (%)"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(out/"relative_diff_histogram.png",dpi=150); plt.close()
    with (out/"summary_stats.txt").open("w",encoding="utf-8") as f:
        f.write(f"num_classes: {len(df)}\n"); f.write(f"mean_abs_diff: {df['abs_diff'].mean()}\n"); f.write(f"max_abs_diff: {df['abs_diff'].max()}\n"); f.write(f"mean_rel_diff_percent: {df['rel_diff_percent'].mean()}\n")

if __name__ == "__main__":
    main()
