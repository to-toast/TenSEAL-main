#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def _plot_bar(labels, values, out_path: Path, ylabel: str):
    plt.figure(figsize=(8, 5)); plt.bar(labels, values); plt.ylabel(ylabel); plt.tight_layout(); plt.savefig(out_path, dpi=300); plt.close()

def main():
    base = Path(__file__).resolve().parent
    result_dir = base.parent / "result"; result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "c_optimized_results.json").open("r", encoding="utf-8") as f: data = json.load(f)
    enc = data.get("encrypted_subset_results", {}); overall = enc.get("overall", {}); subsets = enc.get("subsets", {})
    _plot_bar(["within_tolerance_rate"], [overall.get("within_tolerance_rate", 0.0)], result_dir / "tolerance_rate_plot.png", "Rate")
    err_labels = ["avg_max_abs_diff", "avg_mean_abs_diff", "avg_rmse"]; err_vals = [overall.get(k, 0.0) for k in err_labels]
    _plot_bar(err_labels, err_vals, result_dir / "error_metrics_plot.png", "Error")
    time_labels = ["avg_pipeline_time", "avg_encryption", "avg_encrypted_conv", "avg_post_conv_plain"]
    time_vals = [overall.get("avg_pipeline_time_per_sample_seconds", 0.0), overall.get("avg_encryption_time_seconds", 0.0), overall.get("avg_encrypted_conv_stage_time_seconds", 0.0), overall.get("avg_post_conv_plain_stage_time_seconds", 0.0)]
    _plot_bar(time_labels, time_vals, result_dir / "inference_time_plot.png", "Time (s)")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].bar(err_labels, err_vals); axes[0, 1].bar(time_labels, time_vals); axes[1, 0].bar(["within_tolerance_rate"], [overall.get("within_tolerance_rate", 0.0)])
    subset_sizes = sorted([int(k) for k in subsets.keys()]) if subsets else []
    subset_times = [subsets[str(k)].get("avg_pipeline_time_per_sample_seconds", 0.0) for k in subset_sizes] if subset_sizes else []
    axes[1, 1].plot(subset_sizes, subset_times, linewidth=2); axes[1, 1].set_xlabel("Subset Size"); axes[1, 1].set_ylabel("Avg Time (s/sample)"); axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(result_dir / "comprehensive_metrics_plot.png", dpi=300); plt.close(fig)

    subset_csv = result_dir / "subset_metrics.csv"
    if subset_csv.exists():
        df = pd.read_csv(subset_csv)
        if "subset_size" in df.columns and "within_tolerance_rate" in df.columns:
            plt.figure(figsize=(8, 5)); plt.plot(df["subset_size"], df["within_tolerance_rate"], linewidth=2); plt.xlabel("Subset Size"); plt.ylabel("Within-Tolerance Rate"); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(result_dir / "chebyshev_comparison_plot.png", dpi=300); plt.close()

if __name__ == "__main__":
    main()
