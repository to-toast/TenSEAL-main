#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    base = Path(__file__).resolve().parent
    result_dir = base.parent / "result"; result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "b1_results.json").open("r", encoding="utf-8") as f: data = json.load(f)
    relu = data.get("relu_model_metrics", {}); square = data.get("square_replaced_model_metrics", {}); comp = data.get("comparison", {})
    labels = ["accuracy", "loss", "avg_inf_ms"]
    relu_vals = [relu.get("accuracy", 0.0), relu.get("loss", 0.0), relu.get("avg_inference_time_per_sample_ms", 0.0)]
    square_vals = [square.get("accuracy", 0.0), square.get("loss", 0.0), square.get("avg_inference_time_per_sample_ms", 0.0)]

    x = range(len(labels)); width = 0.35
    plt.figure(figsize=(9, 5)); plt.bar([i - width / 2 for i in x], relu_vals, width=width, label="ReLU"); plt.bar([i + width / 2 for i in x], square_vals, width=width, label="Square"); plt.xticks(list(x), labels); plt.ylabel("Value"); plt.legend(); plt.tight_layout(); plt.savefig(result_dir / "relu_vs_square_comparison.png", dpi=300); plt.close()
    d_labels = ["accuracy_drop", "loss_increase", "inf_time_diff_ms"]; d_vals = [comp.get("accuracy_drop", 0.0), comp.get("loss_increase", 0.0), comp.get("avg_inference_time_difference_ms", 0.0)]
    plt.figure(figsize=(9, 5)); plt.bar(d_labels, d_vals); plt.ylabel("Delta"); plt.tight_layout(); plt.savefig(result_dir / "relu_vs_square_detailed_stats.png", dpi=300); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(labels, relu_vals, linewidth=2, label="ReLU"); plt.plot(labels, square_vals, linewidth=2, label="Square"); plt.ylabel("Value"); plt.legend(); plt.tight_layout(); plt.savefig(result_dir / "relu_vs_square_impact_visualization.png", dpi=300); plt.close()

if __name__ == "__main__":
    main()
