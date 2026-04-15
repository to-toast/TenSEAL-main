#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    base = Path(__file__).resolve().parent
    with (base / "cifar10_history.json").open("r", encoding="utf-8") as f: data = json.load(f)
    epochs = data.get("epochs", [])
    x = [e.get("epoch", i + 1) for i, e in enumerate(epochs)]
    train_acc = [e.get("train_accuracy", 0.0) for e in epochs]; test_acc = [e.get("test_accuracy", 0.0) for e in epochs]
    train_loss = [e.get("train_loss", 0.0) for e in epochs]; test_loss = [e.get("test_loss", 0.0) for e in epochs]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(x, train_acc, linewidth=2); axes[0, 0].plot(x, test_acc, linewidth=2); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Accuracy"); axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].plot(x, train_loss, linewidth=2); axes[0, 1].plot(x, test_loss, linewidth=2); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Loss"); axes[0, 1].grid(True, alpha=0.3)
    gap = [a - b for a, b in zip(train_acc, test_acc)]; axes[1, 0].plot(x, gap, linewidth=2); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("Accuracy Gap"); axes[1, 0].grid(True, alpha=0.3)
    gain = [v - train_acc[0] for v in train_acc] if train_acc else []; axes[1, 1].plot(x, gain, linewidth=2); axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_ylabel("Cumulative Gain"); axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(base / "cifar10_training_summary.png", dpi=300); plt.close(fig)

    summary = data.get("summary", {})
    labels = ["best_test_acc", "final_test_acc", "final_test_loss", "total_train_time_s"]
    values = [summary.get("best_test_accuracy", 0.0), summary.get("final_test_accuracy", 0.0), summary.get("final_test_loss", 0.0), summary.get("total_training_time_seconds", 0.0)]
    plt.figure(figsize=(8, 5)); plt.bar(labels, values); plt.ylabel("Value"); plt.tight_layout(); plt.savefig(base / "cifar10_training_stats.png", dpi=300); plt.close()

if __name__ == "__main__":
    main()
