#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import matplotlib.pyplot as plt

def _line(x, y, out_path: Path, ylabel: str):
    plt.figure(figsize=(8, 5)); plt.plot(x, y, linewidth=2); plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(out_path, dpi=300); plt.close()

def main():
    base = Path(__file__).resolve().parent
    result_dir = base.parent / "result"; result_dir.mkdir(parents=True, exist_ok=True)
    with (base / "b2_history.json").open("r", encoding="utf-8") as f: b2 = json.load(f)
    ep = b2.get("epochs", [])
    x = [e.get("epoch", i + 1) for i, e in enumerate(ep)]
    train_acc = [e.get("train_accuracy", 0.0) for e in ep]; test_acc = [e.get("test_accuracy", 0.0) for e in ep]
    train_loss = [e.get("train_loss", 0.0) for e in ep]; test_loss = [e.get("test_loss", 0.0) for e in ep]
    inf_ms = [e.get("avg_test_inference_time_per_sample_ms", 0.0) for e in ep]; epoch_time = [e.get("epoch_time_seconds", 0.0) for e in ep]; lr = [e.get("learning_rate", 0.0) for e in ep]

    plt.figure(figsize=(8, 5)); plt.plot(x, train_acc, linewidth=2, label="train"); plt.plot(x, test_acc, linewidth=2, label="test"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(result_dir / "accuracy.png", dpi=300); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(x, train_loss, linewidth=2, label="train"); plt.plot(x, test_loss, linewidth=2, label="test"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(result_dir / "training_loss.png", dpi=300); plt.close()
    _line(x, inf_ms, result_dir / "inference_time.png", "Inference Time (ms/sample)")
    _line(x, epoch_time, result_dir / "epoch_time.png", "Epoch Time (s)")
    _line(x, lr, result_dir / "learning_rate.png", "Learning Rate")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(x, train_acc, linewidth=2); axes[0, 0].plot(x, test_acc, linewidth=2); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Accuracy"); axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].plot(x, train_loss, linewidth=2); axes[0, 1].plot(x, test_loss, linewidth=2); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Loss"); axes[0, 1].grid(True, alpha=0.3)
    axes[1, 0].plot(x, inf_ms, linewidth=2); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("Inference Time (ms/sample)"); axes[1, 0].grid(True, alpha=0.3)
    axes[1, 1].plot(x, epoch_time, linewidth=2); axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_ylabel("Epoch Time (s)"); axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(result_dir / "b2_training_summary.png", dpi=300); plt.close(fig)

    summary = b2.get("summary", {})
    labels = ["best_test_acc", "final_test_acc", "final_test_loss", "avg_test_inf_ms"]
    values = [summary.get("best_test_accuracy", 0.0), summary.get("final_test_accuracy", 0.0), summary.get("final_test_loss", 0.0), summary.get("final_avg_test_inference_time_per_sample_ms", 0.0)]
    plt.figure(figsize=(8, 5)); plt.bar(labels, values); plt.ylabel("Value"); plt.tight_layout(); plt.savefig(result_dir / "b2_training_stats.png", dpi=300); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(x, test_acc, linewidth=2); plt.xlabel("Epoch"); plt.ylabel("Test Accuracy"); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(result_dir / "b2_accuracy_comparison.png", dpi=300); plt.close()

    a_path = base.parent.parent / "_testA" / "train" / "a_group_history.json"
    if a_path.exists():
        with a_path.open("r", encoding="utf-8") as f: a_hist = json.load(f)
        a_ep = a_hist.get("epochs", [])
        xa = [e.get("epoch", i + 1) for i, e in enumerate(a_ep)]; ya = [e.get("test_accuracy", 0.0) for e in a_ep]
        plt.figure(figsize=(8, 5)); plt.plot(xa, ya, linewidth=2, label="A ReLU"); plt.plot(x, test_acc, linewidth=2, label="B2 Square"); plt.xlabel("Epoch"); plt.ylabel("Test Accuracy"); plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(result_dir / "relu_vs_square_comparison.png", dpi=300); plt.close()

if __name__ == "__main__":
    main()
