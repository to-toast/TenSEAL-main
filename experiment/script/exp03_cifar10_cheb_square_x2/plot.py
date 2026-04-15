from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from model import default_result_root


def load_history(result_dir: Path) -> dict:
    history_path = result_dir / "history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"缺少训练历史文件: {history_path}")
    with history_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_metrics(result_dir: Path) -> dict | None:
    metrics_path = result_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_training_curves(result_dir: Path, history: dict) -> None:
    epochs = [item["epoch"] for item in history["epochs"]]
    train_loss = [item["train_loss"] for item in history["epochs"]]
    test_loss = [item["test_loss"] for item in history["epochs"]]
    train_acc = [item["train_accuracy"] for item in history["epochs"]]
    test_acc = [item["test_accuracy"] for item in history["epochs"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss", linewidth=2)
    axes[0].plot(epochs, test_loss, label="Test Loss", linewidth=2)
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, test_acc, label="Test Accuracy", linewidth=2)
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(result_dir / "training_curves.png", dpi=220)
    plt.close(fig)


def plot_timing(result_dir: Path, history: dict) -> None:
    epochs = [item["epoch"] for item in history["epochs"]]
    epoch_seconds = [item["epoch_time_seconds"] for item in history["epochs"]]
    inference_ms = [item["avg_test_inference_time_per_sample_ms"] for item in history["epochs"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(epochs, epoch_seconds, color="#2a6f97")
    axes[0].set_title("Epoch Time")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(epochs, inference_ms, marker="o", color="#d62828", linewidth=2)
    axes[1].set_title("Avg Test Inference Time")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Milliseconds / sample")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(result_dir / "timing_curves.png", dpi=220)
    plt.close(fig)


def plot_summary(result_dir: Path, history: dict, metrics: dict | None) -> None:
    summary = history["summary"]
    experiment_name = history.get("experiment", result_dir.name)
    labels = ["Best Test Acc", "Final Test Acc", "Final Loss"]
    values = [
        summary["best_test_accuracy"],
        summary["final_test_accuracy"],
        summary["final_test_loss"],
    ]
    colors = ["#3a86ff", "#8338ec", "#fb5607"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(labels, values, color=colors)
    ax.set_title(f"{experiment_name} Summary")
    ax.grid(axis="y", alpha=0.3)
    for idx, value in enumerate(values):
        ax.text(idx, value, f"{value:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(result_dir / "summary_metrics.png", dpi=220)
    plt.close(fig)

    report_lines = [
        f"# {experiment_name} 实验摘要",
        "",
        f"- 最佳测试准确率: {summary['best_test_accuracy']:.4f}",
        f"- 最终测试准确率: {summary['final_test_accuracy']:.4f}",
        f"- 最终测试损失: {summary['final_test_loss']:.4f}",
        f"- 总训练时间: {summary['total_training_time_seconds']:.2f} 秒",
    ]
    if metrics is not None:
        report_lines.append(f"- 独立评估准确率: {metrics['test_accuracy']:.4f}")
        report_lines.append(f"- 独立评估损失: {metrics['test_loss']:.4f}")
    (result_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 Cheb+Square x2 绘图脚本")
    parser.add_argument("--result_dir", type=str, default=str(default_result_root()))
    args = parser.parse_args()

    output_dir = Path(args.result_dir)
    history_data = load_history(output_dir)
    metrics_data = load_metrics(output_dir)
    plot_training_curves(output_dir, history_data)
    plot_timing(output_dir, history_data)
    plot_summary(output_dir, history_data, metrics_data)
    print(f"plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
