from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from model import default_result_root


RESULT_ROOT = default_result_root()
OUTPUT_ROOT = default_result_root()

EXPERIMENTS = [
    {
        "variant": "square_x1",
        "label": "Square x1",
        "result_dir": RESULT_ROOT / "square_x1",
        "color": "#F59E0B",
    },
    {
        "variant": "square_x2",
        "label": "Square x2",
        "result_dir": RESULT_ROOT / "square_x2",
        "color": "#3B82F6",
    },
    {
        "variant": "cheb_square_x2",
        "label": "Cheb+Square x2",
        "result_dir": RESULT_ROOT / "cheb_square_x2",
        "color": "#10B981",
    },
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def steady_epoch_mean(epoch_records: list[dict], key: str, start_epoch: int = 2) -> float:
    values = [record[key] for record in epoch_records if record["epoch"] >= start_epoch]
    return mean(values) if values else epoch_records[-1][key]


def summarize_experiment(item: dict) -> dict:
    history = load_json(item["result_dir"] / "history.json")
    metrics = load_json(item["result_dir"] / "metrics.json")
    summary = history["summary"]
    epochs = history["epochs"]
    return {
        "variant": item["variant"],
        "label": item["label"],
        "color": item["color"],
        "history": history,
        "metrics": metrics,
        "parameter_count": history["model"]["trainable_parameters"],
        "best_epoch": summary["best_epoch"],
        "best_test_accuracy": summary["best_test_accuracy"],
        "final_test_accuracy": summary["final_test_accuracy"],
        "final_test_loss": summary["final_test_loss"],
        "eval_test_accuracy": metrics["test_accuracy"],
        "eval_test_loss": metrics["test_loss"],
        "total_training_time_seconds": summary["total_training_time_seconds"],
        "avg_epoch_time_seconds_steady": steady_epoch_mean(epochs, "epoch_time_seconds", start_epoch=2),
        "avg_inference_ms_steady": steady_epoch_mean(epochs, "avg_test_inference_time_per_sample_ms", start_epoch=2),
    }


def write_csv(rows: list[dict]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_ROOT / "cifar100_final_plaintext_performance.csv"
    fieldnames = [
        "variant",
        "label",
        "parameter_count",
        "best_epoch",
        "best_test_accuracy",
        "final_test_accuracy",
        "final_test_loss",
        "eval_test_accuracy",
        "eval_test_loss",
        "total_training_time_seconds",
        "avg_epoch_time_seconds_steady",
        "avg_inference_ms_steady",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def write_json(rows: list[dict]) -> None:
    path = OUTPUT_ROOT / "cifar100_final_plaintext_performance.json"
    payload = []
    for row in rows:
        payload.append({key: row[key] for key in [
            "variant",
            "label",
            "parameter_count",
            "best_epoch",
            "best_test_accuracy",
            "final_test_accuracy",
            "final_test_loss",
            "eval_test_accuracy",
            "eval_test_loss",
            "total_training_time_seconds",
            "avg_epoch_time_seconds_steady",
            "avg_inference_ms_steady",
        ]})
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(rows: list[dict]) -> None:
    lines = [
        "# exp06_cifar100_plaintext_summary",
        "",
        "## Final Plaintext Performance on CIFAR-100",
        "",
        "| Model | Test Accuracy | Test Loss |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['label']} | {row['eval_test_accuracy']:.4f} | {row['eval_test_loss']:.4f} |")
    (OUTPUT_ROOT / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_final_performance(rows: list[dict]) -> None:
    labels = [row["label"] for row in rows]
    colors = [row["color"] for row in rows]
    accuracy = [row["eval_test_accuracy"] for row in rows]
    loss = [row["eval_test_loss"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    bars_acc = axes[0].bar(labels, accuracy, color=colors, width=0.6)
    axes[0].set_title("CIFAR-100 Test Accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, max(accuracy) * 1.15 if accuracy else 1.0)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    axes[0].set_axisbelow(True)
    axes[0].tick_params(axis="x", rotation=12)
    for bar, value in zip(bars_acc, accuracy):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

    bars_loss = axes[1].bar(labels, loss, color=colors, width=0.6)
    axes[1].set_title("CIFAR-100 Test Loss")
    axes[1].set_ylabel("Loss")
    axes[1].set_ylim(0.0, max(loss) * 1.15 if loss else 1.0)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    axes[1].set_axisbelow(True)
    axes[1].tick_params(axis="x", rotation=12)
    for bar, value in zip(bars_loss, loss):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "cifar100_final_plaintext_performance.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_test_accuracy_curves(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for row in rows:
        epochs = [item["epoch"] for item in row["history"]["epochs"]]
        test_acc = [item["test_accuracy"] for item in row["history"]["epochs"]]
        ax.plot(epochs, test_acc, label=row["label"], linewidth=2, color=row["color"])

    ax.set_title("CIFAR-100 Test Accuracy Convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "cifar100_test_accuracy_curves.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_train_loss_curves(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for row in rows:
        epochs = [item["epoch"] for item in row["history"]["epochs"]]
        train_loss = [item["train_loss"] for item in row["history"]["epochs"]]
        ax.plot(epochs, train_loss, label=row["label"], linewidth=2, color=row["color"])

    ax.set_title("CIFAR-100 Train Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "cifar100_train_loss_curves.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = [summarize_experiment(item) for item in EXPERIMENTS]
    write_csv(rows)
    write_json(rows)
    write_markdown(rows)
    plot_final_performance(rows)
    plot_test_accuracy_curves(rows)
    plot_train_loss_curves(rows)
    print(f"summary saved to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
