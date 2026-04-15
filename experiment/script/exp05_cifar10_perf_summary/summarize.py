from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = REPO_ROOT / "experiment" / "result"
OUTPUT_ROOT = RESULT_ROOT / "exp05_cifar10_perf_summary"

EXPERIMENTS = [
    {
        "name": "exp01_cifar10_square_x1",
        "label": "Square x1",
        "result_dir": RESULT_ROOT / "exp01_cifar10_square_x1",
        "color": "#3a86ff",
    },
    {
        "name": "exp02_cifar10_square_x2",
        "label": "Square x2",
        "result_dir": RESULT_ROOT / "exp02_cifar10_square_x2",
        "color": "#fb5607",
    },
    {
        "name": "exp03_cifar10_cheb_square_x2",
        "label": "Cheb+Square x2",
        "result_dir": RESULT_ROOT / "exp03_cifar10_cheb_square_x2",
        "color": "#8338ec",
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
    best_epoch_record = max(epochs, key=lambda record: record["test_accuracy"])

    return {
        "name": item["name"],
        "label": item["label"],
        "color": item["color"],
        "history": history,
        "metrics": metrics,
        "best_epoch": summary["best_epoch"],
        "best_test_accuracy": summary["best_test_accuracy"],
        "final_test_accuracy": summary["final_test_accuracy"],
        "final_test_loss": summary["final_test_loss"],
        "parameter_count": history["model"]["trainable_parameters"],
        "total_training_time_seconds": summary["total_training_time_seconds"],
        "avg_epoch_time_seconds_steady": steady_epoch_mean(epochs, "epoch_time_seconds", start_epoch=2),
        "avg_inference_ms_steady": steady_epoch_mean(epochs, "avg_test_inference_time_per_sample_ms", start_epoch=2),
        "best_epoch_test_loss": best_epoch_record["test_loss"],
        "per_class_accuracy": metrics["per_class_accuracy"],
    }


def write_csv(rows: list[dict]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_ROOT / "cifar10_model_comparison.csv"
    fieldnames = [
        "name",
        "label",
        "parameter_count",
        "best_epoch",
        "best_test_accuracy",
        "final_test_accuracy",
        "final_test_loss",
        "best_epoch_test_loss",
        "total_training_time_seconds",
        "avg_epoch_time_seconds_steady",
        "avg_inference_ms_steady",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def write_json(rows: list[dict]) -> None:
    json_path = OUTPUT_ROOT / "cifar10_model_comparison.json"
    payload = []
    for row in rows:
        payload.append(
            {
                "name": row["name"],
                "label": row["label"],
                "parameter_count": row["parameter_count"],
                "best_epoch": row["best_epoch"],
                "best_test_accuracy": row["best_test_accuracy"],
                "final_test_accuracy": row["final_test_accuracy"],
                "final_test_loss": row["final_test_loss"],
                "best_epoch_test_loss": row["best_epoch_test_loss"],
                "total_training_time_seconds": row["total_training_time_seconds"],
                "avg_epoch_time_seconds_steady": row["avg_epoch_time_seconds_steady"],
                "avg_inference_ms_steady": row["avg_inference_ms_steady"],
                "per_class_accuracy": row["per_class_accuracy"],
            }
        )
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(rows: list[dict]) -> None:
    best = max(rows, key=lambda row: row["best_test_accuracy"])
    fastest = min(rows, key=lambda row: row["avg_inference_ms_steady"])
    smallest = min(rows, key=lambda row: row["parameter_count"])

    lines = [
        "# exp05_cifar10_perf_summary",
        "",
        "## 总结",
        "",
        f"- 最佳准确率模型：`{best['name']}`，最佳测试准确率为 `{best['best_test_accuracy']:.4f}`。",
        f"- 最快稳态单样本推理模型：`{fastest['name']}`，平均推理时间约 `{fastest['avg_inference_ms_steady']:.4f}` ms。",
        f"- 参数量最小模型：`{smallest['name']}`，参数量为 `{smallest['parameter_count']}`。",
        "",
        "## 对比表",
        "",
        "| 模型 | 参数量 | 最佳轮次 | 最佳测试准确率 | 最终测试准确率 | 最终测试损失 | 总训练时间(s) | 稳态平均epoch时间(s) | 稳态平均单样本推理(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['parameter_count']} | {row['best_epoch']} | "
            f"{row['best_test_accuracy']:.4f} | {row['final_test_accuracy']:.4f} | "
            f"{row['final_test_loss']:.4f} | {row['total_training_time_seconds']:.2f} | "
            f"{row['avg_epoch_time_seconds_steady']:.4f} | {row['avg_inference_ms_steady']:.4f} |"
        )
    (OUTPUT_ROOT / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_test_accuracy_curves(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for row in rows:
        epochs = [item["epoch"] for item in row["history"]["epochs"]]
        test_acc = [item["test_accuracy"] for item in row["history"]["epochs"]]
        ax.plot(epochs, test_acc, label=row["label"], linewidth=2, color=row["color"])

    ax.set_title("Test Accuracy Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "cifar10_test_accuracy_curves.png", dpi=240)
    plt.close(fig)


def plot_train_loss_curves(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for row in rows:
        epochs = [item["epoch"] for item in row["history"]["epochs"]]
        train_loss = [item["train_loss"] for item in row["history"]["epochs"]]
        ax.plot(epochs, train_loss, label=row["label"], linewidth=2, color=row["color"])

    ax.set_title("Train Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "cifar10_train_loss_curves.png", dpi=240)
    plt.close(fig)


def main() -> None:
    rows = [summarize_experiment(item) for item in EXPERIMENTS]
    write_csv(rows)
    write_json(rows)
    write_markdown(rows)
    plot_test_accuracy_curves(rows)
    plot_train_loss_curves(rows)
    print(f"summary saved to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
