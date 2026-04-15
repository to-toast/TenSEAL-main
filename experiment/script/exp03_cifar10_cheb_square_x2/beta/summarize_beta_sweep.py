from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


BETA_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70, 0.75]
REQUESTED_BETA_START = 0.25
EXCLUDED_BETAS = {0.52}
SCRIPT_BETA_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_BETA_ROOT.parents[3]
RESULT_BETA_ROOT = REPO_ROOT / "experiment" / "result" / "exp03_cifar10_cheb_square_x2" / "beta"


def beta_tag(beta: float) -> str:
    return f"beta_{beta:.2f}".replace(".", "p")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def is_requested_beta(beta: float) -> bool:
    rounded_beta = round(beta, 2)
    return rounded_beta >= REQUESTED_BETA_START and rounded_beta not in EXCLUDED_BETAS


def steady_mean(records: list[dict], key: str) -> float:
    usable = [record[key] for record in records if record["epoch"] >= 2]
    return mean(usable) if usable else records[-1][key]


def summarize_beta(beta: float) -> dict:
    tag = beta_tag(beta)
    result_dir = RESULT_BETA_ROOT / tag
    history = load_json(result_dir / "history.json")
    metrics = load_json(result_dir / "metrics.json")
    summary = history["summary"]

    return {
        "beta": beta,
        "tag": tag,
        "result_dir": str(result_dir),
        "best_epoch": summary["best_epoch"],
        "best_test_accuracy": summary["best_test_accuracy"],
        "final_test_accuracy": summary["final_test_accuracy"],
        "final_test_loss": summary["final_test_loss"],
        "independent_eval_accuracy": metrics["test_accuracy"],
        "independent_eval_loss": metrics["test_loss"],
        "total_training_time_seconds": summary["total_training_time_seconds"],
        "avg_epoch_time_seconds_steady": steady_mean(history["epochs"], "epoch_time_seconds"),
        "avg_inference_ms_steady": steady_mean(history["epochs"], "avg_test_inference_time_per_sample_ms"),
        "parameter_count": history["model"]["trainable_parameters"],
        "history": history,
        "metrics": metrics,
    }


def save_tables(rows: list[dict]) -> None:
    RESULT_BETA_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = RESULT_BETA_ROOT / "beta_summary.csv"
    json_path = RESULT_BETA_ROOT / "beta_summary.json"
    fieldnames = [
        "beta",
        "tag",
        "parameter_count",
        "best_epoch",
        "best_test_accuracy",
        "final_test_accuracy",
        "final_test_loss",
        "independent_eval_accuracy",
        "independent_eval_loss",
        "total_training_time_seconds",
        "avg_epoch_time_seconds_steady",
        "avg_inference_ms_steady",
        "result_dir",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    payload = []
    for row in rows:
        payload.append({key: value for key, value in row.items() if key not in {"history", "metrics"}})
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_requested_metric_tables(rows: list[dict]) -> None:
    metric_specs = [
        ("final_test_accuracy", "beta_final_test_accuracy.csv", "最终测试准确率"),
        ("final_test_loss", "beta_final_test_loss.csv", "最终测试损失"),
        ("independent_eval_accuracy", "beta_independent_eval_accuracy.csv", "独立评估准确率"),
        ("independent_eval_loss", "beta_independent_eval_loss.csv", "独立评估损失"),
    ]
    for metric_key, filename, metric_label in metric_specs:
        csv_path = RESULT_BETA_ROOT / filename
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["beta", metric_key], extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({"beta": f"{row['beta']:.2f}", metric_key: row[metric_key]})

        markdown_lines = [
            f"# beta 与{metric_label}",
            "",
            "| beta | 数值 |",
            "|---:|---:|",
        ]
        for row in rows:
            value = row[metric_key]
            value_text = "nan" if isinstance(value, float) and math.isnan(value) else f"{value:.4f}"
            markdown_lines.append(f"| {row['beta']:.2f} | {value_text} |")
        (RESULT_BETA_ROOT / filename.replace(".csv", ".md")).write_text(
            "\n".join(markdown_lines) + "\n",
            encoding="utf-8",
        )


def plot_beta_metrics(rows: list[dict]) -> None:
    betas = [row["beta"] for row in rows]
    best_acc = [row["best_test_accuracy"] for row in rows]
    final_loss = [row["final_test_loss"] for row in rows]
    train_time = [row["total_training_time_seconds"] for row in rows]
    infer_ms = [row["avg_inference_ms_steady"] for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(betas, best_acc, marker="o", linewidth=2, color="#3a86ff")
    axes[0, 0].set_title("Best Test Accuracy vs Beta")
    axes[0, 0].set_xlabel("Beta")
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(betas, final_loss, marker="o", linewidth=2, color="#fb5607")
    axes[0, 1].set_title("Final Test Loss vs Beta")
    axes[0, 1].set_xlabel("Beta")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(betas, train_time, marker="o", linewidth=2, color="#8338ec")
    axes[1, 0].set_title("Total Training Time vs Beta")
    axes[1, 0].set_xlabel("Beta")
    axes[1, 0].set_ylabel("Seconds")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(betas, infer_ms, marker="o", linewidth=2, color="#2a9d8f")
    axes[1, 1].set_title("Avg Inference Time vs Beta")
    axes[1, 1].set_xlabel("Beta")
    axes[1, 1].set_ylabel("Milliseconds / sample")
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULT_BETA_ROOT / "beta_metrics_overview.png", dpi=240)
    plt.close(fig)


def plot_beta_curves(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(1, len(rows) - 1)) for i in range(len(rows))]

    for row, color in zip(rows, colors):
        epochs = [record["epoch"] for record in row["history"]["epochs"]]
        test_acc = [record["test_accuracy"] for record in row["history"]["epochs"]]
        test_loss = [record["test_loss"] for record in row["history"]["epochs"]]

        axes[0].plot(epochs, test_acc, linewidth=2, color=color, label=f"beta={row['beta']:.2f}")
        axes[1].plot(epochs, test_loss, linewidth=2, color=color, label=f"beta={row['beta']:.2f}")

    axes[0].set_title("Test Accuracy Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Test Loss Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(RESULT_BETA_ROOT / "beta_accuracy_loss_curves.png", dpi=240)
    plt.close(fig)


def plot_requested_metric(
    rows: list[dict],
    metric_key: str,
    title: str,
    ylabel: str,
    output_name: str,
    color: str,
) -> None:
    betas = [row["beta"] for row in rows]
    values = [row[metric_key] for row in rows]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(betas, values, marker="o", linewidth=2.2, markersize=6, color=color)
    ax.set_title(title)
    ax.set_xlabel("Beta")
    ax.set_ylabel(ylabel)
    ax.set_xticks(betas)
    ax.grid(alpha=0.3, linestyle="--")

    finite_pairs = [
        (beta, value)
        for beta, value in zip(betas, values)
        if not (isinstance(value, float) and math.isnan(value))
    ]
    for beta, value in finite_pairs:
        ax.annotate(
            f"{value:.4f}",
            xy=(beta, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=color,
        )

    if len(finite_pairs) != len(values):
        for beta, value in zip(betas, values):
            if isinstance(value, float) and math.isnan(value):
                ax.annotate(
                    "NaN",
                    xy=(beta, ax.get_ylim()[0]),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="#d62728",
                )

    fig.tight_layout()
    fig.savefig(RESULT_BETA_ROOT / output_name, dpi=240)
    plt.close(fig)


def plot_requested_metrics(rows: list[dict]) -> None:
    plot_requested_metric(
        rows=rows,
        metric_key="final_test_accuracy",
        title="Final Test Accuracy vs Beta",
        ylabel="Accuracy",
        output_name="beta_final_test_accuracy.png",
        color="#1d3557",
    )
    plot_requested_metric(
        rows=rows,
        metric_key="final_test_loss",
        title="Final Test Loss vs Beta",
        ylabel="Loss",
        output_name="beta_final_test_loss.png",
        color="#e76f51",
    )
    plot_requested_metric(
        rows=rows,
        metric_key="independent_eval_accuracy",
        title="Independent Eval Accuracy vs Beta",
        ylabel="Accuracy",
        output_name="beta_independent_eval_accuracy.png",
        color="#2a9d8f",
    )
    plot_requested_metric(
        rows=rows,
        metric_key="independent_eval_loss",
        title="Independent Eval Loss vs Beta",
        ylabel="Loss",
        output_name="beta_independent_eval_loss.png",
        color="#6a4c93",
    )


def write_report(rows: list[dict]) -> None:
    best = max(rows, key=lambda row: row["best_test_accuracy"])
    fastest = min(rows, key=lambda row: row["avg_inference_ms_steady"])
    lowest_loss = min(rows, key=lambda row: row["final_test_loss"])

    lines = [
        "# exp03 beta 参数敏感性实验汇总",
        "",
        f"- 最优 beta（按最佳测试准确率）：`{best['beta']:.2f}`，准确率 `{best['best_test_accuracy']:.4f}`",
        f"- 最快 beta（按稳态单样本推理时间）：`{fastest['beta']:.2f}`，时间 `{fastest['avg_inference_ms_steady']:.4f}` ms",
        f"- 最低最终测试损失 beta：`{lowest_loss['beta']:.2f}`，损失 `{lowest_loss['final_test_loss']:.4f}`",
        "",
        "| beta | 最佳轮次 | 最佳测试准确率 | 最终测试准确率 | 最终测试损失 | 总训练时间(s) | 稳态平均epoch时间(s) | 稳态平均单样本推理(ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['beta']:.2f} | {row['best_epoch']} | {row['best_test_accuracy']:.4f} | "
            f"{row['final_test_accuracy']:.4f} | {row['final_test_loss']:.4f} | "
            f"{row['total_training_time_seconds']:.2f} | {row['avg_epoch_time_seconds_steady']:.4f} | "
            f"{row['avg_inference_ms_steady']:.4f} |"
        )

    (RESULT_BETA_ROOT / "beta_summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = [summarize_beta(beta) for beta in BETA_VALUES]
    requested_rows = [row for row in rows if is_requested_beta(row["beta"])]
    save_tables(rows)
    save_requested_metric_tables(requested_rows)
    plot_beta_metrics(rows)
    plot_beta_curves(rows)
    plot_requested_metrics(requested_rows)
    write_report(rows)
    print(f"beta summary saved to: {RESULT_BETA_ROOT}")


if __name__ == "__main__":
    main()
