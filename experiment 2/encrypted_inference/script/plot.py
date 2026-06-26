from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


RESULT_DIR = repo_root() / "experiment" / "encrypted_inference" / "result"


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 200


def load_summary() -> list[dict]:
    return json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))


def load_details(experiment_name: str) -> list[dict]:
    path = RESULT_DIR / f"{experiment_name}_ckks_details.json"
    return json.loads(path.read_text(encoding="utf-8"))


def write_plot_metrics_csv(rows: list[dict]) -> None:
    path = RESULT_DIR / "plot_metrics.csv"
    headers = [
        "experiment_name",
        "model_label",
        "prediction_match_rate",
        "within_tolerance_rate",
        "avg_rmse",
        "avg_pipeline_time_per_sample_seconds",
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            handle.write(",".join(str(row[key]) for key in headers) + "\n")


def write_time_breakdown_csv(rows: list[dict]) -> None:
    path = RESULT_DIR / "ckks_time_breakdown_table.csv"
    headers = [
        "model_label",
        "avg_pipeline_time_per_sample_seconds",
        "avg_encryption_time_seconds",
        "avg_encrypted_conv_time_seconds",
        "avg_decryption_time_seconds",
        "avg_post_process_time_seconds",
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            handle.write(",".join(str(row[key]) for key in headers) + "\n")


def write_time_breakdown_latex(rows: list[dict]) -> None:
    path = RESULT_DIR / "ckks_time_breakdown_table.tex"
    sample_count = rows[0]["num_samples"] if rows else 0
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{CKKS inference time breakdown on {sample_count} CIFAR-10 test samples}}",
        "\\label{tab:ckks-time-breakdown}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model & Total Time (s) & Encryption (s) & Encrypted Conv (s) & Decryption (s) & Post-process (s) \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['model_label']} & "
            f"{row['avg_pipeline_time_per_sample_seconds']:.6f} & "
            f"{row['avg_encryption_time_seconds']:.6f} & "
            f"{row['avg_encrypted_conv_time_seconds']:.6f} & "
            f"{row['avg_decryption_time_seconds']:.6f} & "
            f"{row['avg_post_process_time_seconds']:.6f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_single_metric(
    rows: list[dict],
    metric_key: str,
    ylabel: str,
    output_name: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    labels = [row["model_label"] for row in rows]
    colors = ["#D97706", "#2563EB", "#059669"]
    values = [row[metric_key] for row in rows]

    if ylim is None:
        ymax = max(values) if values else 1.0
        ylim = (0.0, ymax * 1.2 if ymax > 0 else 1.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=12)
    label_offset = (ylim[1] - ylim[0]) * 0.02
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + label_offset,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(RESULT_DIR / output_name, bbox_inches="tight")
    plt.close(fig)


def plot_time_breakdown(rows: list[dict]) -> None:
    labels = [row["model_label"] for row in rows]
    encryption = np.array([row["avg_encryption_time_seconds"] for row in rows], dtype=np.float64)
    encrypted_conv = np.array([row["avg_encrypted_conv_time_seconds"] for row in rows], dtype=np.float64)
    decryption = np.array([row["avg_decryption_time_seconds"] for row in rows], dtype=np.float64)
    post_process = np.array([row["avg_post_process_time_seconds"] for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    width = 0.6
    ax.bar(labels, encryption, width=width, label="Encryption", color="#57D4FE")
    ax.bar(labels, encrypted_conv, width=width, bottom=encryption, label="Encrypted Conv", color="#FFDE75")
    ax.bar(labels, decryption, width=width, bottom=encryption + encrypted_conv, label="Decryption", color="#8AB1D2")
    ax.bar(
        labels,
        post_process,
        width=width,
        bottom=encryption + encrypted_conv + decryption,
        label="Post-process",
        color="#10B981",
    )

    totals = encryption + encrypted_conv + decryption + post_process
    for idx, total in enumerate(totals):
        ax.text(idx, total + max(totals) * 0.015, f"{total:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Time (s)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "ckks_time_breakdown_stacked.png", bbox_inches="tight")
    plt.close(fig)


def plot_rmse_distribution(rows: list[dict]) -> None:
    labels = [row["model_label"] for row in rows]
    rmse_groups = []
    for row in rows:
        details = load_details(row["experiment_name"])
        rmse_groups.append([item["rmse"] for item in details if item.get("predicted_label_available")])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    box = axes[0].boxplot(rmse_groups, patch_artist=True, tick_labels=labels, showfliers=False)
    palette = ["#F59E0B", "#3B82F6", "#10B981"]
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_title("")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    for values, label, color in zip(rmse_groups, labels, palette):
        sorted_vals = np.sort(np.asarray(values, dtype=np.float64))
        percent = np.linspace(0, 100, len(sorted_vals), endpoint=False) if len(sorted_vals) else np.array([])
        axes[1].plot(sorted_vals, percent, label=label, color=color, linewidth=2)
    axes[1].set_title("")
    axes[1].set_xlabel("RMSE")
    axes[1].set_ylabel("Cumulative Sample Percentage (%)")
    axes[1].grid(alpha=0.25, linestyle="--")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(RESULT_DIR / "ckks_rmse_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_rmse_distribution_swapped_axes(rows: list[dict]) -> None:
    labels = [row["model_label"] for row in rows]
    palette = ["#F59E0B", "#3B82F6", "#10B981"]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for row, label, color in zip(rows, labels, palette):
        details = load_details(row["experiment_name"])
        values = [item["rmse"] for item in details if item.get("predicted_label_available")]
        sorted_vals = np.sort(np.asarray(values, dtype=np.float64))
        percent = np.linspace(0, 100, len(sorted_vals), endpoint=False) if len(sorted_vals) else np.array([])
        ax.plot(percent, sorted_vals, label=label, color=color, linewidth=2)

    ax.set_xlabel("Cumulative Sample Percentage (%)")
    ax.set_ylabel("RMSE")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(RESULT_DIR / "ckks_rmse_distribution_swapped_axes.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_matplotlib()
    rows = load_summary()
    write_plot_metrics_csv(rows)
    write_time_breakdown_csv(rows)
    write_time_breakdown_latex(rows)
    plot_single_metric(
        rows=rows,
        metric_key="prediction_match_rate",
        ylabel="Prediction Match Rate",
        output_name="ckks_prediction_match_rate.png",
        ylim=(0.0, 1.05),
    )
    plot_single_metric(
        rows=rows,
        metric_key="within_tolerance_rate",
        ylabel="Within-Tolerance Rate",
        output_name="ckks_within_tolerance_rate.png",
        ylim=(0.0, 1.05),
    )
    plot_single_metric(
        rows=rows,
        metric_key="avg_rmse",
        ylabel="RMSE",
        output_name="ckks_avg_rmse.png",
    )
    plot_time_breakdown(rows)
    plot_rmse_distribution(rows)
    plot_rmse_distribution_swapped_axes(rows)
    print(f"Saved: {RESULT_DIR / 'plot_metrics.csv'}")
    print(f"Saved: {RESULT_DIR / 'ckks_time_breakdown_table.csv'}")
    print(f"Saved: {RESULT_DIR / 'ckks_time_breakdown_table.tex'}")
    print(f"Saved: {RESULT_DIR / 'ckks_time_breakdown_stacked.png'}")
    print(f"Saved: {RESULT_DIR / 'ckks_avg_rmse.png'}")
    print(f"Saved: {RESULT_DIR / 'ckks_rmse_distribution.png'}")
    print(f"Saved: {RESULT_DIR / 'ckks_rmse_distribution_swapped_axes.png'}")


if __name__ == "__main__":
    main()
