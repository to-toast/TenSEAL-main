from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


RESULT_DIR = experiment_root() / "end_to_end_encrypted_inference" / "result"

MODELS = [
    ("exp01_cifar10_square_x1", "Square x1", "8192 / [31, 26x6, 31]"),
    ("exp02_cifar10_square_x2", "Square x2", "16384 / [40, 26x8, 40]"),
    ("exp03_cifar10_cheb_square_x2", "Cheb+Square x2", "16384 / [40, 26x8, 40]"),
]


def load_details(experiment_name: str) -> list[dict]:
    return json.loads((RESULT_DIR / f"{experiment_name}_e2e_ckks_details.json").read_text(encoding="utf-8"))


def summarize_records(records: list[dict]) -> dict:
    successful = [record for record in records if record.get("predicted_label_available")]

    def avg(key: str) -> float:
        values = [record[key] for record in successful if record.get(key) is not None]
        return float(np.mean(values)) if values else 0.0

    if not successful:
        return {
            "num_samples": len(records),
            "successful_samples": 0,
            "ciphertext_inference_success": False,
            "encrypted_accuracy": 0.0,
            "prediction_match_rate": 0.0,
            "within_tolerance_rate": 0.0,
            "avg_rmse": 0.0,
            "avg_max_abs_diff": 0.0,
            "avg_pipeline_time_per_sample_seconds": 0.0,
        }
    return {
        "num_samples": len(records),
        "successful_samples": len(successful),
        "ciphertext_inference_success": len(successful) == len(records),
        "encrypted_accuracy": sum(1 for r in successful if r["encrypted_prediction"] == r["label"]) / len(successful),
        "prediction_match_rate": sum(1 for r in successful if r["prediction_match"]) / len(successful),
        "within_tolerance_rate": sum(1 for r in successful if r["within_tolerance"]) / len(successful),
        "avg_rmse": avg("rmse"),
        "avg_max_abs_diff": avg("max_abs_diff"),
        "avg_pipeline_time_per_sample_seconds": avg("total_pipeline_time_seconds"),
    }


def write_summary(rows: list[dict]) -> None:
    headers = [
        "experiment_name",
        "model_label",
        "ckks_profile",
        "num_samples",
        "successful_samples",
        "ciphertext_inference_success",
        "encrypted_accuracy",
        "prediction_match_rate",
        "within_tolerance_rate",
        "avg_rmse",
        "avg_max_abs_diff",
        "avg_pipeline_time_per_sample_seconds",
    ]
    with (RESULT_DIR / "e2e_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            handle.write(",".join(str(row.get(header, "")) for header in headers) + "\n")
    (RESULT_DIR / "e2e_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def write_report(rows: list[dict]) -> None:
    lines = [
        "# CIFAR-10 端到端 CKKS CNN 原型实验",
        "",
        "本实验位于 `experiment 2/end_to_end_encrypted_inference/`，目标是验证三组多项式 CNN 是否可以做到中间层不解密，仅在最终 logits 解密。",
        "",
        "## 结果汇总",
        "",
        "| Model | CKKS profile | Samples | Success | Enc Acc | MatchRate | TolRate | Avg RMSE | MaxAE(avg) | Time/sample(s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model_label']} | {row['ckks_profile']} | {row['num_samples']} | "
            f"{row['successful_samples']} | {row['encrypted_accuracy']:.3f} | "
            f"{row['prediction_match_rate']:.3f} | {row['within_tolerance_rate']:.3f} | "
            f"{row['avg_rmse']:.6f} | {row['avg_max_abs_diff']:.6f} | "
            f"{row['avg_pipeline_time_per_sample_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            "1. `Square x1` 可以在 8192 参数下完成端到端 CKKS 原型推理，但 10 样本中仍有少量明密预测漂移。",
            "2. `Square x2` 和 `Cheb+Square x2` 需要 16384 与更长模数链才能避免 `scale out of bounds`，说明双卷积端到端乘法深度明显更紧。",
            "3. 双卷积模型虽然可执行，但当前 TenSEAL `CKKSVector.matmul` 展开的 Conv2 精度不足，导致 logits RMSE 较高，暂不适合作为可靠 1000 样本端到端评估。",
            "4. 现阶段最合理的论文表述是：已完成端到端全密文 CNN 原型验证；`Square x1` 可作为可运行基线，双卷积路线可行但需要进一步优化 packing、参数链或降低网络深度/数值范围。",
            "",
            "## 运行记录",
            "",
            "- `Square x1`: `python eval_e2e.py --config config_square_x1_8192.json`",
            "- `Square x2` / `Cheb+Square x2`: `python eval_e2e.py --config config.json` 或 `python eval_e2e.py --config config_e2e_10.json`",
        ]
    )
    (RESULT_DIR / "e2e_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric(rows: list[dict], key: str, ylabel: str, filename: str) -> None:
    labels = [row["model_label"] for row in rows]
    values = [row[key] for row in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars = ax.bar(labels, values, color=["#D97706", "#2563EB", "#059669"], width=0.58)
    ymax = max(values) if values else 1.0
    ax.set_ylim(0, ymax * 1.25 if ymax > 0 else 1.0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=12)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(ymax, 1e-9) * 0.03, f"{value:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / filename, bbox_inches="tight", dpi=200)
    plt.close(fig)


def main() -> None:
    rows = []
    for experiment_name, label, ckks_profile in MODELS:
        row = {
            "experiment_name": experiment_name,
            "model_label": label,
            "ckks_profile": ckks_profile,
            **summarize_records(load_details(experiment_name)),
        }
        rows.append(row)
    write_summary(rows)
    write_report(rows)
    plot_metric(rows, "prediction_match_rate", "Prediction Match Rate", "e2e_prediction_match_rate.png")
    plot_metric(rows, "avg_rmse", "Average RMSE", "e2e_avg_rmse.png")
    plot_metric(rows, "avg_pipeline_time_per_sample_seconds", "Time per Sample (s)", "e2e_time_per_sample.png")
    print(f"Saved: {RESULT_DIR / 'e2e_summary.csv'}")
    print(f"Saved: {RESULT_DIR / 'e2e_report.md'}")


if __name__ == "__main__":
    main()
