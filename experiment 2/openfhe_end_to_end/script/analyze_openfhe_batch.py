from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABEL_NAMES = {
    "0": "airplane",
    "1": "automobile",
    "2": "bird",
    "3": "cat",
    "4": "deer",
    "5": "dog",
    "6": "frog",
    "7": "horse",
    "8": "ship",
    "9": "truck",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def parse_logits(output_path: Path) -> dict[str, list[float]]:
    expected: list[float] = []
    encrypted: list[float] = []
    if not output_path.exists():
        return {"expected": expected, "encrypted": encrypted}
    for line in output_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("expected_logits: "):
            expected.extend(float(v) for v in ast.literal_eval(line.split(": ", 1)[1]))
        elif line.startswith("encrypted_logits: "):
            encrypted.extend(float(v) for v in ast.literal_eval(line.split(": ", 1)[1]))
    return {"expected": expected, "encrypted": encrypted}


def summarize_model(rows: list[dict[str, str]]) -> dict[str, float | int]:
    n = len(rows)
    nonpass = sum(1 for row in rows if row["status"] != "pass")
    return {
        "samples": n,
        "match_rate": sum(int(row["prediction_match"]) for row in rows) / n,
        "label_accuracy": sum(int(row["encrypted_prediction"]) == int(row["label"]) for row in rows) / n,
        "failed": nonpass,
        "avg_rmse": float(np.mean([f(row, "rmse") for row in rows])),
        "max_rmse": float(np.max([f(row, "rmse") for row in rows])),
        "avg_total_seconds": float(np.mean([f(row, "total_seconds") for row in rows])),
        "avg_conv1_seconds": float(np.mean([f(row, "conv1_square_seconds") for row in rows])),
        "avg_conv2_seconds": float(np.mean([f(row, "conv2_square_seconds") for row in rows])),
        "avg_fc1_seconds": float(np.mean([f(row, "fc1_square_seconds") for row in rows])),
        "avg_fc2_seconds": float(np.mean([f(row, "fc2_seconds") for row in rows])),
    }


def write_per_class(rows: list[dict[str, str]], output_path: Path) -> None:
    fieldnames = ["model", "label", "class_name", "samples", "match_rate", "label_accuracy", "avg_rmse", "max_rmse"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model in sorted({row["model"] for row in rows}):
            model_rows = [row for row in rows if row["model"] == model]
            for label in map(str, range(10)):
                items = [row for row in model_rows if row["label"] == label]
                if not items:
                    writer.writerow(
                        {
                            "model": model,
                            "label": label,
                            "class_name": LABEL_NAMES[label],
                            "samples": 0,
                            "match_rate": "",
                            "label_accuracy": "",
                            "avg_rmse": "",
                            "max_rmse": "",
                        }
                    )
                    continue
                writer.writerow(
                    {
                        "model": model,
                        "label": label,
                        "class_name": LABEL_NAMES[label],
                        "samples": len(items),
                        "match_rate": sum(int(row["prediction_match"]) for row in items) / len(items),
                        "label_accuracy": sum(int(row["encrypted_prediction"]) == int(row["label"]) for row in items)
                        / len(items),
                        "avg_rmse": np.mean([f(row, "rmse") for row in items]),
                        "max_rmse": np.max([f(row, "rmse") for row in items]),
                    }
                )


def plot_rmse_hist(rows: list[dict[str, str]], output_path: Path) -> None:
    plt.figure(figsize=(7, 4.2))
    for model in sorted({row["model"] for row in rows}):
        values = [f(row, "rmse") for row in rows if row["model"] == model]
        plt.hist(values, bins=20, alpha=0.65, label=model)
    plt.xlabel("RMSE")
    plt.ylabel("Samples")
    plt.title("OpenFHE RMSE Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_rmse_curve(rows: list[dict[str, str]], output_path: Path) -> None:
    plt.figure(figsize=(8, 4.2))
    for model in sorted({row["model"] for row in rows}):
        items = sorted([row for row in rows if row["model"] == model], key=lambda row: int(row["sample_local_index"]))
        plt.plot([int(row["sample_local_index"]) for row in items], [f(row, "rmse") for row in items], label=model)
    plt.xlabel("Sample local index")
    plt.ylabel("RMSE")
    plt.title("OpenFHE Per-sample RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_runtime(rows: list[dict[str, str]], output_path: Path) -> None:
    stages = ["conv1_square_seconds", "conv2_square_seconds", "fc1_square_seconds", "fc2_seconds"]
    labels = ["Conv1", "Conv2", "FC1", "FC2"]
    models = sorted({row["model"] for row in rows})
    bottoms = np.zeros(len(models))
    x = np.arange(len(models))
    plt.figure(figsize=(7, 4.2))
    for stage, label in zip(stages, labels):
        values = []
        for model in models:
            values.append(np.mean([f(row, stage) for row in rows if row["model"] == model]))
        plt.bar(x, values, bottom=bottoms, label=label)
        bottoms += np.asarray(values)
    plt.xticks(x, models)
    plt.ylabel("Average seconds / sample")
    plt.title("OpenFHE Runtime Breakdown")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_logits_scatter(rows: list[dict[str, str]], output_dir: Path, run_name: str, batch_output_dir: Path) -> dict[str, float]:
    max_abs_by_model: dict[str, float] = {}
    for model in sorted({row["model"] for row in rows}):
        path = batch_output_dir / f"{run_name}_{model}.txt"
        parsed = parse_logits(path)
        expected = np.asarray(parsed["expected"], dtype=float)
        encrypted = np.asarray(parsed["encrypted"], dtype=float)
        if len(expected) == 0 or len(expected) != len(encrypted):
            continue
        max_abs_by_model[model] = float(np.max(np.abs(expected - encrypted)))
        plt.figure(figsize=(5, 5))
        plt.scatter(expected, encrypted, s=8, alpha=0.6)
        low = min(float(expected.min()), float(encrypted.min()))
        high = max(float(expected.max()), float(encrypted.max()))
        plt.plot([low, high], [low, high], color="black", linewidth=1)
        plt.xlabel("Plain reference logits")
        plt.ylabel("OpenFHE logits")
        plt.title(f"Logits Scatter: {model}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{run_name}_{model}_logits_scatter.png", dpi=180)
        plt.close()
    return max_abs_by_model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-output-dir", type=Path, default=None)
    args = parser.parse_args()

    rows = read_rows(args.csv)
    output_dir = args.output_dir or args.csv.parent / f"{args.run_name}_analysis"
    batch_output_dir = args.batch_output_dir or args.csv.parent.parent / "batch_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    grouped = {model: [row for row in rows if row["model"] == model] for model in sorted({row["model"] for row in rows})}
    summary = {model: summarize_model(model_rows) for model, model_rows in grouped.items()}
    class_distribution = {
        model: dict(sorted(Counter(row["label"] for row in model_rows).items())) for model, model_rows in grouped.items()
    }

    write_per_class(rows, output_dir / f"{args.run_name}_per_class_metrics.csv")
    plot_rmse_hist(rows, output_dir / f"{args.run_name}_rmse_histogram.png")
    plot_rmse_curve(rows, output_dir / f"{args.run_name}_rmse_by_sample.png")
    plot_runtime(rows, output_dir / f"{args.run_name}_runtime_breakdown.png")
    max_abs = plot_logits_scatter(rows, output_dir, args.run_name, batch_output_dir)

    lines = [
        f"# {args.run_name} OpenFHE Enhanced Analysis",
        "",
        "## Overall",
        f"- Total rows: {len(rows)}",
        f"- Non-pass rows: {sum(1 for row in rows if row['status'] != 'pass')}",
        "",
        "## Model Metrics",
        "",
        "| Model | Samples | Enc-Plain Match | Label Accuracy | Failed | Avg RMSE | Max RMSE | Max Abs Logit Error | Avg Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, metrics in summary.items():
        lines.append(
            "| {model} | {samples} | {match:.4f} | {acc:.4f} | {failed} | {avg_rmse:.3e} | {max_rmse:.3e} | {max_abs:.3e} | {time:.3f} |".format(
                model=model,
                samples=metrics["samples"],
                match=metrics["match_rate"],
                acc=metrics["label_accuracy"],
                failed=metrics["failed"],
                avg_rmse=metrics["avg_rmse"],
                max_rmse=metrics["max_rmse"],
                max_abs=max_abs.get(model, float("nan")),
                time=metrics["avg_total_seconds"],
            )
        )
    lines.extend(
        [
            "",
            "## Class Distribution",
            "",
            "```json",
            json.dumps(class_distribution, indent=2, ensure_ascii=False),
            "```",
            "",
            "## Generated Artifacts",
            "",
            f"- `{args.run_name}_per_class_metrics.csv`",
            f"- `{args.run_name}_rmse_histogram.png`",
            f"- `{args.run_name}_rmse_by_sample.png`",
            f"- `{args.run_name}_runtime_breakdown.png`",
            "- logits scatter plots per model",
            "",
            "## Interpretation",
            "",
            "The encrypted predictions match the plain reference predictions when `Enc-Plain Match` is 1.0000. Label accuracy reports agreement with CIFAR-10 labels and should be interpreted as model accuracy on this subset. RMSE and logit scatter plots characterize numerical consistency of the OpenFHE computation.",
        ]
    )
    (output_dir / f"{args.run_name}_enhanced_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
