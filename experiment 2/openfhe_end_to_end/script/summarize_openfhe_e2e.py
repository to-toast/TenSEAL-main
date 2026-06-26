from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


INT_KEYS = {
    "dataset_index",
    "label",
    "plain_prediction",
    "ring_dimension",
    "batch_size",
    "rotation_keys",
    "encrypted_prediction",
    "prediction_match",
    "conv_channel_done",
    "conv1_channel_done",
    "conv2_channel_done",
}


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-16")


def parse_output(path: Path) -> dict:
    fields: dict[str, object] = {}
    for line in read_text(path).splitlines():
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        key = key.strip()
        value = value.strip()
        if key in {"expected_logits", "encrypted_logits"}:
            fields[key] = [float(item) for item in ast.literal_eval(value)]
        elif key in INT_KEYS:
            fields[key] = int(value)
        elif key.endswith("_seconds") or key == "rmse":
            fields[key] = float(value)
        elif key == "experiment":
            fields[key] = value
    return fields


def write_report(summary: dict, report_path: Path) -> None:
    expected = summary["expected_logits"]
    encrypted = summary["encrypted_logits"]
    rows = [
        "| Class | Plain logit | OpenFHE logit | Abs error |",
        "| --- | ---: | ---: | ---: |",
    ]
    for idx, (plain, enc) in enumerate(zip(expected, encrypted)):
        rows.append(f"| {idx} | {plain:.9f} | {enc:.9f} | {abs(plain - enc):.3e} |")

    runtime_rows = ["| Stage | Seconds |", "| --- | ---: |"]
    for key, label in [
        ("encrypt_seconds", "Encrypt input"),
        ("conv_square_seconds", "Conv + Square"),
        ("conv1_square_seconds", "Conv1 + Act1"),
        ("conv2_square_seconds", "Conv2 + Square"),
        ("fc1_square_seconds", "FC1 + Square"),
        ("fc2_seconds", "FC2"),
        ("decrypt_seconds", "Decrypt logits"),
    ]:
        if key in summary:
            runtime_rows.append(f"| {label} | {summary[key]:.3f} |")

    report = "\n".join(
        [
            f"# {summary['experiment']} Report",
            "",
            "This experiment uses OpenFHE CKKS C++ without TenSEAL.",
            "Intermediate tensors remain encrypted; only final logits are decrypted.",
            "",
            "## Result",
            "",
            f"- Status: `{summary['status']}`",
            f"- Dataset index: `{summary['dataset_index']}`",
            f"- Label: `{summary['label']}`",
            f"- Plain prediction: `{summary['plain_prediction']}`",
            f"- OpenFHE prediction: `{summary['encrypted_prediction']}`",
            f"- Prediction match: `{summary['prediction_match']}`",
            f"- RMSE: `{summary['rmse']:.10e}`",
            f"- Total time: `{summary['total_seconds']:.3f}` seconds",
            "",
            "## Runtime Breakdown",
            "",
            *runtime_rows,
            "",
            "## Logits",
            "",
            *rows,
            "",
        ]
    )
    report_path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Result stem, e.g. openfhe_square_x2_e2e")
    args = parser.parse_args()

    result_dir = experiment_root() / "result"
    output_path = result_dir / f"{args.name}_output.txt"
    summary_path = result_dir / f"{args.name}_summary.json"
    report_path = result_dir / f"{args.name}_report.md"

    summary = parse_output(output_path)
    summary["status"] = "pass" if summary.get("prediction_match") == 1 else "fail"
    summary["source_output"] = str(output_path)
    summary["implementation"] = {
        "library": "OpenFHE",
        "scheme": "CKKS",
        "frontend": "MSYS2/MinGW64 C++",
        "tenseal_dependency": False,
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(summary, report_path)
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
