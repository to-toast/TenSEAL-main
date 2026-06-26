from __future__ import annotations

import ast
import json
from pathlib import Path


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_output(path: Path) -> dict:
    fields: dict[str, object] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-16")
    for line in text.splitlines():
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        key = key.strip()
        value = value.strip()
        if key in {"expected_logits", "encrypted_logits"}:
            fields[key] = [float(item) for item in ast.literal_eval(value)]
        elif key in {
            "dataset_index",
            "label",
            "plain_prediction",
            "ring_dimension",
            "batch_size",
            "encrypted_prediction",
            "prediction_match",
            "conv_channel_done",
        }:
            fields[key] = int(value)
        elif key.endswith("_seconds") or key == "rmse":
            fields[key] = float(value)
        else:
            fields[key] = value
    return fields


def main() -> int:
    result_dir = experiment_root() / "result"
    output_path = result_dir / "openfhe_square_x1_e2e_output.txt"
    summary_path = result_dir / "openfhe_square_x1_e2e_summary.json"
    report_path = result_dir / "openfhe_square_x1_e2e_report.md"

    summary = parse_output(output_path)
    summary["status"] = "pass" if summary.get("prediction_match") == 1 else "fail"
    summary["source_output"] = str(output_path)
    summary["implementation"] = {
        "library": "OpenFHE",
        "scheme": "CKKS",
        "frontend": "MSYS2/MinGW64 C++",
        "model": "Square x1",
        "encrypted_path": "im2col encrypted input -> Conv1 -> Square -> FC1 -> Square -> FC2 -> decrypt logits",
        "tenseal_dependency": False,
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    expected = summary["expected_logits"]
    encrypted = summary["encrypted_logits"]
    rows = [
        "| Class | Plain logit | OpenFHE logit | Abs error |",
        "| --- | ---: | ---: | ---: |",
    ]
    for idx, (plain, enc) in enumerate(zip(expected, encrypted)):
        rows.append(f"| {idx} | {plain:.9f} | {enc:.9f} | {abs(plain - enc):.3e} |")

    report = "\n".join(
        [
            "# OpenFHE Square x1 End-to-End Report",
            "",
            "This experiment replaces the TenSEAL end-to-end path for the `Square x1` CNN with OpenFHE CKKS C++.",
            "The intermediate tensors remain encrypted; only final logits are decrypted.",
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
            "| Stage | Seconds |",
            "| --- | ---: |",
            f"| Encrypt im2col input | {summary['encrypt_seconds']:.3f} |",
            f"| Conv1 + Square | {summary['conv_square_seconds']:.3f} |",
            f"| FC1 + Square | {summary['fc1_square_seconds']:.3f} |",
            f"| FC2 | {summary['fc2_seconds']:.3f} |",
            f"| Decrypt logits | {summary['decrypt_seconds']:.3f} |",
            "",
            "## Logits",
            "",
            *rows,
            "",
            "## Notes",
            "",
            "- OpenFHE build route: MSYS2/MinGW64.",
            "- OpenFHE checkout detected during deployment: `v1.5.0-dirty`.",
            "- This is the first reliable replacement gate. The double-convolution route still needs a second encrypted convolution implementation and likely bootstrapping after `Act1`.",
        ]
    )
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
