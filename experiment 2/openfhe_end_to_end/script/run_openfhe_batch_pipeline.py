from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiment 2" / "openfhe_end_to_end"
SCRIPT = EXP / "script"
RESULT = EXP / "result"
CPP = EXP / "cpp"
BUILD = CPP / "build-mingw64-default"


MODELS = {
    "square_x2": {
        "export_name": "exp02_cifar10_square_x2",
        "case": RESULT / "exp02_cifar10_square_x2_openfhe_case.json",
        "generator": SCRIPT / "generate_square_x2_cpp_case.py",
        "sample_data": CPP / "generated_square_x2_samples.txt",
        "target": "openfhe_square_x2_e2e",
        "exe": "openfhe_square_x2_e2e.exe",
    },
    "cheb_square_x2": {
        "export_name": "exp03_cifar10_cheb_square_x2",
        "case": RESULT / "exp03_cifar10_cheb_square_x2_openfhe_case.json",
        "generator": SCRIPT / "generate_cheb_square_x2_cpp_case.py",
        "sample_data": CPP / "generated_cheb_square_x2_samples.txt",
        "target": "openfhe_cheb_square_x2_e2e",
        "exe": "openfhe_cheb_square_x2_e2e.exe",
    },
}


INT_KEYS = {
    "sample_local_index",
    "dataset_index",
    "label",
    "plain_prediction",
    "encrypted_prediction",
    "prediction_match",
}
FLOAT_KEYS = {
    "rmse",
    "encrypt_seconds",
    "conv1_square_seconds",
    "conv2_square_seconds",
    "fc1_square_seconds",
    "fc2_seconds",
    "decrypt_seconds",
    "total_seconds",
}
GLOBAL_KEYS = {"experiment", "ring_dimension", "batch_size", "sample_count", "rotation_keys"}


def msys_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/{drive}{rest}"


def run(cmd: list[str], *, cwd: Path = ROOT, timeout: int | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)


def run_checked(cmd: list[str], *, cwd: Path = ROOT, timeout: int | None = None) -> str:
    proc = run(cmd, cwd=cwd, timeout=timeout)
    if proc.returncode != 0:
        print(proc.stdout)
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    return proc.stdout


def export_cases(sample_count: int, model_keys: list[str], config_path: Path) -> None:
    export_names = [MODELS[key]["export_name"] for key in model_keys]
    run_checked(
        [
            sys.executable,
            str(SCRIPT / "export_openfhe_case.py"),
            "--config",
            str(config_path),
            "--num-samples",
            str(sample_count),
            "--models",
            *export_names,
        ],
        timeout=900,
    )


def generate_case(model_key: str, sample_count: int) -> None:
    spec = MODELS[model_key]
    run_checked(
        [
            sys.executable,
            str(spec["generator"]),
            "--case",
            str(spec["case"]),
            "--num-samples",
            str(sample_count),
            "--sample-data-output",
            str(spec["sample_data"]),
        ],
        timeout=300,
    )


def build_target(model_key: str) -> None:
    spec = MODELS[model_key]
    run_checked(
        [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT / "build_openfhe_cpp_only_msys2.ps1"),
            "-Target",
            str(spec["target"]),
        ],
        timeout=600,
    )


def msys_run_exe(exe_name: str, sample_data: Path, timeout: int) -> str:
    command = (
        "export MSYSTEM=MINGW64\n"
        "export PATH=/f/crypto/TenSEAL-main/openfhe-development/install-mingw64/lib:/mingw64/bin:/usr/bin:$PATH\n"
        "cd '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default'\n"
        f"./{exe_name} '{msys_path(sample_data)}'\n"
    )
    proc = subprocess.run(
        ["C:\\msys64\\usr\\bin\\bash.exe", "-lc", command],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        raise RuntimeError(f"{exe_name} failed with exit code {proc.returncode}")
    return proc.stdout


def parse_batch_output(text: str, model_key: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    global_values: dict[str, object] = {"model": model_key}
    current: dict[str, object] | None = None

    for line in text.splitlines():
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        key = key.strip()
        value = value.strip()

        if key == "sample_begin":
            current = {"model": model_key, "sample_local_index": int(value)}
            current.update(global_values)
            continue
        if key == "sample_end":
            if current is not None:
                current["status"] = "pass" if current.get("prediction_match") == 1 else "fail"
                rows.append(current)
            current = None
            continue

        target = current if current is not None else global_values
        if key in INT_KEYS:
            target[key] = int(value)
        elif key in FLOAT_KEYS:
            target[key] = float(value)
        elif key in GLOBAL_KEYS:
            if key == "experiment":
                target[key] = value
            else:
                target[key] = int(value)

    return rows


def write_summary(rows: list[dict[str, object]], name: str) -> Path:
    out_dir = RESULT / "batch_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fieldnames = [
        "model",
        "experiment",
        "sample_local_index",
        "dataset_index",
        "label",
        "plain_prediction",
        "encrypted_prediction",
        "prediction_match",
        "rmse",
        "encrypt_seconds",
        "conv1_square_seconds",
        "conv2_square_seconds",
        "fc1_square_seconds",
        "fc2_seconds",
        "decrypt_seconds",
        "total_seconds",
        "status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model"]), []).append(row)
    lines = [
        f"# {name}",
        "",
        "| Model | Samples | Match rate | Avg RMSE | Avg time (s) | Failed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, model_rows in grouped.items():
        samples = len(model_rows)
        match = sum(int(row.get("prediction_match", 0)) for row in model_rows) / samples if samples else 0.0
        avg_rmse = sum(float(row.get("rmse", 0.0)) for row in model_rows) / samples if samples else 0.0
        avg_time = sum(float(row.get("total_seconds", 0.0)) for row in model_rows) / samples if samples else 0.0
        failed = sum(1 for row in model_rows if row.get("status") != "pass")
        lines.append(f"| {model} | {samples} | {match:.4f} | {avg_rmse:.3e} | {avg_time:.3f} | {failed} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def run_model_batch(model_key: str, sample_count: int, timeout_per_sample: int, run_name: str) -> list[dict[str, object]]:
    spec = MODELS[model_key]
    generate_case(model_key, sample_count)
    build_target(model_key)
    timeout = max(900, sample_count * timeout_per_sample + 900)
    output = msys_run_exe(str(spec["exe"]), spec["sample_data"], timeout=timeout)

    output_dir = RESULT / "batch_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{run_name}_{model_key}.txt").write_text(output, encoding="utf-8")
    rows = parse_batch_output(output, model_key)
    if len(rows) != sample_count:
        raise RuntimeError(f"{model_key} produced {len(rows)} rows, expected {sample_count}")
    return rows


def run_batch(
    sample_count: int,
    model_keys: list[str],
    timeout_per_sample: int,
    name: str,
    stop_on_failure: bool,
    config_path: Path,
) -> list[dict[str, object]]:
    export_cases(sample_count, model_keys, config_path)
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    for model_key in model_keys:
        print(f"\n=== {model_key}: {sample_count} samples ===", flush=True)
        try:
            rows.extend(run_model_batch(model_key, sample_count, timeout_per_sample, name))
        except Exception as exc:
            rows.append({"model": model_key, "status": "error", "error": str(exc), "prediction_match": 0})
            write_summary(rows, name)
            if stop_on_failure:
                raise
        write_summary(rows, name)
    print(f"batch_seconds: {time.perf_counter() - start:.3f}", flush=True)
    write_summary(rows, name)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["square_x2", "cheb_square_x2"], choices=sorted(MODELS))
    parser.add_argument("--first-samples", type=int, default=100)
    parser.add_argument("--next-samples", type=int, default=1000)
    parser.add_argument("--timeout-per-sample", type=int, default=600)
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--skip-next", action="store_true")
    parser.add_argument("--config", type=Path, default=SCRIPT / "config.json")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    first_name = args.run_name or f"openfhe_batch_{args.first_samples}_samples"
    first_rows = run_batch(
        args.first_samples,
        args.models,
        args.timeout_per_sample,
        first_name,
        args.stop_on_failure,
        args.config,
    )
    failed = [row for row in first_rows if row.get("status") != "pass"]
    if failed:
        print(f"{len(failed)} failures in {first_name}; not starting {args.next_samples}.", flush=True)
        return 1
    if args.skip_next:
        return 0
    next_name = f"openfhe_batch_{args.next_samples}_samples"
    run_batch(args.next_samples, args.models, args.timeout_per_sample, next_name, args.stop_on_failure, args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
