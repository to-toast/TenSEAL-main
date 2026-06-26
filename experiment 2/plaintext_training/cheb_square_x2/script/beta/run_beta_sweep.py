from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_BETAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70, 0.75]
BETA_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = BETA_ROOT.parent


def beta_tag(beta: float) -> str:
    return f"beta_{beta:.2f}".replace(".", "p")


def parse_betas(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def run_command(args: list[str], cwd: Path) -> None:
    print("RUN>", " ".join(args))
    subprocess.run(args, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exp03 beta sweep experiments")
    parser.add_argument("--betas", type=str, default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.52,0.55,0.60,0.65,0.70,0.75")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    betas = parse_betas(args.betas)
    python_exe = sys.executable
    train_script = EXPERIMENT_ROOT / "train.py"
    eval_script = EXPERIMENT_ROOT / "eval.py"
    plot_script = EXPERIMENT_ROOT / "plot.py"
    summary_script = BETA_ROOT / "summarize_beta_sweep.py"

    for beta in betas:
        tag = beta_tag(beta)
        config_path = BETA_ROOT / tag / "config.json"
        result_dir = Path(
            __import__("json").loads(config_path.read_text(encoding="utf-8"))["result_dir"]
        )

        if args.skip_existing and (result_dir / "metrics.json").exists():
            print(f"SKIP {tag}: metrics.json already exists")
            continue

        run_command([python_exe, str(train_script), "--config", str(config_path)], EXPERIMENT_ROOT)
        run_command([python_exe, str(eval_script), "--result_dir", str(result_dir)], EXPERIMENT_ROOT)
        run_command([python_exe, str(plot_script), "--result_dir", str(result_dir)], EXPERIMENT_ROOT)

    run_command([python_exe, str(summary_script)], BETA_ROOT)


if __name__ == "__main__":
    main()
