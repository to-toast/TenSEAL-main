from __future__ import annotations

import json
from pathlib import Path


BETA_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70, 0.75]
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = EXPERIMENT_ROOT.parent
REPO_ROOT = EXPERIMENT_DIR.parents[2]
SCRIPT_BETA_ROOT = EXPERIMENT_ROOT / "beta"
RESULT_BETA_ROOT = EXPERIMENT_DIR / "result" / "beta"


def beta_tag(beta: float) -> str:
    return f"beta_{beta:.2f}".replace(".", "p")


def build_config(beta: float) -> dict:
    tag = beta_tag(beta)
    return {
        "experiment_name": f"exp03_cifar10_cheb_square_x2_{tag}",
        "seed": 42,
        "epochs": 60,
        "batch_size": 128,
        "test_batch_size": 256,
        "learning_rate": 0.00075,
        "weight_decay": 0.0001,
        "grad_clip_norm": 5.0,
        "warmup_epochs": 2,
        "num_workers": 4,
        "cheb_beta": beta,
        "label_smoothing": 0.0,
        "use_amp": True,
        "device": "cuda",
        "data_root": str(REPO_ROOT / "experiment" / "dataset" / "cifar10"),
        "result_dir": str(RESULT_BETA_ROOT / tag),
        "best_checkpoint_name": "best.pt",
        "final_checkpoint_name": "final.pt",
        "history_name": "history.json",
        "config_name": "resolved_config.json",
    }


def build_readme(beta: float) -> str:
    tag = beta_tag(beta)
    return "\n".join(
        [
            f"# {tag}",
            "",
            "本目录用于 exp03 的单个 beta 子实验配置。",
            "",
            f"- beta: `{beta:.2f}`",
            "- 配置文件: `config.json`",
            f"- 对应结果目录: `experiment/plaintext_training/cheb_square_x2/result/beta/{tag}/`",
            "",
            "推荐运行方式:",
            "",
            "```bash",
            f"python ..\\run_beta_sweep.py --betas {beta:.2f}",
            "```",
        ]
    ) + "\n"


def main() -> None:
    SCRIPT_BETA_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_BETA_ROOT.mkdir(parents=True, exist_ok=True)

    for beta in BETA_VALUES:
        tag = beta_tag(beta)
        script_dir = SCRIPT_BETA_ROOT / tag
        result_dir = RESULT_BETA_ROOT / tag
        script_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        (script_dir / "config.json").write_text(
            json.dumps(build_config(beta), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (script_dir / "README.md").write_text(build_readme(beta), encoding="utf-8")

    print(f"beta layout prepared under: {SCRIPT_BETA_ROOT}")


if __name__ == "__main__":
    main()
