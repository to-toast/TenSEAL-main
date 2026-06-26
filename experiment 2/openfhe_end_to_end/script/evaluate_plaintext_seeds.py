from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from export_openfhe_case import ExportConfig, MODEL_SPECS, build_dataset, capture_intermediates, load_model, set_seed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 42, 123])
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=["exp02_cifar10_square_x2", "exp03_cifar10_cheb_square_x2"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "result" / "plaintext_seed_checks",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        indices_path = (
            Path(__file__).resolve().parents[2]
            / "encrypted_inference"
            / "result"
            / f"fixed_sample_indices_100_stratified_10_per_class_seed{seed}.json"
        )
        if not indices_path.exists():
            from generate_stratified_indices import main as generate_main

            raise FileNotFoundError(
                f"Missing {indices_path}. Run generate_stratified_indices.py for seed {seed} first."
            )
        cfg = ExportConfig(seed=seed, sample_indices_path=str(indices_path), num_samples=args.per_class * 10)
        set_seed(seed)
        dataset, indices = build_dataset(cfg)
        labels = [int(dataset[i][1]) for i in range(len(dataset))]
        class_distribution = {str(label): labels.count(label) for label in range(10)}
        for model_name in args.models:
            spec = MODEL_SPECS[model_name]
            model, _checkpoint = load_model(spec, cfg.device)
            correct = 0
            predictions = []
            for local_index in range(len(dataset)):
                image, label = dataset[local_index]
                x = image.unsqueeze(0).to(cfg.device)
                with torch.no_grad():
                    logits = model(x).squeeze(0).detach().cpu().numpy()
                pred = int(np.argmax(logits))
                predictions.append(pred)
                correct += pred == int(label)
            rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "samples": len(dataset),
                    "accuracy": correct / len(dataset),
                    "class_distribution": json.dumps(class_distribution, sort_keys=True),
                    "prediction_distribution": json.dumps(
                        {str(label): predictions.count(label) for label in range(10)}, sort_keys=True
                    ),
                }
            )

    csv_path = args.output_dir / "plaintext_seed_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["seed", "model", "samples", "accuracy", "class_distribution", "prediction_distribution"],
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Plaintext Seed Subset Check",
        "",
        "| Seed | Model | Samples | Accuracy |",
        "| ---: | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['model']} | {row['samples']} | {float(row['accuracy']):.4f} |")
    (args.output_dir / "plaintext_seed_accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
