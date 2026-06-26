from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from torchvision import datasets


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=experiment_root() / "dataset" / "cifar10",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=experiment_root()
        / "encrypted_inference"
        / "result"
        / "fixed_sample_indices_100_stratified_10_per_class_seed42.json",
    )
    args = parser.parse_args()

    dataset = datasets.CIFAR10(root=args.data_root, train=False, download=False)
    by_class: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(dataset.targets):
        by_class[int(label)].append(index)

    rng = np.random.default_rng(args.seed)
    selected: list[int] = []
    per_class_indices: dict[str, list[int]] = {}
    for label in range(10):
        candidates = by_class[label]
        if len(candidates) < args.per_class:
            raise ValueError(f"Class {label} only has {len(candidates)} samples.")
        chosen = rng.choice(candidates, size=args.per_class, replace=False).astype(int).tolist()
        chosen.sort()
        per_class_indices[str(label)] = chosen
        selected.extend(chosen)

    payload = {
        "format": "cifar10_test_stratified_indices_v1",
        "dataset": "CIFAR-10 test",
        "seed": args.seed,
        "per_class": args.per_class,
        "num_samples": len(selected),
        "class_distribution": {str(label): args.per_class for label in range(10)},
        "indices": selected,
        "per_class_indices": per_class_indices,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
