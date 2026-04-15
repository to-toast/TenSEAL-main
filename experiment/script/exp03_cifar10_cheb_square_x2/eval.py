from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from torchvision import datasets

from model import CIFAR10ChebSquareX2CNN, build_test_transform, default_data_root, default_result_root


def evaluate_checkpoint(result_dir: Path) -> dict:
    config_path = result_dir / "resolved_config.json"
    checkpoint_path = result_dir / "best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"缺少训练配置文件: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"缺少最佳模型文件: {checkpoint_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data_root = Path(cfg.get("data_root", str(default_data_root())))
    worker_count = max(0, int(cfg.get("num_workers", 4)))
    test_set = datasets.CIFAR10(
        root=str(data_root),
        train=False,
        download=False,
        transform=build_test_transform(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.get("test_batch_size", 256),
        shuffle=False,
        num_workers=worker_count,
        pin_memory=device == "cuda",
        persistent_workers=worker_count > 0,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = CIFAR10ChebSquareX2CNN(cheb_beta=cfg.get("cheb_beta", 0.60)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    per_class_correct = [0 for _ in range(10)]
    per_class_total = [0 for _ in range(10)]

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=device == "cuda" and cfg.get("use_amp", True)):
                logits = model(images)
                loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_samples += batch_size

            for target, pred in zip(labels.tolist(), predictions.tolist()):
                per_class_total[target] += 1
                if target == pred:
                    per_class_correct[target] += 1

    classes = test_set.classes
    per_class_accuracy = {
        classes[idx]: (per_class_correct[idx] / per_class_total[idx] if per_class_total[idx] else 0.0)
        for idx in range(10)
    }
    metrics = {
        "checkpoint": str(checkpoint_path),
        "test_loss": total_loss / total_samples,
        "test_accuracy": total_correct / total_samples,
        "total_samples": total_samples,
        "per_class_accuracy": per_class_accuracy,
        "cheb_beta": cfg.get("cheb_beta", 0.60),
        "experiment_name": cfg.get("experiment_name", result_dir.name),
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 Cheb+Square x2 评估脚本")
    parser.add_argument("--result_dir", type=str, default=str(default_result_root()))
    args = parser.parse_args()

    metrics = evaluate_checkpoint(Path(args.result_dir))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
