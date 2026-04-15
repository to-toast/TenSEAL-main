from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from torchvision import datasets

from model import MODEL_REGISTRY, build_test_transform, default_data_root, default_result_root


def load_model(variant: str, checkpoint_path: Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    spec = MODEL_REGISTRY[variant]
    model_cls = spec["class"]
    if variant == "cheb_square_x2":
        model = model_cls(cheb_beta=float(cfg.get("cheb_beta", 0.60))).to(device)
    else:
        model = model_cls().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_checkpoint(result_dir: Path, variant: str) -> dict:
    config_path = result_dir / "resolved_config.json"
    checkpoint_path = result_dir / "best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {checkpoint_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data_root = Path(cfg.get("data_root", str(default_data_root())))
    test_set = datasets.CIFAR100(
        root=str(data_root),
        train=False,
        download=False,
        transform=build_test_transform(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.get("test_batch_size", 256),
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=device == "cuda",
        persistent_workers=cfg.get("num_workers", 4) > 0,
    )
    model, checkpoint = load_model(variant, checkpoint_path, device)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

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

    metrics = {
        "checkpoint": str(checkpoint_path),
        "variant": variant,
        "model_label": MODEL_REGISTRY[variant]["label"],
        "test_loss": total_loss / total_samples,
        "test_accuracy": total_correct / total_samples,
        "total_samples": total_samples,
        "best_epoch_from_checkpoint": checkpoint.get("epoch"),
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-100 best checkpoint")
    parser.add_argument("--variant", type=str, choices=list(MODEL_REGISTRY.keys()), required=True)
    parser.add_argument("--result_root", type=str, default=str(default_result_root()))
    args = parser.parse_args()
    result_dir = Path(args.result_root) / MODEL_REGISTRY[args.variant]["result_subdir"]
    metrics = evaluate_checkpoint(result_dir, args.variant)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
