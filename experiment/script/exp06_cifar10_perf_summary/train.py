from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets

from model import (
    MODEL_REGISTRY,
    build_test_transform,
    build_train_transform,
    count_trainable_parameters,
    default_data_root,
    default_result_root,
)


@dataclass
class TrainConfig:
    variant: str = "square_x1"
    experiment_name: str = "exp06_cifar10_perf_summary"
    dataset: str = "CIFAR-100"
    seed: int = 42
    epochs: int = 60
    batch_size: int = 128
    test_batch_size: int = 256
    learning_rate: float = 7.5e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    warmup_epochs: int = 2
    num_workers: int = 4
    cheb_beta: float = 0.60
    label_smoothing: float = 0.0
    use_amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_root: str = str(default_data_root())
    dataset_dir: str = str(default_data_root() / "cifar-100-python")
    result_root: str = str(default_result_root())
    best_checkpoint_name: str = "best.pt"
    final_checkpoint_name: str = "final.pt"
    history_name: str = "history.json"
    config_name: str = "resolved_config.json"
    notes: str = ""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def load_config(config_path: Path | None) -> TrainConfig:
    cfg = TrainConfig()
    if config_path is None or not config_path.exists():
        return cfg
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    merged = asdict(cfg)
    valid_keys = {field.name for field in dataclass_fields(TrainConfig)}
    merged.update({key: value for key, value in raw.items() if key in valid_keys})
    return TrainConfig(**merged)


def build_model_and_metadata(cfg: TrainConfig):
    spec = MODEL_REGISTRY[cfg.variant]
    model_cls = spec["class"]
    if cfg.variant == "cheb_square_x2":
        model = model_cls(cheb_beta=cfg.cheb_beta).to(cfg.device)
    else:
        model = model_cls().to(cfg.device)
    return model, spec


def resolve_result_dir(cfg: TrainConfig) -> Path:
    spec = MODEL_REGISTRY[cfg.variant]
    return Path(cfg.result_root) / spec["result_subdir"]


def build_loaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader]:
    data_root = Path(cfg.data_root)
    cifar_dir = data_root / "cifar-100-python"
    if not cifar_dir.exists():
        raise FileNotFoundError(f"CIFAR-100 dataset not found: {cifar_dir}")

    train_set = datasets.CIFAR100(
        root=str(data_root),
        train=True,
        download=False,
        transform=build_train_transform(),
    )
    test_set = datasets.CIFAR100(
        root=str(data_root),
        train=False,
        download=False,
        transform=build_test_transform(),
    )
    cpu_workers = os.cpu_count() or 0
    worker_count = max(0, min(cfg.num_workers, cpu_workers)) if cpu_workers else max(0, cfg.num_workers)
    common_loader_args = {
        "num_workers": worker_count,
        "pin_memory": cfg.device == "cuda",
        "persistent_workers": worker_count > 0,
    }
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, **common_loader_args)
    test_loader = DataLoader(test_set, batch_size=cfg.test_batch_size, shuffle=False, **common_loader_args)
    return train_loader, test_loader


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return (logits.argmax(dim=1) == labels).sum().item()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    cfg: TrainConfig,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in loader:
        images = images.to(cfg.device, non_blocking=True)
        labels = labels.to(cfg.device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", enabled=cfg.device == "cuda" and cfg.use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += accuracy_from_logits(logits, labels)
        total_samples += batch_size
    return {"loss": total_loss / total_samples, "accuracy": total_correct / total_samples}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, cfg: TrainConfig) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    start = time.perf_counter()
    for images, labels in loader:
        images = images.to(cfg.device, non_blocking=True)
        labels = labels.to(cfg.device, non_blocking=True)
        with autocast(device_type="cuda", enabled=cfg.device == "cuda" and cfg.use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += accuracy_from_logits(logits, labels)
        total_samples += batch_size
    elapsed = time.perf_counter() - start
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "inference_time_seconds": elapsed,
        "avg_inference_time_per_sample_ms": elapsed * 1000.0 / total_samples,
    }


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig):
    total_cosine_epochs = max(1, cfg.epochs - cfg.warmup_epochs)
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_cosine_epochs)


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-100 plaintext training for three HE-friendly variants")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--variant", type=str, choices=list(MODEL_REGISTRY.keys()), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--cheb_beta", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config) if args.config else None)
    if args.variant is not None:
        cfg.variant = args.variant
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.device is not None:
        cfg.device = args.device
    if args.cheb_beta is not None:
        cfg.cheb_beta = args.cheb_beta
    cfg.device = resolve_device(cfg.device)
    cfg.label_smoothing = MODEL_REGISTRY[cfg.variant]["label_smoothing"]

    set_seed(cfg.seed)
    if cfg.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    result_dir = resolve_result_dir(cfg)
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / cfg.config_name).open("w", encoding="utf-8") as handle:
        json.dump(asdict(cfg), handle, indent=2, ensure_ascii=False)

    train_loader, test_loader = build_loaders(cfg)
    model, spec = build_model_and_metadata(cfg)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler("cuda", enabled=cfg.device == "cuda" and cfg.use_amp)

    history: dict[str, Any] = {
        "experiment": cfg.experiment_name,
        "dataset": cfg.dataset,
        "variant": cfg.variant,
        "model_label": spec["label"],
        "config": asdict(cfg),
        "model": {
            "trainable_parameters": count_trainable_parameters(model),
            "architecture": model.architecture_dict(),
        },
        "epochs": [],
    }

    best_accuracy = 0.0
    best_epoch = 0
    train_start = time.perf_counter()

    print("=" * 72)
    print(f"{cfg.experiment_name} | variant={cfg.variant} | dataset=CIFAR-100")
    print("=" * 72)
    print(f"device={cfg.device} epochs={cfg.epochs} batch_size={cfg.batch_size} lr={cfg.learning_rate}")
    print(f"data_root={cfg.data_root}")
    print(f"result_dir={result_dir}")

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        if epoch <= cfg.warmup_epochs:
            warmup_scale = epoch / max(1, cfg.warmup_epochs)
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * warmup_scale
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, cfg)
        test_metrics = evaluate(model, test_loader, criterion, cfg)
        if epoch > cfg.warmup_epochs:
            scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        record = {
            "epoch": epoch,
            "learning_rate": current_lr(optimizer),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "epoch_time_seconds": epoch_seconds,
            "test_inference_time_seconds": test_metrics["inference_time_seconds"],
            "avg_test_inference_time_per_sample_ms": test_metrics["avg_inference_time_per_sample_ms"],
        }
        history["epochs"].append(record)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | lr={record['learning_rate']:.2e} | "
            f"train_loss={record['train_loss']:.4f} | train_acc={record['train_accuracy']:.4f} | "
            f"test_loss={record['test_loss']:.4f} | test_acc={record['test_accuracy']:.4f} | "
            f"time={record['epoch_time_seconds']:.1f}s"
        )
        if record["test_accuracy"] >= best_accuracy:
            best_accuracy = record["test_accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": asdict(cfg),
                    "record": record,
                },
                result_dir / cfg.best_checkpoint_name,
            )

    total_training_seconds = time.perf_counter() - train_start
    final_metrics = evaluate(model, test_loader, criterion, cfg)
    history["summary"] = {
        "best_epoch": best_epoch,
        "best_test_accuracy": best_accuracy,
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_loss": final_metrics["loss"],
        "final_avg_test_inference_time_per_sample_ms": final_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": total_training_seconds,
    }

    with (result_dir / cfg.history_name).open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2, ensure_ascii=False)
    torch.save(
        {
            "epoch": cfg.epochs,
            "model_state_dict": model.state_dict(),
            "config": asdict(cfg),
            "final_metrics": final_metrics,
        },
        result_dir / cfg.final_checkpoint_name,
    )

    print("-" * 72)
    print(
        "training finished | "
        f"best_acc={best_accuracy:.4f} (epoch {best_epoch}) | "
        f"final_acc={final_metrics['accuracy']:.4f} | "
        f"total_time={math.floor(total_training_seconds)}s"
    )


if __name__ == "__main__":
    main()
