import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =====================================
# 1. Reproducibility
# =====================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================
# 2. Config
# =====================================
@dataclass
class B2Config:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-5
    data_root: str = "./data"
    output_dir: str = "./B2"
    model_name: str = "b2_square_mnist.pt"
    num_workers: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip_norm: float = 5.0


# =====================================
# 3. Model
# B2: plaintext model trained with Square activation
# =====================================
class SquareActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class B2SquareCNN(nn.Module):
    """
    B2 model: same architecture as A-group / B1,
    but trained from scratch with Square activation.

    Input: 1 x 28 x 28
    Conv1: 1 -> 4, kernel=7, stride=3, padding=0
    Output feature map: 4 x 8 x 8
    Flatten: 256
    FC1: 256 -> 64
    FC2: 64 -> 10
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=7, stride=3, padding=0)
        self.act1 = SquareActivation()
        self.fc1 = nn.Linear(4 * 8 * 8, 64)
        self.act2 = SquareActivation()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = torch.flatten(x, 1)
        x = self.act2(self.fc1(x))
        x = self.fc2(x)
        return x


# =====================================
# 4. Data
# =====================================
def build_dataloaders(cfg: B2Config) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = datasets.MNIST(
        root=cfg.data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=cfg.data_root,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    return train_loader, test_loader


# =====================================
# 5. Evaluation / Training helpers
# =====================================
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    start = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)
    end = time.perf_counter()

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "inference_time_seconds": end - start,
        "avg_inference_time_per_sample_ms": (end - start) * 1000 / total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    grad_clip_norm: float,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


# =====================================
# 6. Main B2 experiment
# =====================================
def run_b2_experiment(cfg: B2Config) -> None:
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = build_dataloaders(cfg)

    model = B2SquareCNN().to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {
        "experiment": "B2",
        "description": "Train a plaintext Square-activation model from scratch",
        "config": asdict(cfg),
        "model": {
            "name": "B2SquareCNN",
            "activation": "square",
            "architecture": {
                "input_shape": [1, 28, 28],
                "conv1": {
                    "in_channels": 1,
                    "out_channels": 4,
                    "kernel_size": 7,
                    "stride": 3,
                    "padding": 0,
                },
                "fc1_in": 256,
                "fc1_out": 64,
                "fc2_out": 10,
            },
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "epochs": [],
    }

    best_acc = 0.0
    best_model_path = output_dir / cfg.model_name

    train_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=cfg.device,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        test_metrics = evaluate(model, test_loader, criterion, cfg.device)
        scheduler.step()

        epoch_end = time.perf_counter()

        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_inference_time_seconds": test_metrics["inference_time_seconds"],
            "avg_test_inference_time_per_sample_ms": test_metrics["avg_inference_time_per_sample_ms"],
            "epoch_time_seconds": epoch_end - epoch_start,
        }
        history["epochs"].append(record)

        print(
            f"Epoch [{epoch}/{cfg.epochs}] | "
            f"LR: {record['learning_rate']:.6f} | "
            f"Train Loss: {record['train_loss']:.4f} | "
            f"Train Acc: {record['train_accuracy']:.4%} | "
            f"Test Loss: {record['test_loss']:.4f} | "
            f"Test Acc: {record['test_accuracy']:.4%} | "
            f"Epoch Time: {record['epoch_time_seconds']:.2f}s"
        )

        if record["test_accuracy"] > best_acc:
            best_acc = record["test_accuracy"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "best_test_accuracy": best_acc,
                    "experiment": "B2",
                    "activation": "square",
                },
                best_model_path,
            )

    train_end = time.perf_counter()

    final_test_metrics = evaluate(model, test_loader, criterion, cfg.device)

    history["summary"] = {
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_test_metrics["accuracy"],
        "final_test_loss": final_test_metrics["loss"],
        "final_test_inference_time_seconds": final_test_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_test_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": train_end - train_start,
        "best_model_path": str(best_model_path),
    }

    with open(output_dir / "b2_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("B2 实验完成：Square 明文模型从头训练")
    print("=" * 70)
    print(f"Best Test Accuracy: {history['summary']['best_test_accuracy']:.4%}")
    print(f"Final Test Accuracy: {history['summary']['final_test_accuracy']:.4%}")
    print(f"Final Test Loss: {history['summary']['final_test_loss']:.6f}")
    print(f"Final Inference Time (test set): {history['summary']['final_test_inference_time_seconds']:.4f}s")
    print(f"Average Inference Time per Sample: {history['summary']['final_avg_test_inference_time_per_sample_ms']:.6f} ms")
    print(f"Total Training Time: {history['summary']['total_training_time_seconds']:.2f}s")
    print(f"Best model saved to: {history['summary']['best_model_path']}")
    print(f"History saved to: {output_dir / 'b2_history.json'}")


if __name__ == "__main__":
    config = B2Config()
    run_b2_experiment(config)
