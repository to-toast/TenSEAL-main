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


# =========================
# 1. Reproducibility
# =========================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# 2. Config
# =========================
@dataclass
class Config:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    data_root: str = "./data"
    save_dir: str = "./A"
    model_name: str = "a_group_relu_mnist.pt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 2


# =========================
# 3. A-group model
# Plaintext ReLU CNN
# =========================
class AGroupReLUCNN(nn.Module):
    """
    A组：明文 ReLU 实验模型
    结构尽量与后续 B/C 组保持接近：
    - 单卷积层
    - 不使用池化
    - 用 stride 卷积进行下采样
    - 激活函数为 ReLU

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
        self.relu1 = nn.ReLU()

        self.fc1 = nn.Linear(4 * 8 * 8, 64)
        self.relu2 = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = torch.flatten(x, 1)
        x = self.relu2(self.fc1(x))
        x = self.fc2(x)
        return x


# =========================
# 4. Data
# =========================
def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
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


# =========================
# 5. Metrics
# =========================
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct / total


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    infer_start = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)
    infer_end = time.perf_counter()

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "inference_time_seconds": infer_end - infer_start,
        "avg_inference_time_per_sample_ms": (infer_end - infer_start) * 1000 / total_samples,
    }


# =========================
# 6. Training
# =========================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


# =========================
# 7. Main experiment
# =========================
def run_experiment(cfg: Config) -> None:
    set_seed(cfg.seed)

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = build_dataloaders(cfg)

    model = AGroupReLUCNN().to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history = {
        "config": asdict(cfg),
        "model": {
            "name": "AGroupReLUCNN",
            "description": "Plaintext ReLU CNN for Group A on MNIST",
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "epochs": [],
    }

    best_acc = 0.0
    best_model_path = save_dir / cfg.model_name

    training_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device)
        test_metrics = evaluate(model, test_loader, criterion, cfg.device)

        epoch_end = time.perf_counter()

        record = {
            "epoch": epoch,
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
                },
                best_model_path,
            )

    training_end = time.perf_counter()

    final_test_metrics = evaluate(model, test_loader, criterion, cfg.device)

    summary = {
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_test_metrics["accuracy"],
        "final_test_loss": final_test_metrics["loss"],
        "final_test_inference_time_seconds": final_test_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_test_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": training_end - training_start,
        "model_path": str(best_model_path),
    }
    history["summary"] = summary

    with open(save_dir / "a_group_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("A组实验完成")
    print("=" * 60)
    print(f"Best Test Accuracy: {summary['best_test_accuracy']:.4%}")
    print(f"Final Test Accuracy: {summary['final_test_accuracy']:.4%}")
    print(f"Final Test Loss: {summary['final_test_loss']:.6f}")
    print(f"Final Inference Time (test set): {summary['final_test_inference_time_seconds']:.4f}s")
    print(f"Average Inference Time per Sample: {summary['final_avg_test_inference_time_per_sample_ms']:.6f} ms")
    print(f"Total Training Time: {summary['total_training_time_seconds']:.2f}s")
    print(f"Best model saved to: {summary['model_path']}")


if __name__ == "__main__":
    config = Config()
    run_experiment(config)
