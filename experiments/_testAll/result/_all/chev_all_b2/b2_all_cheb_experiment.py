#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B2架构全Chebyshev实验：所有非线性层均采用三阶缩放切比雪夫逼近
基于B2实验架构，但将所有激活函数替换为ScaledChebyshevT3
"""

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
class B2AllChebConfig:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-5
    data_root: str = "./data"
    output_dir: str = "./_all/chev_all_b2"
    model_name: str = "b2_all_cheb_mnist.pt"
    num_workers: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip_norm: float = 5.0
    cheb_beta: float = 0.25  # Chebyshev缩放参数


# =====================================
# 3. Model
# B2架构，但所有激活函数使用ScaledChebyshevT3
# =====================================
class ScaledChebyshevT3(nn.Module):
    """三阶缩放切比雪夫多项式激活函数：4(βx)³ - 3(βx)"""
    def __init__(self, beta: float = 0.25):
        super().__init__()
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.beta * x
        return 4.0 * z * z * z - 3.0 * z


class B2AllChebCNN(nn.Module):
    """
    B2模型架构，但所有非线性层使用ScaledChebyshevT3激活

    Input: 1 x 28 x 28
    Conv1: 1 -> 4, kernel=7, stride=3, padding=0
    Output feature map: 4 x 8 x 8
    Flatten: 256
    FC1: 256 -> 64
    FC2: 64 -> 10

    所有激活函数: ScaledChebyshevT3(beta=cheb_beta)
    """

    def __init__(self, cheb_beta: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=7, stride=3, padding=0)
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)
        self.fc1 = nn.Linear(4 * 8 * 8, 64)
        self.act2 = ScaledChebyshevT3(beta=cheb_beta)
        self.fc2 = nn.Linear(64, 10)
        self.cheb_beta = float(cheb_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = torch.flatten(x, 1)
        x = self.act2(self.fc1(x))
        x = self.fc2(x)
        return x


# =====================================
# 4. Data
# =====================================
def build_dataloaders(cfg: B2AllChebConfig) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = datasets.MNIST(
        root=cfg.data_root,
        train=True,
        download=False,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=cfg.data_root,
        train=False,
        download=False,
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
# 6. Main B2全Chebyshev实验
# =====================================
def run_b2_all_cheb_experiment(cfg: B2AllChebConfig) -> None:
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = build_dataloaders(cfg)

    # 模型
    model = B2AllChebCNN(cheb_beta=cfg.cheb_beta).to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5, 10, 15], gamma=0.5)

    # 训练历史记录
    history = {
        "experiment": "B2_AllChebyshev_Plaintext",
        "description": "B2 architecture with ALL layers using ScaledChebyshevT3 activation",
        "config": asdict(cfg),
        "model": {
            "name": "B2AllChebCNN",
            "architecture": {
                "input_shape": [1, 28, 28],
                "conv1": [1, 4, 7, 3, 0],  # in_ch, out_ch, kernel, stride, padding
                "flatten_dim": 4 * 8 * 8,
                "fc1": [256, 64],
                "fc2": [64, 10]
            },
            "activation_layout": {
                "conv1": f"ScaledChebyshevT3(beta={cfg.cheb_beta})",
                "fc1": f"ScaledChebyshevT3(beta={cfg.cheb_beta})",
                "fc2": "Linear"
            }
        },
        "epochs": [],
        "summary": {}
    }

    best_test_accuracy = 0.0
    best_model_path = output_dir / "best_b2_all_cheb.pt"

    print(f"开始训练 B2全Chebyshev 模型 (β={cfg.cheb_beta})")
    print(f"设备: {cfg.device}")
    print(f"输出目录: {output_dir}")

    for epoch in range(1, cfg.epochs + 1):
        # 训练一个epoch
        train_start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, cfg.grad_clip_norm)
        train_time = time.perf_counter() - train_start

        # 评估
        test_metrics = evaluate(model, test_loader, criterion, cfg.device)
        test_accuracy = test_metrics["accuracy"]
        test_loss = test_metrics["loss"]

        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # 保存最佳模型
        if test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_accuracy": test_accuracy,
                "config": asdict(cfg),
            }, best_model_path)

        # 记录历史
        history["epochs"].append({
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_inference_time_seconds": test_metrics["inference_time_seconds"],
            "avg_test_inference_time_per_sample_ms": test_metrics["avg_inference_time_per_sample_ms"],
            "epoch_time_seconds": train_time,
        })

        print(f"Epoch {epoch:2d}/{cfg.epochs}: "
              f"LR={current_lr:.6f}, "
              f"Train Loss={train_metrics['loss']:.4f}, Train Acc={train_metrics['accuracy']:.4f}, "
              f"Test Loss={test_loss:.4f}, Test Acc={test_accuracy:.4f}, "
              f"Time={train_time:.2f}s")

    # 最终评估
    final_metrics = evaluate(model, test_loader, criterion, cfg.device)
    history["summary"] = {
        "best_test_accuracy": best_test_accuracy,
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_loss": final_metrics["loss"],
        "final_test_inference_time_seconds": final_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": sum(e["epoch_time_seconds"] for e in history["epochs"]),
        "best_model_path": str(best_model_path),
    }

    # 保存最终模型
    final_model_path = output_dir / cfg.model_name
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": asdict(cfg),
        "history": history,
        "best_test_accuracy": best_test_accuracy,
    }, final_model_path)

    # 保存训练历史
    history_path = output_dir / "b2_all_cheb_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\n训练完成!")
    print(f"最佳测试准确率: {best_test_accuracy:.4f}")
    print(f"最终测试准确率: {final_metrics['accuracy']:.4f}")
    print(f"模型保存到: {final_model_path}")
    print(f"训练历史保存到: {history_path}")


# =====================================
# 7. 主函数
# =====================================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="B2全Chebyshev实验")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率")
    parser.add_argument("--batch_size", type=int, default=64, help="批量大小")
    parser.add_argument("--output_dir", type=str, default="./_all/chev_all_b2", help="输出目录")
    parser.add_argument("--device", type=str, default="cuda", help="设备(cuda/cpu)")
    parser.add_argument("--cheb_beta", type=float, default=0.25, help="Chebyshev缩放参数β")

    args = parser.parse_args()

    config = B2AllChebConfig(
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        device=args.device,
        cheb_beta=args.cheb_beta,
    )

    run_b2_all_cheb_experiment(config)


if __name__ == "__main__":
    main()