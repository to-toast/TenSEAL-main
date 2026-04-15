#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIFAR-10 5层HE友好型CNN训练与测试
基于HEFriendlyCNN灵活架构，配置为5个可学习层（3个卷积层 + 2个全连接层）
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 自定义激活函数和模型类

# =========================================================
# 1. Setup
# =========================================================
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =========================================================
# 2. Config
# =========================================================
@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 60  # CIFAR-10需要更多训练轮次
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    data_root: str = "../../../data"
    output_dir: str = "./cifar10_five_layer_results"
    model_name: str = "cifar10_five_layer.pt"
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    activation: str = "square"  # HE友好激活函数


# =========================================================
# 3. CIFAR-10 5层HE友好型模型定义
# 架构：3个卷积层 + 2个全连接层 = 5个可学习层
# 输入: 3x32x32 (RGB图像)
# Conv1: 3->16, k=3, s=1, p=1 => 16x32x32
# Conv2: 16->32, k=3, s=2, p=1 => 32x16x16
# Conv3: 32->64, k=3, s=2, p=1 => 64x8x8
# Flatten: 64*8*8 = 4096
# FC1: 4096->256
# FC2: 256->10
# =========================================================
class SquareActivation(nn.Module):
    """平方激活函数，HE友好"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class ReLUActivation(nn.Module):
    """ReLU激活函数，用于对比"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


class CIFAR10FiveLayerCNN(nn.Module):
    """CIFAR-10专用的5层HE友好型CNN"""
    def __init__(self, activation: str = "square"):
        super().__init__()
        self.activation_name = activation.lower()

        # 卷积层
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)

        # 全连接层
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)

        # 激活函数
        self._make_activations()

    def _make_activations(self):
        """创建激活函数层"""
        if self.activation_name == "square":
            act_class = SquareActivation
        elif self.activation_name == "relu":
            act_class = ReLUActivation
        else:
            raise ValueError(f"不支持的激活函数: {self.activation_name}")

        self.act1 = act_class()
        self.act2 = act_class()
        self.act3 = act_class()
        self.act4 = act_class()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = self.act3(self.conv3(x))
        x = torch.flatten(x, 1)
        x = self.act4(self.fc1(x))
        x = self.fc2(x)
        return x

    def get_architecture_info(self) -> Dict[str, Any]:
        """获取模型架构信息"""
        return {
            "input_shape": [3, 32, 32],
            "activation": self.activation_name,
            "conv_layers": [
                {"in_channels": 3, "out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1},
                {"in_channels": 16, "out_channels": 32, "kernel_size": 3, "stride": 2, "padding": 1},
                {"in_channels": 32, "out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1},
            ],
            "fc_layers": [
                {"in_features": 64 * 8 * 8, "out_features": 256},
                {"in_features": 256, "out_features": 10},
            ],
            "total_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def create_cifar10_five_layer_cnn(activation: str = "square") -> CIFAR10FiveLayerCNN:
    """创建针对CIFAR-10的5层HE友好型CNN"""
    return CIFAR10FiveLayerCNN(activation=activation)


# =========================================================
# 4. CIFAR-10 Data
# =========================================================
def build_cifar10_train_test_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    # CIFAR-10数据增强和归一化
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])

    # 加载CIFAR-10数据集
    train_dataset = datasets.CIFAR10(
        root=cfg.data_root,
        train=True,
        download=False,  # 使用现有数据集，不下载
        transform=train_transform
    )

    test_dataset = datasets.CIFAR10(
        root=cfg.data_root,
        train=False,
        download=False,
        transform=test_transform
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


# =========================================================
# 5. Training helpers
# =========================================================
def evaluate_plain(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, float]:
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


# =========================================================
# 6. Main training function
# =========================================================
def train_cifar10_five_layer(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CIFAR-10 5层HE友好型CNN训练")
    print("=" * 60)
    print(f"设备: {cfg.device}")
    print(f"训练轮数: {cfg.epochs}")
    print(f"批量大小: {cfg.batch_size}")
    print(f"学习率: {cfg.lr}")
    print(f"激活函数: {cfg.activation}")
    print()

    # 数据加载器
    print("加载CIFAR-10数据集...")
    train_loader, test_loader = build_cifar10_train_test_loaders(cfg)
    print(f"训练样本: {len(train_loader.dataset)}")
    print(f"测试样本: {len(test_loader.dataset)}")

    # 模型、损失函数、优化器
    model = create_cifar10_five_layer_cnn(activation=cfg.activation).to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    # 记录训练历史
    model_info = model.get_architecture_info()
    history: Dict[str, Any] = {
        "experiment": "CIFAR10_FiveLayer_HEFriendly_CNN",
        "description": "5-layer HE-friendly CNN for CIFAR-10 with Square activations (3 conv + 2 fc layers)",
        "config": asdict(cfg),
        "model": {
            "name": "CIFAR10FiveLayerCNN",
            "architecture": model_info,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "epochs": [],
    }

    best_acc = 0.0
    best_model_path = output_dir / cfg.model_name
    start_train = time.perf_counter()

    print("\n开始训练...")
    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()

        # 训练一个epoch
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, cfg.grad_clip_norm)

        # 测试
        test_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)

        scheduler.step()
        epoch_end = time.perf_counter()

        # 记录epoch数据
        rec = {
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
        history["epochs"].append(rec)

        # 输出进度
        print(f"Epoch {epoch:3d}/{cfg.epochs} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"Train Loss: {train_metrics['loss']:.4f} | "
              f"Train Acc: {train_metrics['accuracy']:.4f} | "
              f"Test Loss: {test_metrics['loss']:.4f} | "
              f"Test Acc: {test_metrics['accuracy']:.4f}")

        # 保存最佳模型
        if test_metrics["accuracy"] > best_acc:
            best_acc = test_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "config": asdict(cfg),
                "model_info": model_info,
            }, best_model_path)

    total_train_time = time.perf_counter() - start_train

    # 最终测试
    final_test_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)

    # 汇总结果
    history["summary"] = {
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_test_metrics["accuracy"],
        "final_test_loss": final_test_metrics["loss"],
        "final_test_inference_time_seconds": final_test_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_test_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": total_train_time,
        "model_path": str(best_model_path),
    }

    # 保存训练历史
    history_path = output_dir / "cifar10_five_layer_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # 保存最终模型
    final_model_path = output_dir / "cifar10_five_layer_final.pt"
    torch.save({
        "epoch": cfg.epochs,
        "model_state_dict": model.state_dict(),
        "config": asdict(cfg),
        "model_info": model_info,
        "test_accuracy": final_test_metrics["accuracy"],
        "test_loss": final_test_metrics["loss"],
    }, final_model_path)

    # 输出最终结果
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳测试准确率: {best_acc:.4f}")
    print(f"最终测试准确率: {final_test_metrics['accuracy']:.4f}")
    print(f"最终测试损失: {final_test_metrics['loss']:.6f}")
    print(f"总训练时间: {total_train_time:.1f}秒")
    print(f"单样本平均推理时间: {final_test_metrics['avg_inference_time_per_sample_ms']:.2f}毫秒")
    print(f"模型参数量: {history['model']['trainable_parameters']:,}")
    print(f"训练历史保存至: {history_path}")
    print(f"最佳模型保存至: {best_model_path}")
    print(f"最终模型保存至: {final_model_path}")


# =========================================================
# 7. Main
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 5层HE友好型CNN训练")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="训练批量大小")
    parser.add_argument("--test_batch_size", type=int, default=256, help="测试批量大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="权重衰减")
    parser.add_argument("--grad_clip_norm", type=float, default=5.0, help="梯度裁剪范数")
    parser.add_argument("--data_root", type=str, default="../../../data", help="数据根目录")
    parser.add_argument("--output_dir", type=str, default="./cifar10_five_layer_results", help="输出目录")
    parser.add_argument("--model_name", type=str, default="cifar10_five_layer.pt", help="模型文件名")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载工作线程数")
    parser.add_argument("--device", type=str, default=None, help="设备 (cuda/cpu)")
    parser.add_argument("--activation", type=str, default="square", help="激活函数 (square/relu)")

    args = parser.parse_args()

    # 设置设备
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        data_root=args.data_root,
        output_dir=args.output_dir,
        model_name=args.model_name,
        num_workers=args.num_workers,
        device=args.device,
        activation=args.activation,
    )

    train_cifar10_five_layer(cfg)


if __name__ == "__main__":
    main()