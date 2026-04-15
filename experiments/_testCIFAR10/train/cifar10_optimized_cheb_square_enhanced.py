#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIFAR-10 优化三层卷积网络训练与测试（增强版）
首层使用切比雪夫激活，其余层使用平方激活
包含混合精度训练、学习率预热、梯度累积、标签平滑、模型EMA等优化
Conv1: 3→16, kernel=3, stride=1, padding=1, Cheb
Conv2: 16→32, kernel=3, stride=2, padding=1, Square
Conv3: 32→64, kernel=3, stride=2, padding=1, Square
FC1: 4096→128 或 4096→256
FC2: 128/256→10
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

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
    output_dir: str = "./cifar10_optimized_cheb_square_results"
    model_name: str = "cifar10_optimized_cheb_square.pt"
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    cheb_beta: float = 0.25
    fc1_out: int = 256  # 128 或 256
    activation: str = "cheb_square"  # 激活方案

    # 优化选项
    use_amp: bool = False  # 自动混合精度训练
    warmup_epochs: int = 0  # 学习率预热轮数
    accum_steps: int = 1  # 梯度累积步数
    label_smoothing: float = 0.0  # 标签平滑系数
    ema_decay: float = 0.0  # EMA衰减率，0表示禁用
    eval_ema: bool = False  # 是否使用EMA模型进行评估


# =========================================================
# 3. 自定义激活函数
# =========================================================
class SquareActivation(nn.Module):
    """平方激活函数，HE友好"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class ScaledChebyshevT3(nn.Module):
    """缩放的三次切比雪夫激活函数，HE友好"""
    def __init__(self, beta: float = 0.25):
        super().__init__()
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.beta * x
        return 4.0 * z * z * z - 3.0 * z


# =========================================================
# 4. CIFAR-10 优化三层HE友好型模型定义
# 架构：3个卷积层 + 2个全连接层 = 5个可学习层
# 输入: 3x32x32 (RGB图像)
# Conv1: 3->16, k=3, s=1, p=1 => 16x32x32
# Conv2: 16->32, k=3, s=2, p=1 => 32x16x16
# Conv3: 32->64, k=3, s=2, p=1 => 64x8x8
# Flatten: 64*8*8 = 4096
# FC1: 4096->fc1_out (128或256)
# FC2: fc1_out->10
# =========================================================
class CIFAR10OptimizedChebSquareCNN(nn.Module):
    """CIFAR-10专用的优化三层HE友好型CNN，首层Cheb激活，其余层Square激活"""
    def __init__(self, cheb_beta: float = 0.25, fc1_out: int = 256):
        super().__init__()
        self.cheb_beta = cheb_beta
        self.fc1_out = fc1_out

        # 卷积层
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)

        # 全连接层
        self.fc1 = nn.Linear(64 * 8 * 8, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)

        # 激活函数
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)  # 第一层用Cheb
        self.act2 = SquareActivation()  # 第二层用Square
        self.act3 = SquareActivation()  # 第三层用Square
        self.act4 = SquareActivation()  # FC1用Square
        # FC2无激活函数（线性层）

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
            "activation_layout": {
                "conv1": f"ScaledChebyshevT3(beta={self.cheb_beta})",
                "conv2": "Square",
                "conv3": "Square",
                "fc1": "Square",
                "fc2": "Linear",
            },
            "conv_layers": [
                {"in_channels": 3, "out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1},
                {"in_channels": 16, "out_channels": 32, "kernel_size": 3, "stride": 2, "padding": 1},
                {"in_channels": 32, "out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1},
            ],
            "fc_layers": [
                {"in_features": 64 * 8 * 8, "out_features": self.fc1_out},
                {"in_features": self.fc1_out, "out_features": 10},
            ],
            "total_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def create_optimized_cnn(cheb_beta: float = 0.25, fc1_out: int = 256) -> CIFAR10OptimizedChebSquareCNN:
    """创建优化的HE友好型CNN"""
    return CIFAR10OptimizedChebSquareCNN(cheb_beta=cheb_beta, fc1_out=fc1_out)


# =========================================================
# 5. 模型EMA包装器
# =========================================================
class ModelEMA:
    """指数移动平均模型包装器"""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.named_parameters() if v.requires_grad}
        self.n_updates = 0

    def update(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = self.shadow[name] * self.decay + param.detach() * (1 - self.decay)
        self.n_updates += 1

    def apply_shadow(self):
        """将EMA参数应用到模型"""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.shadow[name])

    def restore(self):
        """恢复原始模型参数"""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.shadow[name])


# =========================================================
# 6. CIFAR-10 Data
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
# 7. Training helpers
# =========================================================
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    use_amp: bool = False
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    start = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if use_amp and AMP_AVAILABLE:
                with autocast():
                    logits = model(images)
            else:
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
    use_amp: bool = False,
    accum_steps: int = 1,
    ema: Optional[ModelEMA] = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    if use_amp and AMP_AVAILABLE:
        scaler = GradScaler()
    else:
        scaler = None

    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播
        if scaler is not None:
            with autocast():
                logits = model(images)
                loss = criterion(logits, labels) / accum_steps
            scaler.scale(loss).backward()
        else:
            logits = model(images)
            loss = criterion(logits, labels) / accum_steps
            loss.backward()

        total_loss += loss.item() * labels.size(0) * accum_steps
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

        # 梯度累积：每accum_steps步更新一次
        if (batch_idx + 1) % accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            optimizer.zero_grad()

            # 更新EMA
            if ema is not None:
                ema.update()

    # 如果还有未更新的梯度（当总批次数不是accum_steps的整数倍时）
    if total_samples > 0 and (batch_idx + 1) % accum_steps != 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
        optimizer.zero_grad()
        if ema is not None:
            ema.update()

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


def get_lr_warmup_factor(epoch: int, warmup_epochs: int) -> float:
    """学习率预热因子"""
    if warmup_epochs == 0 or epoch > warmup_epochs:
        return 1.0
    return epoch / warmup_epochs


# =========================================================
# 8. Main training function
# =========================================================
def train_cifar10_optimized(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CIFAR-10 优化三层HE友好型CNN训练（增强版）")
    print("=" * 60)
    print(f"设备: {cfg.device}")
    print(f"训练轮数: {cfg.epochs}")
    print(f"批量大小: {cfg.batch_size}")
    print(f"学习率: {cfg.lr}")
    print(f"Chebyshev β: {cfg.cheb_beta}")
    print(f"FC1输出维度: {cfg.fc1_out}")
    print(f"混合精度训练: {cfg.use_amp and AMP_AVAILABLE}")
    print(f"学习率预热轮数: {cfg.warmup_epochs}")
    print(f"梯度累积步数: {cfg.accum_steps}")
    print(f"标签平滑系数: {cfg.label_smoothing}")
    print(f"EMA衰减率: {cfg.ema_decay if cfg.ema_decay > 0 else '禁用'}")
    print()

    # 检查AMP可用性
    if cfg.use_amp and not AMP_AVAILABLE:
        print("警告: AMP不可用，已禁用混合精度训练")
        cfg.use_amp = False

    # 数据加载器
    print("加载CIFAR-10数据集...")
    train_loader, test_loader = build_cifar10_train_test_loaders(cfg)
    print(f"训练样本: {len(train_loader.dataset)}")
    print(f"测试样本: {len(test_loader.dataset)}")

    # 模型、损失函数、优化器
    model = create_optimized_cnn(cheb_beta=cfg.cheb_beta, fc1_out=cfg.fc1_out).to(cfg.device)

    # 标签平滑交叉熵损失
    if cfg.label_smoothing > 0:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    # EMA初始化
    ema = None
    if cfg.ema_decay > 0:
        ema = ModelEMA(model, decay=cfg.ema_decay)

    # 记录训练历史
    model_info = model.get_architecture_info()
    history: Dict[str, Any] = {
        "experiment": "CIFAR10_Optimized_Cheb_Square_CNN_Enhanced",
        "description": "3-layer HE-friendly CNN for CIFAR-10 with Chebyshev (first layer) + Square (other layers) activations, with optimizations",
        "config": asdict(cfg),
        "model": {
            "name": "CIFAR10OptimizedChebSquareCNN",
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

        # 学习率预热
        if cfg.warmup_epochs > 0 and epoch <= cfg.warmup_epochs:
            warmup_factor = get_lr_warmup_factor(epoch, cfg.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = cfg.lr * warmup_factor

        # 训练一个epoch
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg.device,
            cfg.grad_clip_norm, cfg.use_amp, cfg.accum_steps, ema
        )

        # 测试
        eval_model = ema.model if (cfg.eval_ema and ema is not None) else model
        test_metrics = evaluate_model(eval_model, test_loader, criterion, cfg.device, cfg.use_amp)

        # 学习率调度（跳过预热期）
        if epoch > cfg.warmup_epochs:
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
            save_model = ema.model if (cfg.eval_ema and ema is not None) else model
            torch.save({
                "epoch": epoch,
                "model_state_dict": save_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "config": asdict(cfg),
                "model_info": model_info,
            }, best_model_path)

    total_train_time = time.perf_counter() - start_train

    # 最终测试
    final_model = ema.model if (cfg.eval_ema and ema is not None) else model
    final_test_metrics = evaluate_model(final_model, test_loader, criterion, cfg.device, cfg.use_amp)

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
    history_path = output_dir / "cifar10_optimized_cheb_square_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # 保存最终模型
    final_model_path = output_dir / "cifar10_optimized_cheb_square_final.pt"
    torch.save({
        "epoch": cfg.epochs,
        "model_state_dict": final_model.state_dict(),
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
# 9. Main
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 优化三层HE友好型CNN训练（增强版）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="训练批量大小")
    parser.add_argument("--test_batch_size", type=int, default=256, help="测试批量大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="权重衰减")
    parser.add_argument("--grad_clip_norm", type=float, default=5.0, help="梯度裁剪范数")
    parser.add_argument("--data_root", type=str, default="../../../data", help="数据根目录")
    parser.add_argument("--output_dir", type=str, default="./cifar10_optimized_cheb_square_results", help="输出目录")
    parser.add_argument("--model_name", type=str, default="cifar10_optimized_cheb_square.pt", help="模型文件名")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载工作线程数")
    parser.add_argument("--device", type=str, default=None, help="设备 (cuda/cpu)")
    parser.add_argument("--cheb_beta", type=float, default=0.25, help="Chebyshev β参数")
    parser.add_argument("--fc1_out", type=int, default=256, choices=[128, 256], help="FC1输出维度 (128或256)")

    # 优化选项
    parser.add_argument("--amp", action="store_true", help="启用自动混合精度训练")
    parser.add_argument("--warmup_epochs", type=int, default=0, help="学习率预热轮数")
    parser.add_argument("--accum_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="标签平滑系数 (0.0-0.2)")
    parser.add_argument("--ema_decay", type=float, default=0.0, help="EMA衰减率 (0.0表示禁用)")
    parser.add_argument("--eval_ema", action="store_true", help="使用EMA模型进行评估")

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
        cheb_beta=args.cheb_beta,
        fc1_out=args.fc1_out,
        use_amp=args.amp,
        warmup_epochs=args.warmup_epochs,
        accum_steps=args.accum_steps,
        label_smoothing=args.label_smoothing,
        ema_decay=args.ema_decay,
        eval_ema=args.eval_ema,
    )

    train_cifar10_optimized(cfg)


if __name__ == "__main__":
    main()