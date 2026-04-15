import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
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
class B1Config:
    seed: int = 42
    data_root: str = "./data"
    checkpoint_path: str = "./A/a_group_relu_mnist.pt"
    output_dir: str = "./B1"
    test_batch_size: int = 256
    num_workers: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================
# 3. Models
# A-group compatible models
# =====================================
class SquareActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class AGroupCompatibleCNN(nn.Module):
    """
    Must match A-group architecture exactly.

    Input: 1 x 28 x 28
    Conv1: 1 -> 4, kernel=7, stride=3, padding=0
    Output feature map: 4 x 8 x 8
    Flatten: 256
    FC1: 256 -> 64
    FC2: 64 -> 10
    """

    def __init__(self, activation: str = "relu"):
        super().__init__()
        act = activation.lower()
        if act not in ["relu", "square"]:
            raise ValueError("activation must be 'relu' or 'square'")

        self.activation_name = act
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=7, stride=3, padding=0)
        self.act1 = nn.ReLU() if act == "relu" else SquareActivation()

        self.fc1 = nn.Linear(4 * 8 * 8, 64)
        self.act2 = nn.ReLU() if act == "relu" else SquareActivation()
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
def build_test_loader(cfg: B1Config) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_dataset = datasets.MNIST(
        root=cfg.data_root,
        train=False,
        download=True,
        transform=transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    return test_loader


# =====================================
# 5. Checkpoint utilities
# =====================================
def load_checkpoint(checkpoint_path: str, device: str) -> Dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format: expected a dict")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint missing 'model_state_dict'")
    return checkpoint


def build_b1_models(checkpoint_path: str, device: str) -> Tuple[nn.Module, nn.Module, Dict]:
    """
    Build two models for B1:
    1. relu_model   : original A-group model with trained weights
    2. square_model : same weights, but ReLU replaced by Square

    No retraining is performed.
    """
    checkpoint = load_checkpoint(checkpoint_path, device)
    state_dict = checkpoint["model_state_dict"]

    relu_model = AGroupCompatibleCNN(activation="relu").to(device)
    square_model = AGroupCompatibleCNN(activation="square").to(device)

    relu_model.load_state_dict(state_dict)
    square_model.load_state_dict(state_dict)

    relu_model.eval()
    square_model.eval()

    for p in relu_model.parameters():
        p.requires_grad = False
    for p in square_model.parameters():
        p.requires_grad = False

    return relu_model, square_model, checkpoint


# =====================================
# 6. Evaluation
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


# =====================================
# 7. Main B1 experiment
# =====================================
def run_b1_experiment(cfg: B1Config) -> None:
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(cfg.checkpoint_path).exists():
        raise FileNotFoundError(
            f"A-group checkpoint not found: {cfg.checkpoint_path}\n"
            f"Please make sure your A-group best model exists at this path."
        )

    test_loader = build_test_loader(cfg)
    criterion = nn.CrossEntropyLoss()

    relu_model, square_model, checkpoint = build_b1_models(cfg.checkpoint_path, cfg.device)

    relu_metrics = evaluate(relu_model, test_loader, criterion, cfg.device)
    square_metrics = evaluate(square_model, test_loader, criterion, cfg.device)

    result = {
        "experiment": "B1",
        "description": "Replace ReLU with Square using A-group trained weights, no retraining, plaintext evaluation only",
        "config": asdict(cfg),
        "checkpoint_info": {
            "checkpoint_path": cfg.checkpoint_path,
            "best_test_accuracy_from_a_group": checkpoint.get("best_test_accuracy", None),
        },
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
        "relu_model_metrics": relu_metrics,
        "square_replaced_model_metrics": square_metrics,
        "comparison": {
            "accuracy_drop": relu_metrics["accuracy"] - square_metrics["accuracy"],
            "loss_increase": square_metrics["loss"] - relu_metrics["loss"],
            "inference_time_difference_seconds": square_metrics["inference_time_seconds"] - relu_metrics["inference_time_seconds"],
            "avg_inference_time_difference_ms": square_metrics["avg_inference_time_per_sample_ms"] - relu_metrics["avg_inference_time_per_sample_ms"],
        },
    }

    with open(output_dir / "b1_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("B1 实验完成：使用 A 组权重，将 ReLU 替换为 Square，不重新训练，只做明文测试")
    print("=" * 70)
    print(f"A-group checkpoint: {cfg.checkpoint_path}")
    print()
    print("[ReLU model from A-group weights]")
    print(f"  Accuracy: {relu_metrics['accuracy']:.4%}")
    print(f"  Loss: {relu_metrics['loss']:.6f}")
    print(f"  Inference time: {relu_metrics['inference_time_seconds']:.4f}s")
    print(f"  Avg per sample: {relu_metrics['avg_inference_time_per_sample_ms']:.6f} ms")
    print()
    print("[Square-replaced model with same weights]")
    print(f"  Accuracy: {square_metrics['accuracy']:.4%}")
    print(f"  Loss: {square_metrics['loss']:.6f}")
    print(f"  Inference time: {square_metrics['inference_time_seconds']:.4f}s")
    print(f"  Avg per sample: {square_metrics['avg_inference_time_per_sample_ms']:.6f} ms")
    print()
    print("[Comparison]")
    print(f"  Accuracy drop: {result['comparison']['accuracy_drop']:.4%}")
    print(f"  Loss increase: {result['comparison']['loss_increase']:.6f}")
    print(f"  Inference time difference: {result['comparison']['inference_time_difference_seconds']:.6f}s")
    print(f"  Avg per sample difference: {result['comparison']['avg_inference_time_difference_ms']:.6f} ms")
    print()
    print(f"Results saved to: {output_dir / 'b1_results.json'}")


if __name__ == "__main__":
    config = B1Config()
    run_b1_experiment(config)
