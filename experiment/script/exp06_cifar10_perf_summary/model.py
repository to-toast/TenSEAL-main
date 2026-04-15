from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
NUM_CLASSES = 100


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_data_root() -> Path:
    return repo_root() / "experiment" / "cifar" / "cifar100"


def default_result_root() -> Path:
    return repo_root() / "experiment" / "result" / "exp06_cifar10_perf_summary"


def build_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def build_test_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


class SquareActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class ScaledChebyshevT3(nn.Module):
    def __init__(self, beta: float = 0.60) -> None:
        super().__init__()
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.beta * x
        return 4.0 * z * z * z - 3.0 * z


class CIFAR100SquareX1CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1)
        self.act1 = SquareActivation()
        self.fc1 = nn.Linear(8 * 16 * 16, 24)
        self.act2 = SquareActivation()
        self.fc2 = nn.Linear(24, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = torch.flatten(x, 1)
        x = self.act2(self.fc1(x))
        x = self.fc2(x)
        return x

    def architecture_dict(self) -> dict:
        return {
            "input_shape": [3, 32, 32],
            "conv1": {"in_channels": 3, "out_channels": 8, "kernel_size": 4, "stride": 2, "padding": 1},
            "fc1": {"in_features": 8 * 16 * 16, "out_features": 24},
            "fc2": {"in_features": 24, "out_features": NUM_CLASSES},
            "activations": {
                "conv1": "Square",
                "fc1": "Square",
                "fc2": "Linear",
            },
        }


class CIFAR100SquareX2CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1)
        self.act1 = SquareActivation()
        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, stride=2, padding=1)
        self.act2 = SquareActivation()
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.act3 = SquareActivation()
        self.fc2 = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = torch.flatten(x, 1)
        x = self.act3(self.fc1(x))
        x = self.fc2(x)
        return x

    def architecture_dict(self) -> dict:
        return {
            "input_shape": [3, 32, 32],
            "conv1": {"in_channels": 3, "out_channels": 8, "kernel_size": 4, "stride": 2, "padding": 1},
            "conv2": {"in_channels": 8, "out_channels": 16, "kernel_size": 5, "stride": 2, "padding": 1},
            "fc1": {"in_features": 16 * 7 * 7, "out_features": 64},
            "fc2": {"in_features": 64, "out_features": NUM_CLASSES},
            "activations": {
                "conv1": "Square",
                "conv2": "Square",
                "fc1": "Square",
                "fc2": "Linear",
            },
        }


class CIFAR100ChebSquareX2CNN(nn.Module):
    def __init__(self, cheb_beta: float = 0.60) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1)
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, stride=2, padding=1)
        self.act2 = SquareActivation()
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.act3 = SquareActivation()
        self.fc2 = nn.Linear(64, NUM_CLASSES)
        self.cheb_beta = float(cheb_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = torch.flatten(x, 1)
        x = self.act3(self.fc1(x))
        x = self.fc2(x)
        return x

    def architecture_dict(self) -> dict:
        return {
            "input_shape": [3, 32, 32],
            "conv1": {"in_channels": 3, "out_channels": 8, "kernel_size": 4, "stride": 2, "padding": 1},
            "conv2": {"in_channels": 8, "out_channels": 16, "kernel_size": 5, "stride": 2, "padding": 1},
            "fc1": {"in_features": 16 * 7 * 7, "out_features": 64},
            "fc2": {"in_features": 64, "out_features": NUM_CLASSES},
            "activations": {
                "conv1": f"ScaledChebyshevT3(beta={self.cheb_beta})",
                "conv2": "Square",
                "fc1": "Square",
                "fc2": "Linear",
            },
        }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


MODEL_REGISTRY = {
    "square_x1": {
        "label": "Square x1",
        "class": CIFAR100SquareX1CNN,
        "result_subdir": "square_x1",
        "label_smoothing": 0.0,
    },
    "square_x2": {
        "label": "Square x2",
        "class": CIFAR100SquareX2CNN,
        "result_subdir": "square_x2",
        "label_smoothing": 0.0,
    },
    "cheb_square_x2": {
        "label": "Cheb+Square x2",
        "class": CIFAR100ChebSquareX2CNN,
        "result_subdir": "cheb_square_x2",
        "label_smoothing": 0.02,
    },
}
