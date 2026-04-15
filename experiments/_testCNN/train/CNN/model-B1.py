import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any


class SquareActivation(nn.Module):
    """Polynomial activation for B1/B2/C experiments."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class HEFriendlyCNN(nn.Module):
    """
    CNN with the same trainable layers for ReLU / Square variants.
    This is important for B1:
    - same Conv/FC weights
    - only activation changes
    - no retraining required for replacement test

    Default architecture matches A-group MNIST model:
    Input: 1 x 28 x 28
    Conv1: 1 -> 4, kernel=7, stride=3, padding=0
    Feature map: 4 x 8 x 8
    FC1: 256 -> 64
    FC2: 64 -> 10
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (1, 28, 28),
        conv_channels: List[int] = None,
        conv_kernels: List[int] = None,
        conv_strides: List[int] = None,
        conv_paddings: List[int] = None,
        fc_sizes: List[int] = None,
        activation: str = "relu",
        num_classes: int = 10,
    ):
        super().__init__()

        if conv_channels is None:
            conv_channels = [4]
        if conv_kernels is None:
            conv_kernels = [7]
        if conv_strides is None:
            conv_strides = [3]
        if conv_paddings is None:
            conv_paddings = [0]
        if fc_sizes is None:
            fc_sizes = [64]

        self.input_shape = input_shape
        self.activation_name = activation.lower()
        self.num_classes = num_classes

        self._validate_config(
            input_shape, conv_channels, conv_kernels, conv_strides, conv_paddings, fc_sizes
        )

        c, h, w = input_shape
        in_channels = c
        current_h, current_w = h, w

        self.conv_layers = nn.ModuleList()
        self.conv_activations = nn.ModuleList()
        self.feature_shapes: List[Tuple[int, int, int]] = []

        for out_channels, kernel, stride, padding in zip(
            conv_channels, conv_kernels, conv_strides, conv_paddings
        ):
            conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
            )
            self.conv_layers.append(conv)
            self.conv_activations.append(self._make_activation(self.activation_name))

            current_h = self._conv_output_size(current_h, kernel, stride, padding)
            current_w = self._conv_output_size(current_w, kernel, stride, padding)
            if current_h <= 0 or current_w <= 0:
                raise ValueError(
                    f"Invalid conv config: resulting feature map is {current_h}x{current_w}"
                )

            self.feature_shapes.append((out_channels, current_h, current_w))
            in_channels = out_channels

        self.flattened_size = in_channels * current_h * current_w

        fc_dims = [self.flattened_size] + list(fc_sizes) + [num_classes]
        self.fc_layers = nn.ModuleList()
        self.fc_activations = nn.ModuleList()

        for i in range(len(fc_dims) - 1):
            self.fc_layers.append(nn.Linear(fc_dims[i], fc_dims[i + 1]))
            if i < len(fc_dims) - 2:
                self.fc_activations.append(self._make_activation(self.activation_name))

    @staticmethod
    def _make_activation(name: str) -> nn.Module:
        name = name.lower()
        if name == "relu":
            return nn.ReLU()
        if name == "square":
            return SquareActivation()
        raise ValueError(f"Unsupported activation: {name}")

    @staticmethod
    def _conv_output_size(size: int, kernel: int, stride: int, padding: int) -> int:
        return (size - kernel + 2 * padding) // stride + 1

    @staticmethod
    def _validate_config(
        input_shape, conv_channels, conv_kernels, conv_strides, conv_paddings, fc_sizes
    ):
        if len(input_shape) != 3:
            raise ValueError("input_shape must be (C, H, W)")
        if any(x <= 0 for x in input_shape):
            raise ValueError("All values in input_shape must be positive")

        n = len(conv_channels)
        if not (len(conv_kernels) == len(conv_strides) == len(conv_paddings) == n):
            raise ValueError(
                "conv_channels, conv_kernels, conv_strides, conv_paddings must have the same length"
            )
        if n == 0:
            raise ValueError("At least one convolution layer is required")
        if any(x <= 0 for x in conv_channels):
            raise ValueError("conv_channels must be positive")
        if any(x <= 0 for x in conv_kernels):
            raise ValueError("conv_kernels must be positive")
        if any(x <= 0 for x in conv_strides):
            raise ValueError("conv_strides must be positive")
        if any(x < 0 for x in conv_paddings):
            raise ValueError("conv_paddings must be non-negative")
        if any(x <= 0 for x in fc_sizes):
            raise ValueError("fc_sizes must be positive")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv, act in zip(self.conv_layers, self.conv_activations):
            x = act(conv(x))
        x = torch.flatten(x, 1)
        for i, fc in enumerate(self.fc_layers):
            x = fc(x)
            if i < len(self.fc_layers) - 1:
                x = self.fc_activations[i](x)
        return x

    def get_feature_map_shapes(self) -> List[Tuple[int, int, int]]:
        return self.feature_shapes

    def get_he_metadata(self) -> List[Dict[str, Any]]:
        metadata = []
        for i, conv in enumerate(self.conv_layers):
            metadata.append({
                "layer_index": i,
                "in_channels": conv.in_channels,
                "out_channels": conv.out_channels,
                "kernel_size": conv.kernel_size[0],
                "stride": conv.stride[0],
                "padding": conv.padding[0],
            })
        return metadata

    def get_architecture_info(self) -> Dict[str, Any]:
        """
        Compatible with training / saving scripts that expect architecture info.
        Useful when saving A/B results.
        """
        return {
            "input_shape": self.input_shape,
            "activation": self.activation_name,
            "feature_shapes": self.feature_shapes,
            "flattened_size": self.flattened_size,
            "he_metadata": self.get_he_metadata(),
        }

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "input_shape": self.input_shape,
            "activation": self.activation_name,
            "feature_shapes": self.feature_shapes,
            "flattened_size": self.flattened_size,
            "num_parameters": count_parameters(self),
        }


# =========================
# Model builders
# =========================
def create_a_group_compatible_model(activation: str = "relu") -> HEFriendlyCNN:
    """
    Must match A-group architecture exactly.
    Use activation='relu' for original A model.
    Use activation='square' for B1 replacement model.
    """
    return HEFriendlyCNN(
        input_shape=(1, 28, 28),
        conv_channels=[4],
        conv_kernels=[7],
        conv_strides=[3],
        conv_paddings=[0],
        fc_sizes=[64],
        activation=activation,
        num_classes=10,
    )


def create_ckks_mnist_model(activation: str = "square") -> HEFriendlyCNN:
    return create_a_group_compatible_model(activation=activation)


# =========================
# B1 core utilities
# =========================
def load_a_group_checkpoint(checkpoint_path: str, map_location: str = "cpu") -> Dict[str, Any]:
    """Load A-group saved checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint format is invalid: expected a dict")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint missing 'model_state_dict'")
    return checkpoint


def build_b1_models_from_a_checkpoint(
    checkpoint_path: str,
    map_location: str = "cpu",
) -> Tuple[HEFriendlyCNN, HEFriendlyCNN]:
    """
    Build the two models needed for B1:
    1. relu_model   : same as A-group, loaded with A-group trained weights
    2. square_model : same trainable layers, same loaded weights, but ReLU replaced by Square

    No retraining is performed here.
    """
    checkpoint = load_a_group_checkpoint(checkpoint_path, map_location=map_location)
    state_dict = checkpoint["model_state_dict"]

    relu_model = create_a_group_compatible_model(activation="relu")
    square_model = create_a_group_compatible_model(activation="square")

    relu_model.load_state_dict(state_dict)
    square_model.load_state_dict(state_dict)

    relu_model.eval()
    square_model.eval()

    for param in relu_model.parameters():
        param.requires_grad = False
    for param in square_model.parameters():
        param.requires_grad = False

    return relu_model, square_model


def create_b1_square_model_from_a_weights(
    checkpoint_path: str,
    map_location: str = "cpu",
) -> HEFriendlyCNN:
    """
    Directly create the B1 model:
    - architecture identical to A-group
    - weights loaded from A-group checkpoint
    - activations replaced by Square
    - ready for plaintext evaluation only
    """
    _, square_model = build_b1_models_from_a_checkpoint(
        checkpoint_path=checkpoint_path,
        map_location=map_location,
    )
    return square_model


# =========================
# Helper functions
# =========================
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: HEFriendlyCNN) -> str:
    info = model.summary_dict()
    lines = []
    lines.append("=" * 50)
    lines.append("Model Summary")
    lines.append("=" * 50)
    lines.append(f"Input shape: {info['input_shape']}")
    lines.append(f"Activation: {info['activation']}")
    lines.append("Feature map shapes:")
    for i, shape in enumerate(info["feature_shapes"]):
        lines.append(f"  Conv{i+1}: {shape}")
    lines.append(f"Flattened size: {info['flattened_size']}")
    lines.append(f"Trainable parameters: {info['num_parameters']}")
    lines.append("=" * 50)
    return "\n".join(lines)


if __name__ == "__main__":
    model_relu = create_a_group_compatible_model("relu")
    model_square = create_a_group_compatible_model("square")

    print(model_summary(model_relu))
    print(model_summary(model_square))

    x = torch.randn(1, 1, 28, 28)
    y_relu = model_relu(x)
    y_square = model_square(x)
    print("ReLU output shape:", y_relu.shape)
    print("Square output shape:", y_square.shape)

    print("\nB1 usage example:")
    print("checkpoint_path = 'outputs/a_group/a_group_relu_mnist.pt'")
    print("relu_model, square_model = build_b1_models_from_a_checkpoint(checkpoint_path)")
    print("# Then evaluate both models on the test set without training.")
