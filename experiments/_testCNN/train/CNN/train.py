#!/usr/bin/env python3
"""
CNN Training Script for TenSEAL-Compatible Models

This script trains a CNN model on MNIST dataset, with architecture designed
to be compatible with TenSEAL encrypted inference.
"""

import argparse
import os
import sys
import time
import json
import numpy as np
from typing import Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Add current directory to path for module import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ConvNet, SquareActivation, create_tutorial_model, model_summary


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train CNN model for encrypted inference')

    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'cifar10'],
                        help='Dataset to use (default: mnist)')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Directory to store/download datasets')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000,
                        help='Input batch size for testing (default: 1000)')

    # Model architecture arguments
    parser.add_argument('--conv-channels', type=int, nargs='+', default=[4],
                        help='Number of output channels for each conv layer (default: [4])')
    parser.add_argument('--conv-kernels', type=int, nargs='+', default=[7],
                        help='Kernel size for each conv layer (default: [7])')
    parser.add_argument('--conv-strides', type=int, nargs='+', default=[3],
                        help='Stride for each conv layer (default: [3])')
    parser.add_argument('--fc-sizes', type=int, nargs='+', default=[256, 64, 10],
                        help='Sizes of fully connected layers (default: [256, 64, 10])')
    parser.add_argument('--activation', type=str, default='square',
                        choices=['square', 'relu'],
                        help='Activation function (default: square)')
    parser.add_argument('--model-type', type=str, default='custom',
                        choices=['custom', 'tutorial', 'simple'],
                        help='Model type (default: custom)')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--log-interval', type=int, default=100,
                        help='How many batches to wait before logging training status')

    # Model saving
    parser.add_argument('--save-dir', type=str, default='./models',
                        help='Directory to save trained models')
    parser.add_argument('--model-name', type=str, default='cnn_model',
                        help='Base name for saved model files')

    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset(dataset_name: str, data_dir: str) -> Tuple[DataLoader, DataLoader, Tuple[int, int, int]]:
    """
    Load and prepare dataset

    Returns:
        train_loader: DataLoader for training set
        test_loader: DataLoader for test set
        input_shape: Tuple of (channels, height, width)
    """
    if dataset_name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(data_dir, train=False, transform=transform)

        input_shape = (1, 28, 28)  # MNIST: 1 channel, 28x28

    elif dataset_name == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(data_dir, train=False, transform=transform)

        input_shape = (3, 32, 32)  # CIFAR-10: 3 channels, 32x32

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False)

    return train_loader, test_loader, input_shape


def create_model(args, input_shape):
    """Create model based on arguments"""
    if args.model_type == 'tutorial':
        model = create_tutorial_model(activation=args.activation)
        print("Created Tutorial 4 model architecture")
    elif args.model_type == 'simple':
        from model import create_simple_cnn
        model = create_simple_cnn(activation=args.activation, num_classes=args.fc_sizes[-1])
        print("Created simple CNN model architecture")
    else:  # custom
        model = ConvNet(
            conv_channels=args.conv_channels,
            conv_kernels=args.conv_kernels,
            conv_strides=args.conv_strides,
            fc_sizes=args.fc_sizes,
            activation=args.activation,
            input_shape=input_shape
        )
        print("Created custom model architecture")

    return model


def train(model, device, train_loader, optimizer, epoch, log_interval):
    """Train the model for one epoch"""
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        if batch_idx % log_interval == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

    avg_loss = train_loss / len(train_loader)
    accuracy = 100. * correct / total
    print(f'Train Epoch: {epoch} Average loss: {avg_loss:.4f}, Accuracy: {correct}/{total} ({accuracy:.2f}%)')

    return avg_loss, accuracy


def test(model, device, test_loader):
    """Evaluate the model on test set"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    test_loss /= total
    accuracy = 100. * correct / total

    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{total} ({accuracy:.2f}%)\n')

    return test_loss, accuracy


def save_model(model, save_dir, model_name, args, train_history):
    """Save model and training information"""
    os.makedirs(save_dir, exist_ok=True)

    # Save model weights
    model_path = os.path.join(save_dir, f'{model_name}.pth')
    torch.save(model.state_dict(), model_path)
    print(f'Model saved to {model_path}')

    # Save model architecture
    arch_info = model.get_architecture_info()
    arch_info['args'] = vars(args)
    arch_path = os.path.join(save_dir, f'{model_name}_arch.json')
    with open(arch_path, 'w') as f:
        json.dump(arch_info, f, indent=2)
    print(f'Architecture info saved to {arch_path}')

    # Save training history
    history_path = os.path.join(save_dir, f'{model_name}_history.json')
    with open(history_path, 'w') as f:
        json.dump(train_history, f, indent=2)
    print(f'Training history saved to {history_path}')

    return model_path, arch_path, history_path


def main():
    global args
    args = parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set seed for reproducibility
    set_seed(args.seed)

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    train_loader, test_loader, input_shape = get_dataset(args.dataset, args.data_dir)
    print(f"Input shape: {input_shape}")

    # Create model
    print("Creating model...")
    model = create_model(args, input_shape).to(device)

    # Print model summary
    print("\n" + model_summary(model))

    # Note about TenSEAL compatibility
    if args.activation != 'square':
        print("\n⚠️  Warning: Using ReLU activation instead of square.")
        print("   For full TenSEAL compatibility, use --activation square")
    if len(args.conv_channels) > 1 and args.model_type == 'custom':
        print("\n⚠️  Warning: Multiple convolution layers detected.")
        print("   TenSEAL currently supports only single conv layer in encrypted evaluation.")
        print("   Consider using a single conv layer for direct encrypted inference.")

    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'args': vars(args)
    }

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(model, device, train_loader, optimizer, epoch, args.log_interval)
        test_loss, test_acc = test(model, device, test_loader)

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    # Save model and results
    print(f"\nSaving model to {args.save_dir}...")
    model_path, arch_path, history_path = save_model(
        model, args.save_dir, args.model_name, args, history
    )

    # Final summary
    print(f"\n{'='*50}")
    print(f"Training Summary:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model type: {args.model_type}")
    print(f"  Activation: {args.activation}")
    print(f"  Best test accuracy: {max(history['test_acc']):.2f}%")
    print(f"  Final test accuracy: {history['test_acc'][-1]:.2f}%")
    print(f"  Model saved: {model_path}")
    print(f"  Training time: {training_time:.2f}s")
    print(f"{'='*50}")

    # Generate TenSEAL compatibility report
    print(f"\nTenSEAL Compatibility Report:")
    print(f"  ✓ Model uses {args.activation} activation")

    conv_info = model.get_architecture_info()
    if len(conv_info['conv_channels']) == 1:
        print(f"  ✓ Single convolution layer (compatible with im2col encoding)")
        print(f"    - Kernel size: {conv_info['conv_kernels'][0]}")
        print(f"    - Stride: {conv_info['conv_strides'][0]}")
        print(f"    - Output channels: {conv_info['conv_channels'][0]}")
    else:
        print(f"  ✗ Multiple convolution layers (requires modification for encrypted inference)")

    if args.dataset == 'mnist':
        print(f"  ✓ MNIST dataset (28x28 grayscale, well-tested with TenSEAL)")
    elif args.dataset == 'cifar10':
        print(f"  ⚠️  CIFAR-10 dataset (32x32 RGB, may require adjustments for TenSEAL)")

    print(f"\nFor encrypted inference with TenSEAL:")
    print(f"  1. Use the trained model weights with the TenSEAL encrypted evaluation pipeline")
    print(f"  2. For single conv layer models, use ts.im2col_encoding() for input preparation")
    print(f"  3. Convert model weights to plaintext format for encrypted operations")


if __name__ == '__main__':
    main()