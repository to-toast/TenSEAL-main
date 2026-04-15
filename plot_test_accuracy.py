#!/usr/bin/env python3
"""
Plot test accuracy curves for CIFAR10 comparison models.
Includes the single-convolution square control run aligned to the third
experiment configuration when its history file exists.
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False

# Paths to JSON history files
PATHS = {
    "Original Two-Conv Hybrid (60 Epochs)": "experiments/_testCIFAR10/train/cifar10_results/cifar10_history.json",
    "Full-Square Deep Model (60 Epochs)": "cifar10_five_layer_rerun_results/cifar10_five_layer_history.json",
    "Optimized Three-Layer Hybrid (60 Epochs)": "experiments/_testCIFAR10/train/cifar10_optimized_cheb_square_results/cifar10_optimized_cheb_square_history.json",
    "Single-Conv Square Control (Aligned)": "temp_cifar10_single_conv_square_aligned_results/temp_cifar10_single_conv_square_aligned_history.json",
}

def load_accuracy_data(filepath):
    """Load test accuracy per epoch from a JSON history file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    epochs = data['epochs']
    # Extract epoch numbers and test accuracies
    epoch_nums = [e['epoch'] for e in epochs]
    test_accs = [e['test_accuracy'] for e in epochs]
    return epoch_nums, test_accs

def main():
    # Load data for each model
    data = {}
    for name, path in PATHS.items():
        try:
            epochs, accs = load_accuracy_data(path)
            data[name] = (epochs, accs)
            print(f"Loaded {name}: {len(epochs)} epochs, final accuracy {accs[-1]:.4f}")
        except FileNotFoundError:
            print(f"Warning: File not found at {path}")
        except KeyError as e:
            print(f"Warning: Missing key {e} in {path}")
        except Exception as e:
            print(f"Error loading {path}: {e}")

    if not data:
        print("No data loaded. Exiting.")
        return

    # Create plot
    plt.figure(figsize=(10, 6))

    # Plot each model
    for name, (epochs, accs) in data.items():
        plt.plot(epochs, accs, marker='o', markersize=4, linewidth=2, label=name)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Test Accuracy', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10)
    plt.ylim(0, 1.0)  # Set y-axis limit from 0 to 1.0
    plt.tight_layout()

    # Save figure
    output_path = "temp_test_accuracy_comparison.png"
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to {output_path}")

    # Show plot (if interactive)
    # plt.show()

if __name__ == "__main__":
    main()
