# CNN Training for TenSEAL-Compatible Models

This directory contains tools for training and converting CNN models that are compatible with [TenSEAL](https://github.com/OpenMined/TenSEAL) encrypted inference.

## Overview

The toolkit provides:
- **Flexible CNN model training** with PyTorch
- **TenSEAL-compatible architectures** using square activation functions
- **Model conversion tools** for encrypted inference
- **Support for MNIST and CIFAR-10** datasets
- **Pre-configured models** matching TenSEAL tutorial examples

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 1.9+ (with torchvision)
- TenSEAL (for encrypted inference)

### Install Dependencies
The main dependencies are already listed in the project's `requirements_dev.txt`:

```bash
# From project root
pip install -r requirements_dev.txt
```

For CNN training specifically:
```bash
pip install torch torchvision numpy
```

## Usage

### 1. Train a Model

#### Basic Training (MNIST)
```bash
# Train the tutorial model (single conv layer, square activation)
python CNN/train.py \
  --dataset mnist \
  --model-type tutorial \
  --epochs 10 \
  --save-dir ./models \
  --model-name mnist_tutorial
```

#### Custom Model Training
```bash
# Train a custom CNN model
python CNN/train.py \
  --dataset cifar10 \
  --conv-channels 16 32 \
  --conv-kernels 3 3 \
  --conv-strides 1 2 \
  --fc-sizes 2048 128 10 \
  --activation square \
  --epochs 20 \
  --batch-size 128 \
  --save-dir ./models \
  --model-name cifar10_custom
```

#### Command Line Arguments
| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset` | Dataset name (`mnist` or `cifar10`) | `mnist` |
| `--model-type` | Model type (`custom`, `tutorial`, `simple`) | `custom` |
| `--conv-channels` | Output channels for each conv layer | `[4]` |
| `--conv-kernels` | Kernel sizes for each conv layer | `[7]` |
| `--conv-strides` | Strides for each conv layer | `[3]` |
| `--fc-sizes` | Sizes of fully connected layers | `[256, 64, 10]` |
| `--activation` | Activation function (`square` or `relu`) | `square` |
| `--epochs` | Number of training epochs | `10` |
| `--batch-size` | Training batch size | `64` |
| `--lr` | Learning rate | `0.001` |
| `--seed` | Random seed | `42` |
| `--save-dir` | Directory to save models | `./models` |
| `--model-name` | Base name for saved files | `cnn_model` |

### 2. Convert Model for TenSEAL

After training, convert the model for encrypted inference:

```bash
python CNN/convert.py \
  --model-path ./models/mnist_tutorial.pth \
  --arch-path ./models/mnist_tutorial_arch.json \
  --output-dir ./tenseal_models \
  --format json \
  --verbose
```

The conversion script:
- Extracts weights and biases from PyTorch model
- Transposes fully connected layers for TenSEAL compatibility
- Saves in JSON, pickle, and Python formats
- Generates example code for encrypted inference

### 3. Encrypted Inference Example

The conversion script generates an example file (`*_example.py`) showing how to use the converted model with TenSEAL:

```python
# Load converted model
with open('mnist_tutorial_tenseal.json', 'r') as f:
    model = json.load(f)

# Create TenSEAL context
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31]
)
context.global_scale = 2**26
context.generate_galois_keys()

# Encrypt input and evaluate
enc_input, windows_nb = ts.im2col_encoding(context, image, 7, 7, 3)
enc_output = evaluate_encrypted(enc_input, windows_nb, model)

# Decrypt and get prediction
output = enc_output.decrypt()
prediction = np.argmax(output)
```

## Model Architectures

### Tutorial Model
Matches the architecture from TenSEAL Tutorial 4:
- Conv2d: 1→4, kernel=7×7, stride=3
- Square activation
- Flatten: 256 elements
- Linear: 256→64 + square activation
- Linear: 64→10

### Simple CNN
Suitable for CIFAR-10:
- Conv2d: 3→16, kernel=3×3, stride=1, padding=1
- Conv2d: 16→32, kernel=3×3, stride=2, padding=1
- Flatten: 2048 elements
- Linear: 2048→128 + activation
- Linear: 128→10

### Custom Models
Define your own architecture using command-line arguments for full flexibility.

## TenSEAL Compatibility Notes

### ✅ Fully Compatible
- **Single convolution layer** models (due to `im2col` encoding limitations)
- **Square activation** functions (native TenSEAL support)
- **MNIST dataset** (28×28 grayscale, well-tested)

### ⚠️ Limited Compatibility
- **Multiple convolution layers** require workarounds
- **ReLU activation** needs polynomial approximation
- **CIFAR-10/RGB images** may require adjustments

### 🔧 Recommendations for Best Compatibility
1. Use single convolution layer with square activation
2. Keep kernel sizes small (3×3 to 7×7)
3. Use stride ≥ 2 to reduce feature map size
4. Limit model depth to control multiplicative depth in CKKS

## File Structure

```
CNN/
├── __init__.py              # Package initialization
├── model.py                 # Model definitions and utilities
├── train.py                 # Main training script
├── convert.py               # Model conversion for TenSEAL
├── README.md                # This file
└── models/                  # Saved models (created during training)
    ├── *.pth               # PyTorch model weights
    ├── *_arch.json         # Model architecture info
    └── *_history.json      # Training history
```

## Integration with TenSEAL

The trained and converted models can be used with TenSEAL's encrypted inference pipeline:

1. **Input Preparation**: Use `ts.im2col_encoding()` for convolution inputs
2. **Encrypted Operations**: Use `conv2d_im2col()`, `mm()`, and `square_()` methods
3. **Weight Format**: Converted weights are transposed and formatted for TenSEAL
4. **Bias Handling**: Plaintext biases are added to encrypted tensors

## Examples

### Quick Start (MNIST Tutorial Model)
```bash
# Train the model
python CNN/train.py --model-type tutorial --epochs 5

# Convert for TenSEAL
python CNN/convert.py \
  --model-path ./models/cnn_model.pth \
  --arch-path ./models/cnn_model_arch.json \
  --output-dir ./tenseal_models

# Run encrypted inference example
python ./tenseal_models/cnn_model_example.py
```

### Advanced Training with Monitoring
```bash
# Train with custom parameters and monitoring
python CNN/train.py \
  --dataset mnist \
  --conv-channels 8 16 \
  --conv-kernels 5 3 \
  --conv-strides 2 1 \
  --fc-sizes 1024 256 64 10 \
  --activation square \
  --epochs 15 \
  --batch-size 32 \
  --lr 0.0005 \
  --log-interval 50 \
  --save-dir ./experiments/model_v1
```

## Troubleshooting

### Common Issues

1. **Multiple convolution layers warning**
   - TenSEAL currently supports single conv layer in encrypted evaluation
   - Consider reducing to one conv layer or modifying the encrypted inference pipeline

2. **ReLU activation with TenSEAL**
   - ReLU is not natively supported in CKKS
   - Use square activation or polynomial approximations

3. **Dimension mismatches**
   - Ensure FC layer sizes match flattened conv output
   - The training script automatically adjusts, but verify during custom designs

4. **Low accuracy with square activation**
   - Square activation may not capture complex patterns like ReLU
   - Consider deeper networks or different architectures

### Getting Help

- Check the TenSEAL documentation: https://github.com/OpenMined/TenSEAL
- Review Tutorial 4 for encrypted convolution examples
- Examine generated example code for implementation patterns

## License

This code is part of the TenSEAL project and is distributed under the [Apache License 2.0](https://github.com/OpenMined/TenSEAL/blob/master/LICENSE).