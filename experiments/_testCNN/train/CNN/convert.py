#!/usr/bin/env python3
"""
Model Conversion Script for TenSEAL Encrypted Inference

This script converts trained PyTorch CNN models to a format compatible with
TenSEAL encrypted inference. It extracts weights and biases, transposes
matrices as needed, and saves them in a format ready for use with TenSEAL.
"""

import argparse
import os
import sys
import json
import pickle
import numpy as np
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn

# Add current directory to path for module import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ConvNet, create_tutorial_model


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Convert PyTorch model to TenSEAL format')

    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained PyTorch model (.pth file)')
    parser.add_argument('--arch-path', type=str, required=True,
                        help='Path to model architecture JSON file')
    parser.add_argument('--output-dir', type=str, default='./tenseal_models',
                        help='Directory to save converted model (default: ./tenseal_models)')
    parser.add_argument('--format', type=str, default='json',
                        choices=['json', 'pickle', 'both'],
                        help='Output format (default: json)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed conversion information')

    return parser.parse_args()


def load_model(model_path: str, arch_path: str) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load trained model and architecture information

    Returns:
        model: Loaded PyTorch model
        arch_info: Architecture information dictionary
    """
    # Load architecture info
    with open(arch_path, 'r') as f:
        arch_info = json.load(f)

    # Create model instance
    input_shape = arch_info.get('input_shape', (1, 28, 28))
    model = ConvNet(
        conv_channels=arch_info['conv_channels'],
        conv_kernels=arch_info['conv_kernels'],
        conv_strides=arch_info['conv_strides'],
        fc_sizes=arch_info['fc_sizes'],
        activation=arch_info['activation'],
        input_shape=input_shape
    )

    # Load weights
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model, arch_info


def extract_conv_weights(model: nn.Module) -> List[Tuple[List, List]]:
    """
    Extract convolutional layer weights and biases

    Returns:
        List of (weights, bias) tuples for each convolutional layer
        weights shape: [out_channels, in_channels, kernel_h, kernel_w]
        bias shape: [out_channels]
    """
    conv_layers = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            weights = module.weight.detach().cpu().numpy().tolist()
            bias = module.bias.detach().cpu().numpy().tolist() if module.bias is not None else None
            conv_layers.append((weights, bias))

    return conv_layers


def extract_fc_weights(model: nn.Module) -> List[Tuple[List, List]]:
    """
    Extract fully connected layer weights and biases

    Returns:
        List of (weights, bias) tuples for each fully connected layer
        weights shape: [out_features, in_features]
        bias shape: [out_features]
    """
    fc_layers = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            weights = module.weight.detach().cpu().numpy().tolist()
            bias = module.bias.detach().cpu().numpy().tolist() if module.bias is not None else None
            fc_layers.append((weights, bias))

    return fc_layers


def transpose_fc_weights(fc_layers: List[Tuple[List, List]]) -> List[Tuple[List, List]]:
    """
    Transpose FC weights for TenSEAL compatibility

    TenSEAL expects weight matrices in transposed format for mm() operations
    Returns transposed weights with original biases
    """
    transposed_layers = []
    for weights, bias in fc_layers:
        # Transpose weights: [out_features, in_features] -> [in_features, out_features]
        transposed_weights = np.array(weights).T.tolist()
        transposed_layers.append((transposed_weights, bias))

    return transposed_layers


def prepare_for_tenseal(model: nn.Module, arch_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare model weights for TenSEAL encrypted inference

    Returns:
        Dictionary containing model weights in TenSEAL-compatible format
    """
    # Extract weights
    conv_layers = extract_conv_weights(model)
    fc_layers = extract_fc_weights(model)

    # Transpose FC weights for TenSEAL
    fc_layers_transposed = transpose_fc_weights(fc_layers)

    # Prepare output structure
    tenseal_model = {
        'metadata': {
            'converted_from': 'pytorch',
            'original_activation': arch_info['activation'],
            'conv_layers_count': len(conv_layers),
            'fc_layers_count': len(fc_layers),
            'flattened_size': arch_info['flattened_size'],
            'input_shape': arch_info['input_shape']
        },
        'conv_layers': [],
        'fc_layers': []
    }

    # Format convolutional layers
    for i, (weights, bias) in enumerate(conv_layers):
        layer_info = {
            'index': i,
            'out_channels': len(weights),
            'in_channels': len(weights[0]) if weights else 0,
            'kernel_height': len(weights[0][0]) if weights and weights[0] else 0,
            'kernel_width': len(weights[0][0][0]) if weights and weights[0] and weights[0][0] else 0,
            'weights': weights,
            'bias': bias
        }
        tenseal_model['conv_layers'].append(layer_info)

    # Format fully connected layers
    for i, (weights, bias) in enumerate(fc_layers_transposed):
        layer_info = {
            'index': i,
            'in_features': len(weights) if weights else 0,
            'out_features': len(weights[0]) if weights and weights[0] else 0,
            'weights': weights,
            'bias': bias
        }
        tenseal_model['fc_layers'].append(layer_info)

    return tenseal_model


def save_tenseal_model(tenseal_model: Dict[str, Any], output_dir: str, model_name: str, format: str):
    """Save converted model in specified format"""
    os.makedirs(output_dir, exist_ok=True)

    base_path = os.path.join(output_dir, model_name)

    if format in ['json', 'both']:
        json_path = f"{base_path}_tenseal.json"
        with open(json_path, 'w') as f:
            json.dump(tenseal_model, f, indent=2, default=str)
        print(f"-> Saved JSON format to: {json_path}")

    if format in ['pickle', 'both']:
        pickle_path = f"{base_path}_tenseal.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(tenseal_model, f)
        print(f"-> Saved pickle format to: {pickle_path}")

    # Also save a Python module for easy import
    py_path = f"{base_path}_tenseal.py"
    with open(py_path, 'w') as f:
        f.write(f"# TenSEAL-compatible model weights for {model_name}\n")
        f.write("# Generated by convert.py\n\n")
        f.write("import json\n\n")
        f.write(f"model_data = {json.dumps(tenseal_model, indent=2)}\n\n")
        f.write("def get_model():\n")
        f.write("    return model_data\n")
    print(f"-> Saved Python module to: {py_path}")


def generate_example_code(tenseal_model: Dict[str, Any], output_dir: str, model_name: str):
    """Generate example code for using the converted model with TenSEAL"""
    example_path = os.path.join(output_dir, f"{model_name}_example.py")

    conv_info = tenseal_model['conv_layers'][0] if tenseal_model['conv_layers'] else None
    fc_info = tenseal_model['fc_layers']

    with open(example_path, 'w') as f:
        f.write('''#!/usr/bin/env python3
"""
Example: Encrypted Inference with TenSEAL

This example shows how to use the converted model with TenSEAL for encrypted inference.
Note: This is a template - you may need to adjust based on your specific model.
"""

import json
import tenseal as ts
import numpy as np

# Load converted model
with open('{}_tenseal.json', 'r') as f:
    model = json.load(f)

def prepare_context():
    """Create TenSEAL context with appropriate parameters"""
    # Adjust these parameters based on your model's requirements
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31]
    )
    context.global_scale = 2**26
    context.generate_galois_keys()
    return context

def encrypt_input(context, input_image):
    """Encrypt input image for convolution"""
    # For single convolution layer models
    conv_layer = model['conv_layers'][0]
    kernel_height = conv_layer['kernel_height']
    kernel_width = conv_layer['kernel_width']
    stride = 3  # Adjust based on your model

    # Note: You need to determine the actual stride from your model architecture
    # This is typically available in the original model info

    # Use im2col encoding for convolution
    enc_input, windows_nb = ts.im2col_encoding(
        context,
        input_image,
        kernel_height,
        kernel_width,
        stride
    )
    return enc_input, windows_nb

def evaluate_encrypted(enc_input, windows_nb, model):
    """Perform encrypted evaluation"""
    conv_layer = model['conv_layers'][0]
    fc_layers = model['fc_layers']

    # Extract weights and biases
    conv_weights = conv_layer['weights']
    conv_bias = conv_layer['bias']

    # For multiple kernels, you would process each separately
    # This example assumes single kernel for simplicity
    enc_channels = []

    # Convolution for each kernel
    for kernel, bias in zip(conv_weights, conv_bias):
        # kernel shape: [in_channels][kernel_height][kernel_width]
        # Flatten the kernel to 2D matrix for conv2d_im2col
        flattened_kernel = []
        for channel in kernel:
            for row in channel:
                flattened_kernel.extend(row)
        # Convert to 2D matrix (1 row, n columns)
        kernel_matrix = [flattened_kernel]  # Shape: [1, kernel_height * kernel_width * in_channels]

        y = enc_input.conv2d_im2col(kernel_matrix, windows_nb)
        if bias:
            y = y + bias  # Add bias if present
        enc_channels.append(y)

    # Pack channels if multiple kernels
    if len(enc_channels) > 1:
        enc_x = ts.CKKSVector.pack_vectors(enc_channels)
    else:
        enc_x = enc_channels[0]

    # Square activation (if using square activation)
    enc_x.square_()

    # Fully connected layers
    for fc_layer in fc_layers:
        weights = fc_layer['weights']
        bias = fc_layer['bias']

        enc_x = enc_x.mm(weights)
        if bias:
            enc_x = enc_x + bias

        # Apply square activation between FC layers (except last)
        if fc_layer != fc_layers[-1]:
            enc_x.square_()

    return enc_x

def main():
    # Example input (replace with actual image)
    # For MNIST: 28x28 grayscale image
    input_image = np.random.randn(28, 28).tolist()  # Replace with actual image

    # Prepare context
    context = prepare_context()

    # Encrypt input
    enc_input, windows_nb = encrypt_input(context, input_image)

    # Evaluate encrypted
    enc_output = evaluate_encrypted(enc_input, windows_nb, model)

    # Decrypt result
    output = enc_output.decrypt()
    print(f"Encrypted inference result: {{output}}")

    # Get prediction
    prediction = np.argmax(output)
    print(f"Predicted class: {{prediction}}")

if __name__ == '__main__':
    main()
'''.format(model_name))

    print(f"-> Generated example code: {example_path}")


def print_model_summary(tenseal_model: Dict[str, Any]):
    """Print summary of converted model"""
    metadata = tenseal_model['metadata']
    conv_layers = tenseal_model['conv_layers']
    fc_layers = tenseal_model['fc_layers']

    print("\n" + "="*60)
    print("MODEL CONVERSION SUMMARY")
    print("="*60)

    print(f"\nMetadata:")
    print(f"  Original activation: {metadata['original_activation']}")
    print(f"  Input shape: {metadata['input_shape']}")
    print(f"  Flattened size: {metadata['flattened_size']}")

    print(f"\nConvolutional Layers ({len(conv_layers)}):")
    for i, layer in enumerate(conv_layers):
        print(f"  Conv{i+1}: {layer['in_channels']}→{layer['out_channels']}, "
              f"kernel={layer['kernel_height']}x{layer['kernel_width']}")

    print(f"\nFully Connected Layers ({len(fc_layers)}):")
    for i, layer in enumerate(fc_layers):
        print(f"  FC{i+1}: {layer['in_features']}→{layer['out_features']}")

    # Check TenSEAL compatibility
    print(f"\nTenSEAL Compatibility Check:")
    if len(conv_layers) == 1:
        print(f"  -> Single convolution layer (compatible with im2col encoding)")
    else:
        print(f"  -x Multiple convolution layers (may require workarounds)")

    if metadata['original_activation'] == 'square':
        print(f"  -> Square activation (native TenSEAL support)")
    else:
        print(f"  [!] {metadata['original_activation']} activation "
              f"(may require polynomial approximation)")

    print("\n" + "="*60)


def main():
    args = parse_args()

    print(f"Converting model: {args.model_path}")
    print(f"Architecture file: {args.arch_path}")

    # Load model
    model, arch_info = load_model(args.model_path, args.arch_path)

    # Prepare for TenSEAL
    tenseal_model = prepare_for_tenseal(model, arch_info)

    # Print summary
    if args.verbose:
        print_model_summary(tenseal_model)

    # Determine model name
    model_name = os.path.splitext(os.path.basename(args.model_path))[0]

    # Save converted model
    save_tenseal_model(tenseal_model, args.output_dir, model_name, args.format)

    # Generate example code
    generate_example_code(tenseal_model, args.output_dir, model_name)

    print(f"\n[OK] Conversion completed successfully!")
    print(f"Output directory: {args.output_dir}")


if __name__ == '__main__':
    main()