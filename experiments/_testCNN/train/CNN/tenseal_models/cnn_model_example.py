#!/usr/bin/env python3
"""
Example: Encrypted Inference with TenSEAL

This example shows how to use the converted model with TenSEAL for encrypted inference.
Note: This is a template - you may need to adjust based on your specific model.
"""

import json
import tenseal as ts
import numpy as np
import os

# Load converted model
model_path = os.path.join(os.path.dirname(__file__), 'cnn_model_tenseal.json')
with open(model_path, 'r') as f:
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
    print(f"Encrypted inference result: {output}")

    # Get prediction
    prediction = np.argmax(output)
    print(f"Predicted class: {prediction}")

if __name__ == '__main__':
    main()
