"""
CNN Training Module for TenSEAL-Compatible Models

This package contains tools for training CNN models that are compatible
with TenSEAL encrypted inference.
"""

from .model import (
    ConvNet,
    SquareActivation,
    create_tutorial_model,
    create_simple_cnn,
    count_parameters,
    model_summary
)

__all__ = [
    'ConvNet',
    'SquareActivation',
    'create_tutorial_model',
    'create_simple_cnn',
    'count_parameters',
    'model_summary'
]

__version__ = '1.0.0'