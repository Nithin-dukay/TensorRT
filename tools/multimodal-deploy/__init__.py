"""
TensorRT Multi-Modal Model Deployment Tool

One-click containerized workflow for deploying multi-modal models
via ONNX→TensorRT→Triton Server pipeline.
"""

__version__ = "1.0.0"
__author__ = "NVIDIA Corporation"
__license__ = "Apache-2.0"

from .trt_multimodal_deploy import MultiModalDeployer
from .triton_config_generator import TritonConfigGenerator

__all__ = ['MultiModalDeployer', 'TritonConfigGenerator']
