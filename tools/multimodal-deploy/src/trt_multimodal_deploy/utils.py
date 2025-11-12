"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Utility Functions
Common utilities for the deployment tool
"""

import logging
import sys
import subprocess
from pathlib import Path
from typing import Optional


def setup_logging(level: int = logging.INFO, log_file: Optional[str] = None):
    """
    Setup logging configuration.
    
    Args:
        level: Logging level
        log_file: Optional log file path
    """
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def validate_environment():
    """Validate that required dependencies are available."""
    logger = logging.getLogger(__name__)
    
    # Check CUDA
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            logger.info("✓ CUDA/GPU detected")
        else:
            logger.warning("nvidia-smi failed - GPU may not be available")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.warning("nvidia-smi not found - GPU may not be available")
    
    # Check TensorRT
    try:
        import tensorrt as trt
        logger.info(f"✓ TensorRT version: {trt.__version__}")
    except ImportError:
        logger.warning("TensorRT Python package not found")
        logger.warning("Install with: pip install tensorrt")
    
    # Check ONNX
    try:
        import onnx
        logger.info(f"✓ ONNX version: {onnx.__version__}")
    except ImportError:
        logger.warning("ONNX not found - install with: pip install onnx")
    
    # Check PyTorch (optional)
    try:
        import torch
        logger.info(f"✓ PyTorch version: {torch.__version__}")
        if torch.cuda.is_available():
            logger.info(f"  CUDA available: {torch.cuda.get_device_name(0)}")
    except ImportError:
        logger.info("PyTorch not found (optional for model export)")


def check_gpu_memory():
    """Check available GPU memory."""
    try:
        import pynvml
        
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            
            total_gb = info.total / (1024**3)
            free_gb = info.free / (1024**3)
            used_gb = info.used / (1024**3)
            
            print(f"GPU {i}:")
            print(f"  Total: {total_gb:.2f} GB")
            print(f"  Free: {free_gb:.2f} GB")
            print(f"  Used: {used_gb:.2f} GB")
        
        pynvml.nvmlShutdown()
        
    except ImportError:
        print("pynvml not available - install with: pip install nvidia-ml-py3")
    except Exception as e:
        print(f"Error checking GPU memory: {e}")


def format_size(size_bytes: int) -> str:
    """Format byte size to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def get_model_info(model_path: Path) -> dict:
    """Get information about a model file."""
    if not model_path.exists():
        return {'error': 'File not found'}
    
    info = {
        'path': str(model_path),
        'size': format_size(model_path.stat().st_size),
        'size_bytes': model_path.stat().st_size,
    }
    
    return info
