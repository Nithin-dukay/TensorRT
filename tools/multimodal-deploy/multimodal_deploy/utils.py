#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Utility functions for multi-modal model deployment
"""

import os
import sys
import logging
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO):
    """
    Setup logging configuration.

    Args:
        level: Logging level
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def validate_environment():
    """Validate that required tools and libraries are available."""
    logger.info("Validating environment...")
    
    # Check for CUDA
    cuda_available = check_cuda()
    if not cuda_available:
        logger.warning("CUDA not detected. GPU acceleration may not be available.")
    
    # Check for TensorRT
    trt_available = check_tensorrt()
    if not trt_available:
        logger.error("TensorRT not found. Please install TensorRT.")
        raise RuntimeError("TensorRT is required but not found")
    
    # Check for trtexec
    trtexec_available = check_command('trtexec')
    if not trtexec_available:
        logger.error("trtexec not found. Please ensure TensorRT is properly installed.")
        raise RuntimeError("trtexec is required but not found")
    
    logger.info("✓ Environment validation passed")


def check_cuda() -> bool:
    """
    Check if CUDA is available.

    Returns:
        True if CUDA is available, False otherwise
    """
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            check=False
        )
        
        if result.returncode == 0:
            logger.info("✓ CUDA is available")
            return True
        else:
            return False
    
    except FileNotFoundError:
        return False


def check_tensorrt() -> bool:
    """
    Check if TensorRT is available.

    Returns:
        True if TensorRT is available, False otherwise
    """
    try:
        import tensorrt as trt
        logger.info(f"✓ TensorRT version: {trt.__version__}")
        return True
    except ImportError:
        return False


def check_command(command: str) -> bool:
    """
    Check if a command is available in PATH.

    Args:
        command: Command name to check

    Returns:
        True if command is available, False otherwise
    """
    try:
        result = subprocess.run(
            ['which', command],
            capture_output=True,
            text=True,
            check=False
        )
        return result.returncode == 0
    except Exception:
        return False


def get_gpu_info() -> dict:
    """
    Get GPU information.

    Returns:
        Dictionary with GPU information
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            check=True
        )
        
        lines = result.stdout.strip().split('\n')
        gpus = []
        
        for line in lines:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 4:
                gpus.append({
                    'name': parts[0],
                    'memory': parts[1],
                    'driver': parts[2],
                    'compute_capability': parts[3]
                })
        
        return {'gpus': gpus, 'count': len(gpus)}
    
    except Exception as e:
        logger.warning(f"Failed to get GPU info: {e}")
        return {'gpus': [], 'count': 0}


def format_size(size_bytes: int) -> str:
    """
    Format size in bytes to human-readable format.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def print_banner():
    """Print application banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   TensorRT Multi-Modal Model Deployment Tool                 ║
║   One-Click Containerized Workflow                           ║
║   ONNX → TensorRT → Triton Server                            ║
║                                                               ║
║   NVIDIA CORPORATION                                          ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_summary(
    model_name: str,
    onnx_path: str,
    engine_path: str,
    triton_repo: Optional[str] = None
):
    """
    Print deployment summary.

    Args:
        model_name: Name of the model
        onnx_path: Path to ONNX model
        engine_path: Path to TensorRT engine
        triton_repo: Path to Triton repository (optional)
    """
    print("\n" + "="*70)
    print("DEPLOYMENT SUMMARY")
    print("="*70)
    print(f"Model: {model_name}")
    print(f"ONNX Model: {onnx_path}")
    print(f"TensorRT Engine: {engine_path}")
    
    if triton_repo:
        print(f"Triton Repository: {triton_repo}")
    
    print("="*70 + "\n")
