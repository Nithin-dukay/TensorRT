#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import yaml
from colorama import Fore, Style, init

# Initialize colorama
init(autoreset=True)


class Logger:
    """Custom logger with colored output for better visibility."""
    
    def __init__(self, name: str = "multimodal-deploy", level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Create console handler with formatting
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        
        # Add handler to logger
        if not self.logger.handlers:
            self.logger.addHandler(handler)
    
    def info(self, msg: str):
        """Log info message in green."""
        self.logger.info(f"{Fore.GREEN}{msg}{Style.RESET_ALL}")
    
    def warning(self, msg: str):
        """Log warning message in yellow."""
        self.logger.warning(f"{Fore.YELLOW}{msg}{Style.RESET_ALL}")
    
    def error(self, msg: str):
        """Log error message in red."""
        self.logger.error(f"{Fore.RED}{msg}{Style.RESET_ALL}")
    
    def debug(self, msg: str):
        """Log debug message in cyan."""
        self.logger.debug(f"{Fore.CYAN}{msg}{Style.RESET_ALL}")
    
    def success(self, msg: str):
        """Log success message in bright green."""
        self.logger.info(f"{Fore.LIGHTGREEN_EX}✓ {msg}{Style.RESET_ALL}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Dictionary containing configuration
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict[str, Any], output_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        output_path: Path to save YAML file
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def check_cuda_available() -> bool:
    """
    Check if CUDA is available.
    
    Returns:
        True if CUDA is available, False otherwise
    """
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def get_cuda_version() -> Optional[str]:
    """
    Get CUDA version.
    
    Returns:
        CUDA version string or None if not available
    """
    try:
        import torch
        if torch.cuda.is_available():
            return torch.version.cuda
    except ImportError:
        pass
    return None


def check_tensorrt_available() -> bool:
    """
    Check if TensorRT is available.
    
    Returns:
        True if TensorRT is available, False otherwise
    """
    try:
        import tensorrt as trt
        return True
    except ImportError:
        return False


def get_tensorrt_version() -> Optional[str]:
    """
    Get TensorRT version.
    
    Returns:
        TensorRT version string or None if not available
    """
    try:
        import tensorrt as trt
        return trt.__version__
    except ImportError:
        return None


def validate_environment() -> Tuple[bool, List[str]]:
    """
    Validate the deployment environment.
    
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check CUDA
    if not check_cuda_available():
        errors.append("CUDA is not available. Please ensure CUDA is installed and configured.")
    
    # Check TensorRT
    if not check_tensorrt_available():
        errors.append("TensorRT is not available. Please install TensorRT: pip install tensorrt")
    
    # Check required packages
    required_packages = ['onnx', 'torch', 'transformers', 'huggingface_hub']
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            errors.append(f"Required package '{package}' is not installed.")
    
    return len(errors) == 0, errors


def format_bytes(size: int) -> str:
    """
    Format bytes to human-readable string.
    
    Args:
        size: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 GB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def get_model_size(model_path: str) -> int:
    """
    Get total size of model files.
    
    Args:
        model_path: Path to model directory or file
        
    Returns:
        Total size in bytes
    """
    path = Path(model_path)
    if path.is_file():
        return path.stat().st_size
    elif path.is_dir():
        return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
    return 0


def create_directory_structure(base_path: str, structure: Dict[str, Any]):
    """
    Create directory structure from dictionary.
    
    Args:
        base_path: Base directory path
        structure: Dictionary defining directory structure
    """
    base = Path(base_path)
    base.mkdir(parents=True, exist_ok=True)
    
    for name, content in structure.items():
        path = base / name
        if isinstance(content, dict):
            create_directory_structure(str(path), content)
        else:
            path.mkdir(parents=True, exist_ok=True)


def get_available_gpus() -> List[int]:
    """
    Get list of available GPU device IDs.
    
    Returns:
        List of GPU device IDs
    """
    try:
        import torch
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except ImportError:
        pass
    return []


def get_gpu_memory(device_id: int = 0) -> Tuple[int, int]:
    """
    Get GPU memory information.
    
    Args:
        device_id: GPU device ID
        
    Returns:
        Tuple of (total_memory, available_memory) in bytes
    """
    try:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(device_id).total_memory
            allocated = torch.cuda.memory_allocated(device_id)
            return total, total - allocated
    except ImportError:
        pass
    return 0, 0
