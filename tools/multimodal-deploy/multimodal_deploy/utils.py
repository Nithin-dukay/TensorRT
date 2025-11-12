#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Utility functions for multi-modal deployment."""

import os
import sys
import logging
import subprocess
from typing import Dict, Any, Optional, List
import yaml
import coloredlogs


def setup_logging(verbose: bool = False) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        verbose: Enable verbose logging
        
    Returns:
        Configured logger instance
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    logger = logging.getLogger('multimodal_deploy')
    logger.setLevel(level)
    
    # Use coloredlogs for better terminal output
    coloredlogs.install(
        level=level,
        logger=logger,
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        level_styles={
            'debug': {'color': 'cyan'},
            'info': {'color': 'green'},
            'warning': {'color': 'yellow'},
            'error': {'color': 'red'},
            'critical': {'color': 'red', 'bold': True},
        }
    )
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        output_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def validate_environment() -> Dict[str, bool]:
    """
    Validate the deployment environment.
    
    Returns:
        Dictionary with validation results
    """
    results = {
        'cuda_available': False,
        'tensorrt_available': False,
        'docker_available': False,
        'nvidia_docker_available': False,
    }
    
    # Check CUDA
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=5
        )
        results['cuda_available'] = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    # Check TensorRT
    try:
        import tensorrt
        results['tensorrt_available'] = True
    except ImportError:
        pass
    
    # Check Docker
    try:
        result = subprocess.run(
            ['docker', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        results['docker_available'] = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    # Check NVIDIA Docker
    try:
        result = subprocess.run(
            ['docker', 'run', '--rm', '--gpus', 'all', 'nvidia/cuda:12.0.0-base-ubuntu22.04', 'nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=30
        )
        results['nvidia_docker_available'] = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    return results


def check_gpu_memory() -> Optional[int]:
    """
    Check available GPU memory in MB.
    
    Returns:
        Available GPU memory in MB, or None if unavailable
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # Get first GPU's free memory
            memory_mb = int(result.stdout.strip().split('\n')[0])
            return memory_mb
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    
    return None


def get_optimal_batch_size(model_size_mb: int, available_memory_mb: int) -> int:
    """
    Calculate optimal batch size based on model size and available memory.
    
    Args:
        model_size_mb: Model size in MB
        available_memory_mb: Available GPU memory in MB
        
    Returns:
        Recommended batch size
    """
    # Reserve 20% for overhead
    usable_memory = available_memory_mb * 0.8
    
    # Estimate batch size (rough heuristic)
    if model_size_mb > 0:
        batch_size = max(1, int(usable_memory / (model_size_mb * 2)))
        # Cap at reasonable maximum
        return min(batch_size, 32)
    
    return 1


def format_bytes(bytes_value: int) -> str:
    """
    Format bytes to human-readable string.
    
    Args:
        bytes_value: Number of bytes
        
    Returns:
        Formatted string (e.g., "1.5 GB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} PB"


def get_supported_operators() -> List[str]:
    """
    Get list of TensorRT supported ONNX operators.
    
    Returns:
        List of supported operator names
    """
    # This is a subset of commonly supported operators
    # Full list depends on TensorRT version
    return [
        'Add', 'Sub', 'Mul', 'Div', 'Pow',
        'MatMul', 'Gemm', 'Conv', 'ConvTranspose',
        'BatchNormalization', 'InstanceNormalization', 'LayerNormalization',
        'Relu', 'Sigmoid', 'Tanh', 'Softmax', 'LeakyRelu', 'Elu', 'Selu',
        'MaxPool', 'AveragePool', 'GlobalAveragePool', 'GlobalMaxPool',
        'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze', 'Flatten',
        'Concat', 'Split', 'Slice', 'Gather', 'Scatter',
        'Pad', 'Tile', 'Expand', 'Resize',
        'ReduceMean', 'ReduceSum', 'ReduceMax', 'ReduceMin',
        'Cast', 'Clip', 'Identity',
        'Constant', 'ConstantOfShape',
        'Shape', 'Size',
    ]


def check_operator_support(onnx_model_path: str) -> Dict[str, List[str]]:
    """
    Check which operators in ONNX model are supported by TensorRT.
    
    Args:
        onnx_model_path: Path to ONNX model
        
    Returns:
        Dictionary with 'supported' and 'unsupported' operator lists
    """
    try:
        import onnx
        
        model = onnx.load(onnx_model_path)
        supported_ops = set(get_supported_operators())
        
        model_ops = set()
        for node in model.graph.node:
            model_ops.add(node.op_type)
        
        result = {
            'supported': sorted(list(model_ops & supported_ops)),
            'unsupported': sorted(list(model_ops - supported_ops)),
        }
        
        return result
    except Exception as e:
        logging.warning(f"Failed to check operator support: {e}")
        return {'supported': [], 'unsupported': []}


def create_directory_structure(base_dir: str, model_name: str) -> Dict[str, str]:
    """
    Create directory structure for model deployment.
    
    Args:
        base_dir: Base output directory
        model_name: Name of the model
        
    Returns:
        Dictionary with created directory paths
    """
    dirs = {
        'base': base_dir,
        'onnx': os.path.join(base_dir, 'onnx'),
        'tensorrt': os.path.join(base_dir, 'tensorrt'),
        'triton': os.path.join(base_dir, 'triton_model_repository'),
        'triton_model': os.path.join(base_dir, 'triton_model_repository', model_name),
        'triton_model_version': os.path.join(base_dir, 'triton_model_repository', model_name, '1'),
        'logs': os.path.join(base_dir, 'logs'),
    }
    
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    return dirs


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries.
    
    Args:
        base_config: Base configuration
        override_config: Override configuration
        
    Returns:
        Merged configuration
    """
    result = base_config.copy()
    
    for key, value in override_config.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


def validate_config(config: Dict[str, Any]) -> List[str]:
    """
    Validate configuration structure.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    # Check required top-level keys
    required_keys = ['model', 'conversion', 'tensorrt']
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required key: {key}")
    
    # Validate model section
    if 'model' in config:
        model_config = config['model']
        if 'name' not in model_config:
            errors.append("Missing 'name' in model configuration")
        if 'type' not in model_config:
            errors.append("Missing 'type' in model configuration")
    
    # Validate TensorRT section
    if 'tensorrt' in config:
        trt_config = config['tensorrt']
        if 'precision' in trt_config:
            valid_precisions = ['fp32', 'fp16', 'int8']
            if trt_config['precision'] not in valid_precisions:
                errors.append(f"Invalid precision: {trt_config['precision']}. Must be one of {valid_precisions}")
    
    return errors
