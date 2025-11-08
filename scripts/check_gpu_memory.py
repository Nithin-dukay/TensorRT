#!/usr/bin/env python3
"""
GPU Memory Checker for TensorRT Engine Building

This script helps determine appropriate memory settings for building
TensorRT engines based on available GPU memory and model characteristics.

Usage:
    python check_gpu_memory.py [--onnx model.onnx] [--gpu-id 0]
"""

import argparse
import subprocess
import sys
import os
from typing import Optional, Dict, List, Tuple


def get_gpu_info(gpu_id: int = 0) -> Optional[Dict[str, float]]:
    """
    Get GPU memory information using nvidia-smi.
    
    Args:
        gpu_id: GPU device ID to query
        
    Returns:
        Dictionary with 'total', 'used', and 'free' memory in GB, or None if failed
    """
    try:
        # Query GPU memory
        cmd = [
            'nvidia-smi',
            f'--id={gpu_id}',
            '--query-gpu=memory.total,memory.used,memory.free',
            '--format=csv,noheader,nounits'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # Parse output
        values = result.stdout.strip().split(',')
        total_mb, used_mb, free_mb = [float(v.strip()) for v in values]
        
        return {
            'total': total_mb / 1024,  # Convert to GB
            'used': used_mb / 1024,
            'free': free_mb / 1024
        }
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
        print(f"Error querying GPU: {e}", file=sys.stderr)
        return None


def get_gpu_name(gpu_id: int = 0) -> Optional[str]:
    """Get GPU name."""
    try:
        cmd = ['nvidia-smi', f'--id={gpu_id}', '--query-gpu=name', '--format=csv,noheader']
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_onnx_model_size(onnx_path: str) -> Optional[float]:
    """
    Get ONNX model file size in GB.
    
    Args:
        onnx_path: Path to ONNX model file
        
    Returns:
        Model size in GB, or None if file doesn't exist
    """
    if not os.path.exists(onnx_path):
        return None
    
    size_bytes = os.path.getsize(onnx_path)
    return size_bytes / (1024 ** 3)  # Convert to GB


def estimate_build_memory(model_size_gb: float, optimization_level: int = 1) -> Dict[str, float]:
    """
    Estimate memory requirements for building TensorRT engine.
    
    Args:
        model_size_gb: ONNX model size in GB
        optimization_level: Builder optimization level (0-5)
        
    Returns:
        Dictionary with estimated memory requirements
    """
    # Base memory multiplier (rough estimate)
    # Higher optimization levels require more memory for tactic evaluation
    multipliers = {
        0: 2.0,   # Minimal optimization
        1: 3.0,   # Low optimization
        2: 4.0,   # Medium-low optimization
        3: 6.0,   # Medium optimization (default)
        4: 8.0,   # High optimization
        5: 10.0   # Maximum optimization
    }
    
    multiplier = multipliers.get(optimization_level, 6.0)
    
    # Estimate peak memory during build
    estimated_peak = model_size_gb * multiplier
    
    # Recommended workspace size (typically 1/3 to 1/2 of available memory)
    recommended_workspace = estimated_peak * 0.4
    
    return {
        'estimated_peak': estimated_peak,
        'recommended_workspace': recommended_workspace,
        'minimum_workspace': model_size_gb * 1.5
    }


def recommend_settings(gpu_memory: Dict[str, float], 
                       model_size_gb: Optional[float] = None) -> Dict[str, any]:
    """
    Recommend TensorRT build settings based on available GPU memory.
    
    Args:
        gpu_memory: Dictionary with GPU memory info
        model_size_gb: ONNX model size in GB (optional)
        
    Returns:
        Dictionary with recommended settings
    """
    free_gb = gpu_memory['free']
    total_gb = gpu_memory['total']
    
    # Conservative workspace size (use 40% of free memory)
    workspace_gb = free_gb * 0.4
    
    # Determine optimization level based on available memory
    if model_size_gb:
        memory_ratio = free_gb / model_size_gb
        
        if memory_ratio < 3:
            opt_level = 0
            max_tactics = 10
            precision = "fp16"
        elif memory_ratio < 5:
            opt_level = 1
            max_tactics = 20
            precision = "fp16"
        elif memory_ratio < 8:
            opt_level = 2
            max_tactics = 30
            precision = "fp16"
        else:
            opt_level = 3
            max_tactics = -1  # Let TensorRT decide
            precision = "best"
    else:
        # Default conservative settings
        if free_gb < 8:
            opt_level = 0
            max_tactics = 10
            precision = "fp16"
        elif free_gb < 16:
            opt_level = 1
            max_tactics = 20
            precision = "fp16"
        else:
            opt_level = 2
            max_tactics = 30
            precision = "fp16"
    
    return {
        'workspace_gb': workspace_gb,
        'optimization_level': opt_level,
        'max_tactics': max_tactics,
        'precision': precision
    }


def format_command(onnx_path: str, settings: Dict[str, any]) -> str:
    """
    Format trtexec command with recommended settings.
    
    Args:
        onnx_path: Path to ONNX model
        settings: Dictionary with recommended settings
        
    Returns:
        Formatted trtexec command string
    """
    engine_path = onnx_path.replace('.onnx', '.engine')
    workspace_mb = int(settings['workspace_gb'] * 1024)
    
    cmd_parts = [
        'trtexec',
        f'--onnx={onnx_path}',
        f'--saveEngine={engine_path}',
        f'--{settings["precision"]}',
        f'--memPoolSize=workspace:{workspace_mb}M',
        f'--builderOptimizationLevel={settings["optimization_level"]}'
    ]
    
    if settings['max_tactics'] > 0:
        cmd_parts.append(f'--maxTactics={settings["max_tactics"]}')
    
    return ' \\\n    '.join(cmd_parts)


def print_recommendations(gpu_memory: Dict[str, float],
                         model_size_gb: Optional[float],
                         onnx_path: Optional[str],
                         gpu_name: Optional[str]):
    """Print formatted recommendations."""
    
    print("=" * 70)
    print("TensorRT Engine Build - GPU Memory Analysis")
    print("=" * 70)
    print()
    
    # GPU Information
    if gpu_name:
        print(f"GPU: {gpu_name}")
    print(f"Total GPU Memory:     {gpu_memory['total']:.2f} GB")
    print(f"Used GPU Memory:      {gpu_memory['used']:.2f} GB")
    print(f"Free GPU Memory:      {gpu_memory['free']:.2f} GB")
    print()
    
    # Model Information
    if model_size_gb:
        print(f"ONNX Model Size:      {model_size_gb:.2f} GB")
        print()
    
    # Get recommendations
    settings = recommend_settings(gpu_memory, model_size_gb)
    
    print("RECOMMENDED SETTINGS")
    print("-" * 70)
    print(f"Workspace Size:       {settings['workspace_gb']:.2f} GB")
    print(f"Optimization Level:   {settings['optimization_level']} (0=fastest build, 5=best performance)")
    print(f"Max Tactics:          {settings['max_tactics'] if settings['max_tactics'] > 0 else 'auto'}")
    print(f"Precision:            {settings['precision']}")
    print()
    
    # Memory estimates if model size is known
    if model_size_gb:
        estimates = estimate_build_memory(model_size_gb, settings['optimization_level'])
        print("ESTIMATED MEMORY USAGE")
        print("-" * 70)
        print(f"Peak Build Memory:    {estimates['estimated_peak']:.2f} GB")
        print(f"Minimum Workspace:    {estimates['minimum_workspace']:.2f} GB")
        print()
        
        # Check if we have enough memory
        if estimates['estimated_peak'] > gpu_memory['free']:
            print("⚠️  WARNING: Estimated peak memory exceeds available GPU memory!")
            print("   Consider:")
            print("   - Building on a system with more GPU memory")
            print("   - Reducing optimization level further")
            print("   - Using INT8 precision (requires calibration)")
            print()
    
    # Generate command
    if onnx_path:
        print("RECOMMENDED COMMAND")
        print("-" * 70)
        print(format_command(onnx_path, settings))
        print()
    
    # Additional tips
    print("ADDITIONAL TIPS")
    print("-" * 70)
    print("1. Close other GPU applications to free up memory")
    print("2. Monitor GPU memory during build: watch -n 1 nvidia-smi")
    print("3. Use timing cache for faster subsequent builds:")
    print("   --timingCacheFile=model.cache")
    print("4. If build fails, try:")
    print("   - Lower optimization level: --builderOptimizationLevel=0")
    print("   - Smaller workspace: --memPoolSize=workspace:2G")
    print("   - Fewer tactics: --maxTactics=10")
    print()
    print("For more information, see: documents/troubleshooting_memory_issues.md")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Check GPU memory and recommend TensorRT build settings',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--onnx',
        type=str,
        help='Path to ONNX model file (optional)'
    )
    parser.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='GPU device ID (default: 0)'
    )
    parser.add_argument(
        '--opt-level',
        type=int,
        choices=range(6),
        default=None,
        help='Override optimization level (0-5)'
    )
    
    args = parser.parse_args()
    
    # Get GPU information
    gpu_memory = get_gpu_info(args.gpu_id)
    if not gpu_memory:
        print("Error: Could not query GPU information.", file=sys.stderr)
        print("Make sure nvidia-smi is available and GPU is accessible.", file=sys.stderr)
        sys.exit(1)
    
    gpu_name = get_gpu_name(args.gpu_id)
    
    # Get model size if ONNX path provided
    model_size_gb = None
    if args.onnx:
        model_size_gb = get_onnx_model_size(args.onnx)
        if model_size_gb is None:
            print(f"Warning: Could not find ONNX file: {args.onnx}", file=sys.stderr)
            args.onnx = None
    
    # Print recommendations
    print_recommendations(gpu_memory, model_size_gb, args.onnx, gpu_name)


if __name__ == '__main__':
    main()
