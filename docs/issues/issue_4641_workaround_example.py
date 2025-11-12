#!/usr/bin/env python3
"""
Workaround examples for TensorRT Issue #4641: Cask Convolution Dynamic Shapes

This script demonstrates various workarounds for the "Cask convolution isConsistent 
check failed" error when using dynamic shapes with stride=kernel_size convolutions.
"""

import torch
import torch.nn as nn
import tensorrt as trt
import numpy as np
from typing import List, Tuple, Dict, Optional
import os


class OriginalModel(nn.Module):
    """Original model with problematic convolution"""
    def __init__(self, depth_feature_dim=160, dim=40):
        super().__init__()
        # This configuration causes issues with dynamic shapes in TensorRT
        self.depth_feature_down = nn.Conv2d(
            depth_feature_dim, dim, 
            kernel_size=4, stride=4, padding=0
        )
    
    def forward(self, x):
        return self.depth_feature_down(x)


class WorkaroundModel1(nn.Module):
    """Workaround 1: Use MaxPool + Conv instead of large stride"""
    def __init__(self, depth_feature_dim=160, dim=40):
        super().__init__()
        self.depth_feature_down = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(depth_feature_dim, dim, kernel_size=2, stride=2, padding=0)
        )
    
    def forward(self, x):
        return self.depth_feature_down(x)


class WorkaroundModel2(nn.Module):
    """Workaround 2: Use different kernel/stride combination"""
    def __init__(self, depth_feature_dim=160, dim=40):
        super().__init__()
        # Use kernel=3, stride=4 with padding to maintain similar receptive field
        self.depth_feature_down = nn.Conv2d(
            depth_feature_dim, dim,
            kernel_size=3, stride=4, padding=1
        )
    
    def forward(self, x):
        return self.depth_feature_down(x)


class WorkaroundModel3(nn.Module):
    """Workaround 3: Use two sequential convolutions"""
    def __init__(self, depth_feature_dim=160, dim=40):
        super().__init__()
        self.depth_feature_down = nn.Sequential(
            nn.Conv2d(depth_feature_dim, depth_feature_dim, 
                     kernel_size=2, stride=2, padding=0),
            nn.Conv2d(depth_feature_dim, dim, 
                     kernel_size=2, stride=2, padding=0)
        )
    
    def forward(self, x):
        return self.depth_feature_down(x)


def export_onnx_model(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 160, 320, 320),
    dynamic_axes: Optional[Dict] = None,
    opset_version: int = 17
):
    """
    Export PyTorch model to ONNX format
    
    Args:
        model: PyTorch model to export
        output_path: Path to save ONNX model
        input_shape: Input tensor shape (batch, channels, height, width)
        dynamic_axes: Dictionary specifying dynamic axes
        opset_version: ONNX opset version
    """
    model.eval()
    dummy_input = torch.randn(*input_shape)
    
    if dynamic_axes is None:
        # Default: make height and width dynamic
        dynamic_axes = {
            'input': {0: 'batch', 2: 'height', 3: 'width'},
            'output': {0: 'batch', 2: 'height', 3: 'width'}
        }
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True
    )
    print(f"Exported ONNX model to: {output_path}")


def build_trt_engine_static(
    onnx_path: str,
    engine_path: str,
    input_shape: Tuple[int, int, int, int],
    fp16: bool = False
) -> bool:
    """
    Build TensorRT engine with static input shape
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        input_shape: Static input shape (batch, channels, height, width)
        fp16: Enable FP16 precision
    
    Returns:
        True if successful, False otherwise
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Build engine
    print(f"Building engine with static shape: {input_shape}")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Successfully built engine: {engine_path}")
    return True


def build_trt_engine_dynamic(
    onnx_path: str,
    engine_path: str,
    min_shape: Tuple[int, int, int, int],
    opt_shape: Tuple[int, int, int, int],
    max_shape: Tuple[int, int, int, int],
    fp16: bool = False,
    exclude_cask: bool = False
) -> bool:
    """
    Build TensorRT engine with dynamic input shapes
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        min_shape: Minimum input shape
        opt_shape: Optimal input shape
        max_shape: Maximum input shape
        fp16: Enable FP16 precision
        exclude_cask: Exclude Cask convolution tactics
    
    Returns:
        True if successful, False otherwise
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Exclude Cask tactics if requested (workaround)
    if exclude_cask:
        print("Excluding EDGE_MASK_CONVOLUTIONS (Cask) tactics")
        config.set_tactic_sources(
            trt.TacticSource.CUBLAS | 
            trt.TacticSource.CUBLAS_LT | 
            trt.TacticSource.CUDNN
        )
    
    # Set optimization profile
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)
    
    # Build engine
    print(f"Building engine with dynamic shapes:")
    print(f"  Min: {min_shape}")
    print(f"  Opt: {opt_shape}")
    print(f"  Max: {max_shape}")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Successfully built engine: {engine_path}")
    return True


def build_multiple_static_engines(
    onnx_path: str,
    output_dir: str,
    input_sizes: List[Tuple[int, int]],
    channels: int = 160,
    fp16: bool = False
):
    """
    Build multiple static engines for different input sizes (Workaround 1)
    
    Args:
        onnx_path: Path to ONNX model
        output_dir: Directory to save engines
        input_sizes: List of (height, width) tuples
        channels: Number of input channels
        fp16: Enable FP16 precision
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for h, w in input_sizes:
        engine_path = os.path.join(output_dir, f"engine_{h}x{w}.trt")
        input_shape = (1, channels, h, w)
        
        success = build_trt_engine_static(
            onnx_path, engine_path, input_shape, fp16
        )
        
        if not success:
            print(f"Failed to build engine for shape {h}x{w}")


def main():
    """Main function demonstrating all workarounds"""
    
    print("=" * 80)
    print("TensorRT Issue #4641 Workaround Examples")
    print("=" * 80)
    
    # Create output directory
    output_dir = "issue_4641_outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Example 1: Export original problematic model
    print("\n1. Exporting original model (problematic with dynamic shapes)...")
    original_model = OriginalModel()
    export_onnx_model(
        original_model,
        os.path.join(output_dir, "original_model.onnx")
    )
    
    # Example 2: Export workaround models
    print("\n2. Exporting workaround models...")
    
    workaround1 = WorkaroundModel1()
    export_onnx_model(
        workaround1,
        os.path.join(output_dir, "workaround1_maxpool_conv.onnx")
    )
    
    workaround2 = WorkaroundModel2()
    export_onnx_model(
        workaround2,
        os.path.join(output_dir, "workaround2_different_kernel.onnx")
    )
    
    workaround3 = WorkaroundModel3()
    export_onnx_model(
        workaround3,
        os.path.join(output_dir, "workaround3_sequential_conv.onnx")
    )
    
    # Example 3: Build static engines (always works)
    print("\n3. Building static engines (Workaround: Multiple Static Engines)...")
    input_sizes = [(320, 320), (256, 320), (128, 320)]
    
    for h, w in input_sizes:
        engine_path = os.path.join(output_dir, f"static_engine_{h}x{w}.trt")
        success = build_trt_engine_static(
            os.path.join(output_dir, "original_model.onnx"),
            engine_path,
            (1, 160, h, w)
        )
        if success:
            print(f"  ✓ Built static engine for {h}x{w}")
    
    # Example 4: Try building dynamic engine with workaround models
    print("\n4. Building dynamic engines with workaround models...")
    
    workaround_models = [
        ("workaround1_maxpool_conv.onnx", "MaxPool + Conv"),
        ("workaround2_different_kernel.onnx", "Different Kernel"),
        ("workaround3_sequential_conv.onnx", "Sequential Conv")
    ]
    
    for onnx_file, description in workaround_models:
        print(f"\n  Testing {description}...")
        engine_path = os.path.join(output_dir, onnx_file.replace('.onnx', '_dynamic.trt'))
        
        success = build_trt_engine_dynamic(
            os.path.join(output_dir, onnx_file),
            engine_path,
            min_shape=(1, 160, 32, 320),
            opt_shape=(1, 160, 320, 320),
            max_shape=(1, 160, 480, 640)
        )
        
        if success:
            print(f"  ✓ Successfully built dynamic engine with {description}")
        else:
            print(f"  ✗ Failed to build dynamic engine with {description}")
    
    # Example 5: Try with excluded Cask tactics
    print("\n5. Building with excluded Cask tactics (Workaround)...")
    engine_path = os.path.join(output_dir, "original_no_cask_dynamic.trt")
    
    success = build_trt_engine_dynamic(
        os.path.join(output_dir, "original_model.onnx"),
        engine_path,
        min_shape=(1, 160, 256, 320),  # Narrower range
        opt_shape=(1, 160, 320, 320),
        max_shape=(1, 160, 384, 480),  # Narrower range
        exclude_cask=True
    )
    
    if success:
        print("  ✓ Successfully built with excluded Cask tactics")
    else:
        print("  ✗ Failed even with excluded Cask tactics")
    
    print("\n" + "=" * 80)
    print("Workaround demonstration complete!")
    print(f"Output files saved to: {output_dir}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
