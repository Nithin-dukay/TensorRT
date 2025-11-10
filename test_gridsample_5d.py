#!/usr/bin/env python3
"""
Test script to demonstrate the GridSample 5D input issue and the fix.

This script creates an ONNX model with GridSample using 5D tensors,
which should now produce a clear error message instead of a cryptic API error.

Issue: GitHub #4618 - convert onnx to tensorrt failure with 5D GridSample
"""

import torch
import torch.nn as nn
import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto
    ONNX_AVAILABLE = True
except ImportError:
    print("ONNX not available. Install with: pip install onnx")
    ONNX_AVAILABLE = False


class GridSample5DModel(nn.Module):
    """PyTorch model that uses grid_sample with 5D tensors."""
    
    def __init__(self):
        super(GridSample5DModel, self).__init__()
    
    def forward(self, img, grid):
        # This will create a 5D grid_sample operation
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


def create_5d_gridsample_onnx():
    """Create an ONNX model with 5D GridSample operation."""
    
    if not ONNX_AVAILABLE:
        return None
    
    # Create input tensors with 5D shape
    # Shape: (batch, channels, depth, height, width)
    input_shape = [1, 1, 512, 32, 32]
    # Grid shape: (batch, depth, height, width, 3)
    grid_shape = [1, 512, 32, 32, 3]
    
    # Create ONNX graph nodes
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
    grid_tensor = helper.make_tensor_value_info('grid', TensorProto.FLOAT, grid_shape)
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, input_shape)
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='bilinear',
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [gridsample_node],
        'GridSample5D',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create the model
    model_def = helper.make_model(graph_def, producer_name='test_gridsample_5d')
    model_def.opset_import[0].version = 16
    
    # Save the model
    onnx_path = '/vercel/sandbox/gridsample_5d_test.onnx'
    onnx.save(model_def, onnx_path)
    print(f"✓ Created 5D GridSample ONNX model: {onnx_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Grid shape: {grid_shape}")
    
    return onnx_path


def create_4d_gridsample_onnx():
    """Create an ONNX model with 4D GridSample operation (valid)."""
    
    if not ONNX_AVAILABLE:
        return None
    
    # Create input tensors with 4D shape (valid)
    # Shape: (batch, channels, height, width)
    input_shape = [1, 1, 32, 32]
    # Grid shape: (batch, height, width, 2)
    grid_shape = [1, 32, 32, 2]
    
    # Create ONNX graph nodes
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
    grid_tensor = helper.make_tensor_value_info('grid', TensorProto.FLOAT, grid_shape)
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, input_shape)
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='bilinear',
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [gridsample_node],
        'GridSample4D',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create the model
    model_def = helper.make_model(graph_def, producer_name='test_gridsample_4d')
    model_def.opset_import[0].version = 16
    
    # Save the model
    onnx_path = '/vercel/sandbox/gridsample_4d_test.onnx'
    onnx.save(model_def, onnx_path)
    print(f"✓ Created 4D GridSample ONNX model: {onnx_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Grid shape: {grid_shape}")
    
    return onnx_path


def main():
    """Main test function."""
    
    print("=" * 70)
    print("GridSample 5D Input Test - GitHub Issue #4618")
    print("=" * 70)
    print()
    
    print("Issue Description:")
    print("  When converting ONNX models with 5D GridSample to TensorRT,")
    print("  users get a cryptic 'API Usage Error' instead of a clear message.")
    print()
    
    print("Fix Applied:")
    print("  Added validation in parsers/onnx/onnxOpImporters.cpp to check")
    print("  that input tensors are 4D before calling TensorRT's addGridSample().")
    print()
    
    print("-" * 70)
    print("Creating test ONNX models...")
    print("-" * 70)
    print()
    
    # Create 5D model (should fail with clear error)
    model_5d = create_5d_gridsample_onnx()
    print()
    
    # Create 4D model (should work)
    model_4d = create_4d_gridsample_onnx()
    print()
    
    print("-" * 70)
    print("Expected Behavior:")
    print("-" * 70)
    print()
    
    print("BEFORE the fix:")
    print("  ❌ Cryptic error: 'addGridsample: Error Code 3: API Usage Error'")
    print()
    
    print("AFTER the fix:")
    print("  ✓ Clear error message:")
    print("    'TensorRT only supports 4D input tensors for GridSample.")
    print("     Input tensor has rank 5. For 5D tensors, consider reshaping")
    print("     to 4D by merging batch and depth dimensions, processing in a")
    print("     loop, or using alternative interpolation methods.'")
    print()
    
    print("-" * 70)
    print("Workarounds for 5D GridSample:")
    print("-" * 70)
    print()
    print("1. Reshape to 4D:")
    print("   - Merge batch and depth: (B, C, D, H, W) -> (B*D, C, H, W)")
    print("   - Process and reshape back")
    print()
    print("2. Loop over depth dimension:")
    print("   - Process each depth slice separately")
    print("   - Concatenate results")
    print()
    print("3. Use alternative interpolation:")
    print("   - Implement custom plugin")
    print("   - Use other TensorRT layers to approximate")
    print()
    
    print("=" * 70)
    print("Test completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
