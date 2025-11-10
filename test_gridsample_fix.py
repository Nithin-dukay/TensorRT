#!/usr/bin/env python3
"""
Test script to verify GridSample 5D input validation fix.
This script creates ONNX models with both 4D and 5D GridSample operations
and tests the TensorRT ONNX parser behavior.
"""

import torch
import torch.nn.functional as F
import numpy as np

def create_gridsample_onnx_model(input_shape, grid_shape, output_path):
    """
    Create an ONNX model with GridSample operation.
    
    Args:
        input_shape: Shape of input tensor (e.g., (1, 1, 512, 32, 32) for 5D)
        grid_shape: Shape of grid tensor (e.g., (1, 512, 32, 32, 3) for 5D)
        output_path: Path to save the ONNX model
    """
    
    class GridSampleModel(torch.nn.Module):
        def forward(self, img, grid):
            return F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    
    model = GridSampleModel()
    model.eval()
    
    # Create dummy inputs
    dummy_img = torch.randn(*input_shape, dtype=torch.float32)
    dummy_grid = torch.randn(*grid_shape, dtype=torch.float32)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (dummy_img, dummy_grid),
        output_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        do_constant_folding=False
    )
    
    print(f"Created ONNX model: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Grid shape: {grid_shape}")
    return output_path

def main():
    print("=" * 80)
    print("GridSample 5D Input Validation Test")
    print("=" * 80)
    print()
    
    # Test Case 1: 5D input (should fail with clear error message)
    print("Test Case 1: Creating 5D GridSample model (should fail in TensorRT)")
    print("-" * 80)
    model_5d = create_gridsample_onnx_model(
        input_shape=(1, 1, 512, 32, 32),
        grid_shape=(1, 512, 32, 32, 3),
        output_path="/tmp/gridsample_5d.onnx"
    )
    print()
    
    # Test Case 2: 4D input (should work)
    print("Test Case 2: Creating 4D GridSample model (should work in TensorRT)")
    print("-" * 80)
    model_4d = create_gridsample_onnx_model(
        input_shape=(1, 3, 64, 64),
        grid_shape=(1, 64, 64, 2),
        output_path="/tmp/gridsample_4d.onnx"
    )
    print()
    
    print("=" * 80)
    print("ONNX models created successfully!")
    print("=" * 80)
    print()
    print("To test with TensorRT ONNX parser:")
    print("  1. Build the TensorRT OSS project")
    print("  2. Use trtexec or the ONNX parser API to load these models")
    print("  3. The 5D model should now show a clear error message")
    print("  4. The 4D model should convert successfully")
    print()
    print(f"5D model: {model_5d}")
    print(f"4D model: {model_4d}")

if __name__ == "__main__":
    main()
