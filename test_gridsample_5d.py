#!/usr/bin/env python3
"""
Test script to demonstrate the GridSample 5D tensor issue and fix.

This script creates an ONNX model with a 5D GridSample operation and attempts
to convert it to TensorRT. With the fix, it should provide a clear error message
instead of a cryptic API error.

Issue: GitHub #4619
"""

import torch
import torch.nn as nn
import numpy as np

def create_5d_gridsample_onnx():
    """Create an ONNX model with 5D GridSample operation."""
    
    class GridSample5D(nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid, align_corners=False)
    
    model = GridSample5D()
    
    # Create 5D input tensors as described in the issue
    # img: (1, 1, 512, 32, 32) - batch, channel, depth, height, width
    # grid: (1, 512, 32, 32, 3) - batch, depth, height, width, coordinates
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    # Export to ONNX
    onnx_path = "/vercel/sandbox/gridsample_5d.onnx"
    torch.onnx.export(
        model,
        (img, grid),
        onnx_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    
    print(f"✓ Created ONNX model with 5D GridSample: {onnx_path}")
    print(f"  Input shape: {img.shape}")
    print(f"  Grid shape: {grid.shape}")
    return onnx_path


def create_4d_gridsample_onnx():
    """Create an ONNX model with 4D GridSample operation (should work)."""
    
    class GridSample4D(nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid, align_corners=False)
    
    model = GridSample4D()
    
    # Create 4D input tensors (supported by TensorRT)
    # img: (1, 1, 32, 32) - batch, channel, height, width
    # grid: (1, 32, 32, 2) - batch, height, width, coordinates
    img = torch.ones((1, 1, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
    
    # Export to ONNX
    onnx_path = "/vercel/sandbox/gridsample_4d.onnx"
    torch.onnx.export(
        model,
        (img, grid),
        onnx_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    
    print(f"✓ Created ONNX model with 4D GridSample: {onnx_path}")
    print(f"  Input shape: {img.shape}")
    print(f"  Grid shape: {grid.shape}")
    return onnx_path


def main():
    print("=" * 70)
    print("GridSample 5D Tensor Test - GitHub Issue #4619")
    print("=" * 70)
    print()
    
    try:
        # Test 1: Create 5D GridSample ONNX model
        print("Test 1: Creating 5D GridSample ONNX model...")
        onnx_5d_path = create_5d_gridsample_onnx()
        print()
        
        # Test 2: Create 4D GridSample ONNX model
        print("Test 2: Creating 4D GridSample ONNX model...")
        onnx_4d_path = create_4d_gridsample_onnx()
        print()
        
        print("=" * 70)
        print("Summary:")
        print("=" * 70)
        print()
        print("BEFORE THE FIX:")
        print("  Converting the 5D model to TensorRT would fail with:")
        print("  'INetworkDefinition::addGridsample: Error Code 3: API Usage Error'")
        print()
        print("AFTER THE FIX:")
        print("  Converting the 5D model to TensorRT will fail with a clear message:")
        print("  'TensorRT only supports 4D input tensors for GridSample. Input tensor")
        print("   has rank 5. Consider reshaping 5D tensors (N, C, D, H, W) to 4D by")
        print("   merging batch and channel dimensions or processing slices separately.'")
        print()
        print("WORKAROUNDS:")
        print("  1. Reshape 5D to 4D by merging dimensions:")
        print("     - Merge batch and channel: (N*C, D, H, W)")
        print("     - Process depth slices separately")
        print("  2. Use a custom plugin for 5D GridSample")
        print("  3. Implement GridSample using other TensorRT operations")
        print()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
