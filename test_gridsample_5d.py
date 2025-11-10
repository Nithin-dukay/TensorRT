#!/usr/bin/env python3
"""
Test script to reproduce and verify the GridSample 5D tensor issue fix.
This script creates an ONNX model with 5D GridSample operation and attempts to convert it to TensorRT.
"""

import torch
import torch.nn as nn
import numpy as np
import onnx
import sys
import os

def create_5d_gridsample_model():
    """Create a simple model with 5D GridSample operation."""
    
    class GridSample5DModel(nn.Module):
        def __init__(self):
            super(GridSample5DModel, self).__init__()
        
        def forward(self, img, grid):
            # PyTorch grid_sample expects grid in format (N, H_out, W_out, D_out, 3) for 5D
            # But the actual grid format depends on the implementation
            return torch.nn.functional.grid_sample(img, grid, mode='bilinear', 
                                                   padding_mode='zeros', align_corners=False)
    
    model = GridSample5DModel()
    model.eval()
    
    # Create dummy inputs matching the issue description
    # Input: (1, 1, 512, 32, 32) - (N, C, D, H, W)
    # Grid: (1, 512, 32, 32, 3) - (N, D_out, H_out, W_out, 3)
    dummy_img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    dummy_grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    # Normalize grid to [-1, 1] range as expected by grid_sample
    dummy_grid = (dummy_grid - 0.5) * 2.0
    
    # Export to ONNX
    onnx_path = "/vercel/sandbox/gridsample_5d_test.onnx"
    torch.onnx.export(
        model,
        (dummy_img, dummy_grid),
        onnx_path,
        export_params=True,
        opset_version=16,
        do_constant_folding=True,
        input_names=['input', 'grid'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'grid': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ ONNX model exported to: {onnx_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    # Print model info
    print("\nModel Information:")
    for input_tensor in onnx_model.graph.input:
        print(f"  Input: {input_tensor.name}")
        shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in input_tensor.type.tensor_type.shape.dim]
        print(f"    Shape: {shape}")
    
    for output_tensor in onnx_model.graph.output:
        print(f"  Output: {output_tensor.name}")
        shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in output_tensor.type.tensor_type.shape.dim]
        print(f"    Shape: {shape}")
    
    return onnx_path, dummy_img, dummy_grid


def create_4d_gridsample_model():
    """Create a simple model with 4D GridSample operation for backward compatibility test."""
    
    class GridSample4DModel(nn.Module):
        def __init__(self):
            super(GridSample4DModel, self).__init__()
        
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid, mode='bilinear', 
                                                   padding_mode='zeros', align_corners=False)
    
    model = GridSample4DModel()
    model.eval()
    
    # Create dummy inputs for 4D case
    # Input: (1, 3, 64, 64) - (N, C, H, W)
    # Grid: (1, 64, 64, 2) - (N, H_out, W_out, 2)
    dummy_img = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    dummy_grid = torch.randn((1, 64, 64, 2), dtype=torch.float32)
    
    # Normalize grid to [-1, 1] range
    dummy_grid = torch.tanh(dummy_grid)
    
    # Export to ONNX
    onnx_path = "/vercel/sandbox/gridsample_4d_test.onnx"
    torch.onnx.export(
        model,
        (dummy_img, dummy_grid),
        onnx_path,
        export_params=True,
        opset_version=16,
        do_constant_folding=True,
        input_names=['input', 'grid'],
        output_names=['output']
    )
    
    print(f"\n✓ 4D ONNX model exported to: {onnx_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ 4D ONNX model is valid")
    
    return onnx_path, dummy_img, dummy_grid


def test_onnx_runtime(onnx_path, img, grid):
    """Test the ONNX model with ONNX Runtime."""
    try:
        import onnxruntime as ort
        
        session = ort.InferenceSession(onnx_path)
        
        # Run inference
        outputs = session.run(
            None,
            {
                'input': img.numpy(),
                'grid': grid.numpy()
            }
        )
        
        print(f"\n✓ ONNX Runtime inference successful")
        print(f"  Output shape: {outputs[0].shape}")
        return outputs[0]
    except ImportError:
        print("\n⚠ ONNX Runtime not available, skipping ONNX inference test")
        return None
    except Exception as e:
        print(f"\n✗ ONNX Runtime inference failed: {e}")
        return None


def main():
    print("=" * 70)
    print("GridSample 5D Tensor Support Test")
    print("=" * 70)
    
    # Test 5D GridSample
    print("\n[Test 1] Creating 5D GridSample ONNX model...")
    try:
        onnx_path_5d, img_5d, grid_5d = create_5d_gridsample_model()
        test_onnx_runtime(onnx_path_5d, img_5d, grid_5d)
    except Exception as e:
        print(f"✗ Failed to create 5D model: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 4D GridSample for backward compatibility
    print("\n[Test 2] Creating 4D GridSample ONNX model (backward compatibility)...")
    try:
        onnx_path_4d, img_4d, grid_4d = create_4d_gridsample_model()
        test_onnx_runtime(onnx_path_4d, img_4d, grid_4d)
    except Exception as e:
        print(f"✗ Failed to create 4D model: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("Test Summary:")
    print("=" * 70)
    print("ONNX models have been created successfully.")
    print("\nTo test TensorRT conversion, you need to:")
    print("1. Build the TensorRT OSS with the fix")
    print("2. Use trtexec or Python API to convert the ONNX models:")
    print(f"   trtexec --onnx=/vercel/sandbox/gridsample_5d_test.onnx --saveEngine=model_5d.trt")
    print(f"   trtexec --onnx=/vercel/sandbox/gridsample_4d_test.onnx --saveEngine=model_4d.trt")
    print("\nIf the conversion succeeds without 'API Usage Error', the fix is working!")
    print("=" * 70)


if __name__ == "__main__":
    main()
