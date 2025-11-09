#!/usr/bin/env python3
"""
Test script to demonstrate the GridSample 5D input issue and the fix.

This script creates an ONNX model with 5D GridSample input (as reported in issue #4618)
and shows how the improved error message helps users understand the limitation.

Issue: https://github.com/NVIDIA/TensorRT/issues/4618
"""

import torch
import torch.nn as nn
import numpy as np

try:
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("ONNX not available. Install with: pip install onnx")


class GridSample5DModel(nn.Module):
    """Model that uses 5D GridSample as reported in the issue."""
    
    def forward(self, img, grid):
        # This is the exact operation from the issue report
        # img: (1, 1, 512, 32, 32) - 5D tensor
        # grid: (1, 512, 32, 32, 3) - 5D tensor
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


class GridSample4DModel(nn.Module):
    """Model that uses 4D GridSample (supported by TensorRT)."""
    
    def forward(self, img, grid):
        # img: (1, 1, 32, 32) - 4D tensor
        # grid: (1, 32, 32, 2) - 4D tensor
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


def create_5d_onnx_model():
    """Create ONNX model with 5D GridSample (will fail in TensorRT)."""
    print("\n" + "="*70)
    print("Creating ONNX model with 5D GridSample input (Issue #4618)")
    print("="*70)
    
    model = GridSample5DModel()
    model.eval()
    
    # Create dummy inputs matching the issue report
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    print(f"Input shape: {img.shape} (5D)")
    print(f"Grid shape: {grid.shape} (5D)")
    
    if ONNX_AVAILABLE:
        output_path = "/tmp/gridsample_5d.onnx"
        torch.onnx.export(
            model,
            (img, grid),
            output_path,
            input_names=['input', 'grid'],
            output_names=['output'],
            opset_version=16
        )
        print(f"\n✓ ONNX model created: {output_path}")
        print("\nExpected TensorRT error (BEFORE fix):")
        print("  'addGridsample: Error Code 3: API Usage Error'")
        print("\nExpected TensorRT error (AFTER fix):")
        print("  'TensorRT only supports 4D input for GridSample operator (N, C, H, W).")
        print("   Input tensor has rank 5. The ONNX GridSample operator supports 5D inputs")
        print("   for volumetric data, but TensorRT does not. Consider reshaping the input")
        print("   or using alternative approaches.'")
        return output_path
    else:
        print("\n⚠ ONNX not available, skipping model export")
        return None


def create_4d_onnx_model():
    """Create ONNX model with 4D GridSample (supported by TensorRT)."""
    print("\n" + "="*70)
    print("Creating ONNX model with 4D GridSample input (Supported)")
    print("="*70)
    
    model = GridSample4DModel()
    model.eval()
    
    # Create dummy inputs with 4D tensors
    img = torch.ones((1, 1, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
    
    print(f"Input shape: {img.shape} (4D)")
    print(f"Grid shape: {grid.shape} (4D)")
    
    if ONNX_AVAILABLE:
        output_path = "/tmp/gridsample_4d.onnx"
        torch.onnx.export(
            model,
            (img, grid),
            output_path,
            input_names=['input', 'grid'],
            output_names=['output'],
            opset_version=16
        )
        print(f"\n✓ ONNX model created: {output_path}")
        print("\nExpected TensorRT behavior:")
        print("  ✓ Conversion should succeed")
        return output_path
    else:
        print("\n⚠ ONNX not available, skipping model export")
        return None


def print_workaround_suggestions():
    """Print suggestions for users encountering this issue."""
    print("\n" + "="*70)
    print("WORKAROUND SUGGESTIONS for 5D GridSample")
    print("="*70)
    print("""
If you need to use GridSample with 5D inputs in TensorRT, consider these approaches:

1. **Reshape to 4D**: If your use case allows, reshape the 5D tensor to 4D
   Example: (N, C, D, H, W) -> (N*D, C, H, W) or (N, C*D, H, W)
   Then reshape the output back to 5D

2. **Loop over depth dimension**: Process each depth slice separately
   Example: For (N, C, D, H, W), loop over D and apply 4D GridSample

3. **Custom plugin**: Implement a custom TensorRT plugin that supports 5D GridSample
   See: TensorRT plugin documentation

4. **Alternative operators**: Depending on your use case, consider using
   other TensorRT operators like Resize or Slice with appropriate transformations

5. **Use PyTorch/ONNX Runtime**: If TensorRT is not strictly required,
   consider using PyTorch or ONNX Runtime which support 5D GridSample
""")


def main():
    print("="*70)
    print("TensorRT GridSample 5D Input Issue #4618 - Test Script")
    print("="*70)
    print("\nThis script demonstrates the issue and the fix for GridSample")
    print("with 5D inputs in TensorRT.")
    
    # Create test models
    model_5d = create_5d_onnx_model()
    model_4d = create_4d_onnx_model()
    
    # Print workarounds
    print_workaround_suggestions()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("""
The fix adds proper validation in the ONNX parser to detect 5D inputs
and provide a clear, actionable error message instead of a cryptic API error.

File modified: parsers/onnx/onnxOpImporters.cpp
Function: DEFINE_BUILTIN_OP_IMPORTER(GridSample)

The validation checks that input rank == 4 before calling addGridSample(),
and provides a detailed error message explaining the limitation and suggesting
alternatives.
""")


if __name__ == "__main__":
    main()
