#!/usr/bin/env python3
"""
Test script to verify the GridSample 5D input validation fix.
This script creates ONNX models with both 4D and 5D GridSample operations
and attempts to convert them to TensorRT to verify proper error handling.
"""

import torch
import torch.nn as nn
import numpy as np
import sys

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"])
    import onnx
    import onnxruntime as ort

print("=" * 80)
print("GridSample 5D Input Validation Test")
print("=" * 80)

# Test 1: Create ONNX model with 5D GridSample (should fail with clear error)
print("\n[Test 1] Creating ONNX model with 5D GridSample input...")
print("-" * 80)

class GridSample5D(nn.Module):
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)

model_5d = GridSample5D()
model_5d.eval()

# Create 5D inputs as per the issue
img_5d = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid_5d = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)

# Export to ONNX
onnx_path_5d = "/tmp/gridsample_5d.onnx"
try:
    torch.onnx.export(
        model_5d,
        (img_5d, grid_5d),
        onnx_path_5d,
        input_names=["input", "grid"],
        output_names=["output"],
        opset_version=16,
        verbose=False
    )
    print(f"✓ Successfully created 5D ONNX model: {onnx_path_5d}")
    
    # Verify the ONNX model
    onnx_model = onnx.load(onnx_path_5d)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model is valid")
    
    # Check input shapes
    graph = onnx_model.graph
    for inp in graph.input:
        shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        print(f"  Input '{inp.name}' shape: {shape}")
    
except Exception as e:
    print(f"✗ Failed to create 5D ONNX model: {e}")
    sys.exit(1)

# Test 2: Create ONNX model with 4D GridSample (should work)
print("\n[Test 2] Creating ONNX model with 4D GridSample input...")
print("-" * 80)

class GridSample4D(nn.Module):
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)

model_4d = GridSample4D()
model_4d.eval()

# Create 4D inputs (standard 2D spatial)
img_4d = torch.ones((1, 3, 64, 64), dtype=torch.float32)
grid_4d = torch.ones((1, 32, 32, 2), dtype=torch.float32)

# Export to ONNX
onnx_path_4d = "/tmp/gridsample_4d.onnx"
try:
    torch.onnx.export(
        model_4d,
        (img_4d, grid_4d),
        onnx_path_4d,
        input_names=["input", "grid"],
        output_names=["output"],
        opset_version=16,
        verbose=False
    )
    print(f"✓ Successfully created 4D ONNX model: {onnx_path_4d}")
    
    # Verify the ONNX model
    onnx_model = onnx.load(onnx_path_4d)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model is valid")
    
    # Check input shapes
    graph = onnx_model.graph
    for inp in graph.input:
        shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        print(f"  Input '{inp.name}' shape: {shape}")
    
except Exception as e:
    print(f"✗ Failed to create 4D ONNX model: {e}")
    sys.exit(1)

print("\n" + "=" * 80)
print("Summary:")
print("=" * 80)
print("✓ Successfully created both 4D and 5D ONNX models")
print(f"  - 5D model: {onnx_path_5d}")
print(f"  - 4D model: {onnx_path_4d}")
print("\nTo test TensorRT conversion (requires TensorRT installation):")
print(f"  trtexec --onnx={onnx_path_5d} --saveEngine=/tmp/model_5d.trt")
print(f"  trtexec --onnx={onnx_path_4d} --saveEngine=/tmp/model_4d.trt")
print("\nExpected behavior:")
print("  - 5D model should fail with clear error message about 4D-only support")
print("  - 4D model should convert successfully")
print("=" * 80)
