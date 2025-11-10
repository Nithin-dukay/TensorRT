#!/usr/bin/env python3
"""
Create test ONNX models with GridSample operator for testing.
This script creates ONNX models directly without requiring PyTorch.
"""

import sys
import subprocess

# Install onnx if not available
try:
    import onnx
    from onnx import helper, TensorProto
except ImportError:
    print("Installing onnx package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-q", "onnx"])
    import onnx
    from onnx import helper, TensorProto

import numpy as np

print("=" * 80)
print("Creating Test ONNX Models with GridSample")
print("=" * 80)

# Test 1: Create 5D GridSample model
print("\n[Test 1] Creating 5D GridSample ONNX model...")
print("-" * 80)

# Define inputs for 5D case
input_5d = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 1, 512, 32, 32])
grid_5d = helper.make_tensor_value_info('grid', TensorProto.FLOAT, [1, 512, 32, 32, 3])
output_5d = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 1, 512, 32, 32])

# Create GridSample node
gridsample_node_5d = helper.make_node(
    'GridSample',
    inputs=['input', 'grid'],
    outputs=['output'],
    mode='bilinear',
    padding_mode='zeros',
    align_corners=0
)

# Create graph
graph_5d = helper.make_graph(
    [gridsample_node_5d],
    'GridSample5D',
    [input_5d, grid_5d],
    [output_5d]
)

# Create model
model_5d = helper.make_model(graph_5d, producer_name='test')
model_5d.opset_import[0].version = 16

# Save model
onnx_path_5d = '/tmp/gridsample_5d.onnx'
onnx.save(model_5d, onnx_path_5d)
print(f"✓ Created 5D GridSample model: {onnx_path_5d}")
print(f"  Input shape: [1, 1, 512, 32, 32] (5D)")
print(f"  Grid shape: [1, 512, 32, 32, 3] (5D)")

# Test 2: Create 4D GridSample model
print("\n[Test 2] Creating 4D GridSample ONNX model...")
print("-" * 80)

# Define inputs for 4D case
input_4d = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 64, 64])
grid_4d = helper.make_tensor_value_info('grid', TensorProto.FLOAT, [1, 32, 32, 2])
output_4d = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 32, 32])

# Create GridSample node
gridsample_node_4d = helper.make_node(
    'GridSample',
    inputs=['input', 'grid'],
    outputs=['output'],
    mode='bilinear',
    padding_mode='zeros',
    align_corners=0
)

# Create graph
graph_4d = helper.make_graph(
    [gridsample_node_4d],
    'GridSample4D',
    [input_4d, grid_4d],
    [output_4d]
)

# Create model
model_4d = helper.make_model(graph_4d, producer_name='test')
model_4d.opset_import[0].version = 16

# Save model
onnx_path_4d = '/tmp/gridsample_4d.onnx'
onnx.save(model_4d, onnx_path_4d)
print(f"✓ Created 4D GridSample model: {onnx_path_4d}")
print(f"  Input shape: [1, 3, 64, 64] (4D)")
print(f"  Grid shape: [1, 32, 32, 2] (4D)")

print("\n" + "=" * 80)
print("Summary:")
print("=" * 80)
print("✓ Successfully created both test ONNX models")
print(f"\n5D Model (should fail with clear error):")
print(f"  {onnx_path_5d}")
print(f"\n4D Model (should convert successfully):")
print(f"  {onnx_path_4d}")
print("\nTo test with TensorRT (requires TensorRT installation):")
print(f"  trtexec --onnx={onnx_path_5d}")
print(f"  trtexec --onnx={onnx_path_4d}")
print("=" * 80)
