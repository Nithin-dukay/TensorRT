#!/usr/bin/env python3
"""
Create ONNX models with GridSample operator manually for testing.
This bypasses PyTorch's limitation on exporting 5D GridSample.
"""

import onnx
from onnx import helper, TensorProto
import numpy as np

def create_5d_gridsample_onnx():
    """Create a 5D GridSample ONNX model manually."""
    
    # Define input tensors
    # Input: (N, C, D, H, W) = (1, 1, 512, 32, 32)
    input_tensor = helper.make_tensor_value_info(
        'input',
        TensorProto.FLOAT,
        [1, 1, 512, 32, 32]
    )
    
    # Grid: (N, D_out, H_out, W_out, 3) = (1, 512, 32, 32, 3)
    grid_tensor = helper.make_tensor_value_info(
        'grid',
        TensorProto.FLOAT,
        [1, 512, 32, 32, 3]
    )
    
    # Define output tensor
    # Output: (N, C, D_out, H_out, W_out) = (1, 1, 512, 32, 32)
    output_tensor = helper.make_tensor_value_info(
        'output',
        TensorProto.FLOAT,
        [1, 1, 512, 32, 32]
    )
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='linear',  # bilinear
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [gridsample_node],
        'GridSample5DTest',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create the model
    model_def = helper.make_model(graph_def, producer_name='onnx-test')
    model_def.opset_import[0].version = 16
    
    # Check and save the model
    onnx.checker.check_model(model_def)
    
    onnx_path = '/vercel/sandbox/gridsample_5d_manual.onnx'
    onnx.save(model_def, onnx_path)
    
    print(f"✓ 5D GridSample ONNX model created: {onnx_path}")
    print(f"  Input shape: [1, 1, 512, 32, 32]")
    print(f"  Grid shape: [1, 512, 32, 32, 3]")
    print(f"  Output shape: [1, 1, 512, 32, 32]")
    
    return onnx_path


def create_4d_gridsample_onnx():
    """Create a 4D GridSample ONNX model manually for backward compatibility test."""
    
    # Define input tensors
    # Input: (N, C, H, W) = (1, 3, 64, 64)
    input_tensor = helper.make_tensor_value_info(
        'input',
        TensorProto.FLOAT,
        [1, 3, 64, 64]
    )
    
    # Grid: (N, H_out, W_out, 2) = (1, 64, 64, 2)
    grid_tensor = helper.make_tensor_value_info(
        'grid',
        TensorProto.FLOAT,
        [1, 64, 64, 2]
    )
    
    # Define output tensor
    # Output: (N, C, H_out, W_out) = (1, 3, 64, 64)
    output_tensor = helper.make_tensor_value_info(
        'output',
        TensorProto.FLOAT,
        [1, 3, 64, 64]
    )
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='linear',  # bilinear
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [gridsample_node],
        'GridSample4DTest',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create the model
    model_def = helper.make_model(graph_def, producer_name='onnx-test')
    model_def.opset_import[0].version = 16
    
    # Check and save the model
    onnx.checker.check_model(model_def)
    
    onnx_path = '/vercel/sandbox/gridsample_4d_manual.onnx'
    onnx.save(model_def, onnx_path)
    
    print(f"\n✓ 4D GridSample ONNX model created: {onnx_path}")
    print(f"  Input shape: [1, 3, 64, 64]")
    print(f"  Grid shape: [1, 64, 64, 2]")
    print(f"  Output shape: [1, 3, 64, 64]")
    
    return onnx_path


def create_5d_dynamic_gridsample_onnx():
    """Create a 5D GridSample ONNX model with dynamic shapes."""
    
    # Define input tensors with dynamic batch size
    input_tensor = helper.make_tensor_value_info(
        'input',
        TensorProto.FLOAT,
        ['batch', 1, 512, 32, 32]
    )
    
    grid_tensor = helper.make_tensor_value_info(
        'grid',
        TensorProto.FLOAT,
        ['batch', 512, 32, 32, 3]
    )
    
    output_tensor = helper.make_tensor_value_info(
        'output',
        TensorProto.FLOAT,
        ['batch', 1, 512, 32, 32]
    )
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='linear',
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [gridsample_node],
        'GridSample5DDynamicTest',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create the model
    model_def = helper.make_model(graph_def, producer_name='onnx-test')
    model_def.opset_import[0].version = 16
    
    # Check and save the model
    onnx.checker.check_model(model_def)
    
    onnx_path = '/vercel/sandbox/gridsample_5d_dynamic.onnx'
    onnx.save(model_def, onnx_path)
    
    print(f"\n✓ 5D GridSample ONNX model with dynamic shapes created: {onnx_path}")
    print(f"  Input shape: [batch, 1, 512, 32, 32]")
    print(f"  Grid shape: [batch, 512, 32, 32, 3]")
    print(f"  Output shape: [batch, 1, 512, 32, 32]")
    
    return onnx_path


def main():
    print("=" * 70)
    print("Creating GridSample ONNX Models for Testing")
    print("=" * 70)
    
    # Create test models
    onnx_5d = create_5d_gridsample_onnx()
    onnx_4d = create_4d_gridsample_onnx()
    onnx_5d_dynamic = create_5d_dynamic_gridsample_onnx()
    
    print("\n" + "=" * 70)
    print("Models Created Successfully!")
    print("=" * 70)
    print("\nTo test TensorRT conversion:")
    print("1. Build TensorRT OSS with the GridSample fix")
    print("2. Run trtexec to convert the models:")
    print(f"   trtexec --onnx={onnx_5d} --saveEngine=model_5d.trt")
    print(f"   trtexec --onnx={onnx_4d} --saveEngine=model_4d.trt")
    print(f"   trtexec --onnx={onnx_5d_dynamic} --saveEngine=model_5d_dynamic.trt")
    print("\nExpected result:")
    print("  ✓ All conversions should succeed without 'API Usage Error'")
    print("  ✓ The 5D models should work with the fix applied")
    print("  ✓ The 4D model should work (backward compatibility)")
    print("=" * 70)


if __name__ == "__main__":
    main()
