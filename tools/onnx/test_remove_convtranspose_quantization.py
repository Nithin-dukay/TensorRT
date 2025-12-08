#!/usr/bin/env python3
"""
Test script for remove_convtranspose_quantization.py

This script creates a simple ONNX model with quantized ConvTranspose
to test the fixer utility.
"""

import sys
import os

try:
    import onnx
    from onnx import helper, TensorProto
    import numpy as np
except ImportError:
    print("Error: This script requires the 'onnx' package.")
    print("Install it with: pip install onnx numpy")
    sys.exit(1)


def create_test_model_with_quantized_convtranspose(output_path: str):
    """
    Create a simple ONNX model with a quantized ConvTranspose pattern.
    
    Graph structure:
    Input -> QuantizeLinear -> DequantizeLinear -> ConvTranspose -> Output
                                                         ^
                                                         |
    Weight -> QuantizeLinear ----------------------------|
    """
    
    # Define input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 64, 32, 32])
    
    # Define output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 32, 64, 64])
    
    # Create weight tensor (64, 32, 3, 3) for ConvTranspose
    weight_data = np.random.randn(64, 32, 3, 3).astype(np.float32)
    weight_tensor = helper.make_tensor(
        name='conv_weight',
        data_type=TensorProto.FLOAT,
        dims=weight_data.shape,
        vals=weight_data.flatten().tolist()
    )
    
    # Create scale tensors for quantization
    input_scale = helper.make_tensor('input_scale', TensorProto.FLOAT, [], [0.1])
    weight_scale = helper.make_tensor('weight_scale', TensorProto.FLOAT, [], [0.05])
    
    # Create zero-point tensors
    input_zero_point = helper.make_tensor('input_zp', TensorProto.INT8, [], [0])
    weight_zero_point = helper.make_tensor('weight_zp', TensorProto.INT8, [], [0])
    
    # Create nodes
    nodes = [
        # Input quantization path
        helper.make_node(
            'QuantizeLinear',
            inputs=['input', 'input_scale', 'input_zp'],
            outputs=['input_quant'],
            name='input_quantize'
        ),
        helper.make_node(
            'DequantizeLinear',
            inputs=['input_quant', 'input_scale', 'input_zp'],
            outputs=['input_dequant'],
            name='input_dequantize'
        ),
        
        # Weight quantization (problematic pattern)
        helper.make_node(
            'QuantizeLinear',
            inputs=['conv_weight', 'weight_scale', 'weight_zp'],
            outputs=['weight_quant'],
            name='weight_quantize'
        ),
        
        # ConvTranspose with quantized weight (this will cause TensorRT to fail)
        helper.make_node(
            'ConvTranspose',
            inputs=['input_dequant', 'weight_quant'],
            outputs=['output'],
            name='conv_transpose',
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            output_padding=[0, 0]
        )
    ]
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        'test_quantized_convtranspose',
        [input_tensor],
        [output_tensor],
        initializer=[weight_tensor, input_scale, weight_scale, input_zero_point, weight_zero_point]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='test_script')
    model.opset_import[0].version = 13
    
    # Check and save
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    
    print(f"✓ Created test model with quantized ConvTranspose: {output_path}")
    print(f"  - Contains 1 ConvTranspose node")
    print(f"  - Contains 2 QuantizeLinear nodes (1 problematic)")
    print(f"  - This model will fail to build with TensorRT 10.8.0")


def create_test_model_without_quantization(output_path: str):
    """
    Create a simple ONNX model with ConvTranspose but no quantization.
    This should pass through the fixer without changes.
    """
    
    # Define input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 64, 32, 32])
    
    # Define output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 32, 64, 64])
    
    # Create weight tensor
    weight_data = np.random.randn(64, 32, 3, 3).astype(np.float32)
    weight_tensor = helper.make_tensor(
        name='conv_weight',
        data_type=TensorProto.FLOAT,
        dims=weight_data.shape,
        vals=weight_data.flatten().tolist()
    )
    
    # Create node
    nodes = [
        helper.make_node(
            'ConvTranspose',
            inputs=['input', 'conv_weight'],
            outputs=['output'],
            name='conv_transpose',
            strides=[2, 2],
            pads=[1, 1, 1, 1]
        )
    ]
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        'test_normal_convtranspose',
        [input_tensor],
        [output_tensor],
        initializer=[weight_tensor]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='test_script')
    model.opset_import[0].version = 13
    
    # Check and save
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    
    print(f"✓ Created test model without quantization: {output_path}")
    print(f"  - Contains 1 ConvTranspose node")
    print(f"  - Contains 0 QuantizeLinear nodes")
    print(f"  - This model should work fine with TensorRT")


def main():
    print("="*70)
    print("Test Model Generator for ConvTranspose Quantization Fixer")
    print("="*70)
    print()
    
    # Create test models
    test_dir = "/tmp/tensorrt_test_models"
    os.makedirs(test_dir, exist_ok=True)
    
    problematic_model = os.path.join(test_dir, "model_with_quantized_convtranspose.onnx")
    normal_model = os.path.join(test_dir, "model_without_quantization.onnx")
    
    create_test_model_with_quantized_convtranspose(problematic_model)
    print()
    create_test_model_without_quantization(normal_model)
    
    print()
    print("="*70)
    print("Test Models Created Successfully")
    print("="*70)
    print()
    print("To test the fixer utility, run:")
    print()
    print(f"1. Test with problematic model:")
    print(f"   python remove_convtranspose_quantization.py \\")
    print(f"       --input {problematic_model} \\")
    print(f"       --output {test_dir}/fixed_model.onnx \\")
    print(f"       --verbose")
    print()
    print(f"2. Test with normal model (should report no changes):")
    print(f"   python remove_convtranspose_quantization.py \\")
    print(f"       --input {normal_model} \\")
    print(f"       --check-only \\")
    print(f"       --verbose")
    print()
    print("="*70)


if __name__ == "__main__":
    main()
