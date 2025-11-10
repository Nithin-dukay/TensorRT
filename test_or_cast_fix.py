#!/usr/bin/env python3
"""
Test script for GitHub Issue #4511: Or operator with Cast and boolean constants

This script creates a simple ONNX model with Or and Cast operators to test the fix.
The model structure is:
  Input (float) -> Cast (to bool) -> Or (with boolean constant) -> Cast (to float) -> Output

Usage:
  python test_or_cast_fix.py

Requirements:
  - onnx
  - onnxruntime
  - numpy
  - tensorrt (with the fix applied)
"""

import numpy as np
import onnx
from onnx import helper, TensorProto
import sys

def create_test_model():
    """Create a simple ONNX model with Or and Cast operators."""
    
    # Create input tensor
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 1, 1])
    
    # Create output tensor
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 1, 1])
    
    # Create a boolean constant tensor (all True)
    const_data = np.array([[[True]]], dtype=bool)
    const_tensor = helper.make_tensor(
        name='or_constant',
        data_type=TensorProto.BOOL,
        dims=[1, 1, 1],
        vals=const_data.flatten().tolist()
    )
    
    # Create nodes
    # 1. Cast input from float to bool
    cast_to_bool = helper.make_node(
        'Cast',
        inputs=['input'],
        outputs=['input_bool'],
        to=TensorProto.BOOL
    )
    
    # 2. Constant node for the boolean constant
    constant_node = helper.make_node(
        'Constant',
        inputs=[],
        outputs=['or_constant_out'],
        value=const_tensor
    )
    
    # 3. Or operation (this is where the issue occurs)
    or_node = helper.make_node(
        'Or',
        inputs=['input_bool', 'or_constant_out'],
        outputs=['or_output']
    )
    
    # 4. Cast output from bool to float
    cast_to_float = helper.make_node(
        'Cast',
        inputs=['or_output'],
        outputs=['output'],
        to=TensorProto.FLOAT
    )
    
    # Create the graph
    graph = helper.make_graph(
        [cast_to_bool, constant_node, or_node, cast_to_float],
        'or_cast_test',
        [input_tensor],
        [output_tensor]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='test_or_cast_fix')
    model.opset_import[0].version = 13
    
    return model

def test_with_onnxruntime(model):
    """Test the model with ONNXRuntime."""
    try:
        import onnxruntime as ort
        
        print("Testing with ONNXRuntime...")
        session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        
        # Create test input
        input_data = np.array([[[[0.0]], [[1.0]], [[0.5]]]], dtype=np.float32)
        
        # Run inference
        outputs = session.run(None, {'input': input_data})
        
        print("ONNXRuntime output:")
        print(outputs[0])
        print("✓ ONNXRuntime test passed")
        return True
    except Exception as e:
        print(f"✗ ONNXRuntime test failed: {e}")
        return False

def test_with_tensorrt(model):
    """Test the model with TensorRT."""
    try:
        import tensorrt as trt
        
        print("\nTesting with TensorRT...")
        
        # Create TensorRT logger and builder
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, '')
        builder = trt.Builder(logger)
        
        # Create network with explicit batch
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        
        # Parse ONNX model
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(model.SerializeToString()):
            print("Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
        
        # Build engine
        config = builder.create_builder_config()
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("✗ TensorRT test failed: Could not build engine")
            return False
        
        print("✓ TensorRT test passed: Engine built successfully")
        return True
        
    except ImportError:
        print("✗ TensorRT not available, skipping TensorRT test")
        return None
    except Exception as e:
        print(f"✗ TensorRT test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 70)
    print("Test for GitHub Issue #4511: Or operator with Cast and boolean constants")
    print("=" * 70)
    print()
    
    # Create test model
    print("Creating test ONNX model...")
    model = create_test_model()
    
    # Validate model
    try:
        onnx.checker.check_model(model)
        print("✓ ONNX model is valid")
    except Exception as e:
        print(f"✗ ONNX model validation failed: {e}")
        return 1
    
    # Save model
    model_path = '222.onnx'
    onnx.save(model, model_path)
    print(f"✓ Model saved to {model_path}")
    print()
    
    # Test with ONNXRuntime
    ort_result = test_with_onnxruntime(model)
    
    # Test with TensorRT
    trt_result = test_with_tensorrt(model)
    
    print()
    print("=" * 70)
    print("Test Summary:")
    print("=" * 70)
    print(f"ONNXRuntime: {'PASS' if ort_result else 'FAIL'}")
    if trt_result is not None:
        print(f"TensorRT:    {'PASS' if trt_result else 'FAIL'}")
    else:
        print(f"TensorRT:    SKIPPED (not available)")
    print()
    
    if trt_result is False:
        print("The fix resolves the issue by adding an identity layer after broadcasting")
        print("boolean tensors. This helps TensorRT's Myelin engine find an implementation")
        print("for the Or operation with broadcast boolean constants.")
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
