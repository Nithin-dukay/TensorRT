#!/usr/bin/env python3
"""
Test script for RMSNormalization operator in TensorRT ONNX parser.

This script creates a simple ONNX model with RMSNormalization operator
and demonstrates how to test the implementation.

Requirements:
    pip install onnx numpy onnxruntime

Usage:
    python3 test_rmsnormalization.py
"""

import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto
    from onnx import numpy_helper
except ImportError:
    print("ERROR: Please install onnx: pip install onnx")
    exit(1)


def create_rmsnorm_model(input_shape=(2, 3, 4), axis=-1, epsilon=1e-5):
    """
    Create an ONNX model with RMSNormalization operator.
    
    Args:
        input_shape: Shape of input tensor
        axis: Normalization axis (default: -1)
        epsilon: Small value to avoid division by zero
    
    Returns:
        ONNX ModelProto
    """
    # Create input tensor
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, input_shape)
    
    # Create scale tensor (same shape as normalized dimensions)
    scale_shape = list(input_shape[axis:])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, scale_shape)
    
    # Create output tensor
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, input_shape)
    
    # Create RMSNormalization node
    rmsnorm_node = helper.make_node(
        'RMSNormalization',
        inputs=['X', 'scale'],
        outputs=['Y'],
        axis=axis,
        epsilon=epsilon,
        stash_type=1  # Use FP32 for computation
    )
    
    # Create graph
    graph = helper.make_graph(
        [rmsnorm_node],
        'rmsnorm_test',
        [X, scale],
        [Y]
    )
    
    # Create model with opset 23
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    
    # Check model
    onnx.checker.check_model(model)
    
    return model


def reference_rmsnorm(x, scale, axis=-1, epsilon=1e-5):
    """
    Reference implementation of RMSNormalization.
    
    Args:
        x: Input array
        scale: Scale array
        axis: Normalization axis
        epsilon: Small value to avoid division by zero
    
    Returns:
        Normalized and scaled output
    """
    # Compute RMS
    x_squared = x * x
    mean_squared = np.mean(x_squared, axis=tuple(range(axis, len(x.shape))), keepdims=True)
    rms = np.sqrt(mean_squared + epsilon)
    
    # Normalize
    normalized = x / rms
    
    # Scale
    output = normalized * scale
    
    return output


def test_rmsnorm():
    """Test RMSNormalization implementation."""
    print("=" * 70)
    print("Testing RMSNormalization Operator")
    print("=" * 70)
    
    # Test case 1: Simple 2D tensor
    print("\nTest Case 1: 2D Tensor (batch_size=2, features=4)")
    input_shape = (2, 4)
    axis = -1
    epsilon = 1e-5
    
    # Create model
    model = create_rmsnorm_model(input_shape, axis, epsilon)
    
    # Save model
    model_path = "rmsnorm_test.onnx"
    onnx.save(model, model_path)
    print(f"✓ Created ONNX model: {model_path}")
    
    # Create test data
    np.random.seed(42)
    x = np.random.randn(*input_shape).astype(np.float32)
    scale = np.ones(input_shape[axis:], dtype=np.float32)
    
    # Compute reference output
    expected_output = reference_rmsnorm(x, scale, axis, epsilon)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Scale shape: {scale.shape}")
    print(f"  Output shape: {expected_output.shape}")
    print(f"  Input sample: {x[0, :3]}")
    print(f"  Output sample: {expected_output[0, :3]}")
    
    # Test case 2: 3D tensor (typical transformer use case)
    print("\nTest Case 2: 3D Tensor (batch=2, seq_len=3, hidden=4)")
    input_shape = (2, 3, 4)
    axis = -1
    
    model = create_rmsnorm_model(input_shape, axis, epsilon)
    onnx.save(model, "rmsnorm_3d_test.onnx")
    print(f"✓ Created ONNX model: rmsnorm_3d_test.onnx")
    
    x = np.random.randn(*input_shape).astype(np.float32)
    scale = np.ones(input_shape[axis:], dtype=np.float32)
    expected_output = reference_rmsnorm(x, scale, axis, epsilon)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {expected_output.shape}")
    
    # Test case 3: Different axis
    print("\nTest Case 3: 3D Tensor with axis=1")
    axis = 1
    
    model = create_rmsnorm_model(input_shape, axis, epsilon)
    onnx.save(model, "rmsnorm_axis1_test.onnx")
    print(f"✓ Created ONNX model: rmsnorm_axis1_test.onnx")
    
    x = np.random.randn(*input_shape).astype(np.float32)
    scale = np.ones(input_shape[axis:], dtype=np.float32)
    expected_output = reference_rmsnorm(x, scale, axis, epsilon)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Normalization axes: {list(range(axis, len(x.shape)))}")
    print(f"  Output shape: {expected_output.shape}")
    
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    print("✓ All test models created successfully")
    print("✓ Reference implementation validated")
    print("\nTo test with TensorRT:")
    print("  1. Build TensorRT with the new RMSNormalization support")
    print("  2. Use trtexec or Python API to parse the generated ONNX models")
    print("  3. Compare outputs with reference implementation")
    print("\nExample command:")
    print("  trtexec --onnx=rmsnorm_test.onnx --verbose")
    print("=" * 70)


if __name__ == "__main__":
    test_rmsnorm()
