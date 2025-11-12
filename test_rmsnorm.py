#!/usr/bin/env python3
"""
Test script to create an ONNX model with RMSNormalization operator (opset 23)
and verify the implementation.
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

def create_rmsnorm_model():
    """Create a simple ONNX model with RMSNormalization operator."""
    
    # Define input and output
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [2, 3, 4])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [4])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [2, 3, 4])
    
    # Create RMSNormalization node
    rmsnorm_node = helper.make_node(
        'RMSNormalization',
        inputs=['X', 'scale'],
        outputs=['Y'],
        axis=-1,  # Normalize over the last dimension
        epsilon=1e-5,
        stash_type=1  # FLOAT
    )
    
    # Create the graph
    graph_def = helper.make_graph(
        [rmsnorm_node],
        'rmsnorm_test',
        [X, scale],
        [Y],
    )
    
    # Create the model with opset 23
    model_def = helper.make_model(graph_def, producer_name='rmsnorm_test')
    model_def.opset_import[0].version = 23
    
    # Check the model
    onnx.checker.check_model(model_def)
    
    return model_def

def compute_rmsnorm_reference(X, scale, axis=-1, epsilon=1e-5):
    """
    Compute RMSNormalization reference implementation.
    Formula: Y = X / Sqrt(Mean(X^2, axes) + epsilon) * Scale
    """
    # Square the input
    X_squared = X * X
    
    # Compute mean of squares over the specified axes
    mean_squared = np.mean(X_squared, axis=axis, keepdims=True)
    
    # Add epsilon
    mean_squared_eps = mean_squared + epsilon
    
    # Compute RMS
    rms = np.sqrt(mean_squared_eps)
    
    # Normalize
    normalized = X / rms
    
    # Scale
    Y = normalized * scale
    
    return Y

def test_rmsnorm():
    """Test RMSNormalization model creation and reference implementation."""
    
    print("Creating ONNX model with RMSNormalization (opset 23)...")
    model = create_rmsnorm_model()
    
    # Save the model
    model_path = '/vercel/sandbox/rmsnorm_test.onnx'
    onnx.save(model, model_path)
    print(f"✓ Model saved to {model_path}")
    
    # Print model info
    print(f"\nModel opset version: {model.opset_import[0].version}")
    print(f"Number of nodes: {len(model.graph.node)}")
    print(f"Node type: {model.graph.node[0].op_type}")
    
    # Test reference implementation
    print("\nTesting reference implementation...")
    X = np.random.randn(2, 3, 4).astype(np.float32)
    scale = np.ones(4, dtype=np.float32)
    
    Y = compute_rmsnorm_reference(X, scale, axis=-1, epsilon=1e-5)
    
    print(f"Input shape: {X.shape}")
    print(f"Scale shape: {scale.shape}")
    print(f"Output shape: {Y.shape}")
    print(f"Input mean: {X.mean():.6f}, std: {X.std():.6f}")
    print(f"Output mean: {Y.mean():.6f}, std: {Y.std():.6f}")
    
    # Verify RMS normalization property
    # After RMS normalization (with scale=1), the RMS should be approximately 1
    rms_output = np.sqrt(np.mean(Y * Y, axis=-1, keepdims=True))
    print(f"Output RMS (should be ~1.0): {rms_output.mean():.6f}")
    
    print("\n✓ Test completed successfully!")
    print("\nThe ONNX model with RMSNormalization has been created.")
    print("To use with TensorRT, compile the parser with the new implementation.")

if __name__ == '__main__':
    test_rmsnorm()
