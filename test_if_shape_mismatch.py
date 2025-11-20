#!/usr/bin/env python3
"""
Test case for GitHub Issue #4603: If operator with mismatched output shapes

This script creates a minimal ONNX model that reproduces the issue where
the 'then' and 'else' branches of an If node produce outputs with different shapes.

Before the fix, this would fail with:
  "IIfConditionalOutputLayer inputs must have the same shape. Shapes are [2] and [1]."

After the fix, the shapes are automatically broadcast to be compatible.
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def create_if_subgraph_then():
    """Create the 'then' branch subgraph that outputs shape [2]"""
    # Create a constant with shape [2]
    const_node = helper.make_node(
        'Constant',
        inputs=[],
        outputs=['then_output'],
        value=numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32))
    )
    
    # Define the subgraph
    then_graph = helper.make_graph(
        [const_node],
        'then_branch',
        [],  # No inputs
        [helper.make_tensor_value_info('then_output', TensorProto.FLOAT, [2])]
    )
    return then_graph


def create_if_subgraph_else():
    """Create the 'else' branch subgraph that outputs shape [1]"""
    # Create a constant with shape [1]
    const_node = helper.make_node(
        'Constant',
        inputs=[],
        outputs=['else_output'],
        value=numpy_helper.from_array(np.array([3.0], dtype=np.float32))
    )
    
    # Define the subgraph
    else_graph = helper.make_graph(
        [const_node],
        'else_branch',
        [],  # No inputs
        [helper.make_tensor_value_info('else_output', TensorProto.FLOAT, [1])]
    )
    return else_graph


def create_test_model():
    """Create a minimal ONNX model with If node having mismatched output shapes"""
    
    # Create the condition input (scalar boolean)
    condition = helper.make_tensor_value_info('condition', TensorProto.BOOL, [])
    
    # Create the If node with mismatched output shapes
    then_graph = create_if_subgraph_then()
    else_graph = create_if_subgraph_else()
    
    if_node = helper.make_node(
        'If',
        inputs=['condition'],
        outputs=['output'],
        then_branch=then_graph,
        else_branch=else_graph
    )
    
    # Create the main graph
    # Note: The output shape is dynamic since it depends on the condition
    # After broadcasting, both branches will output shape [2]
    graph = helper.make_graph(
        [if_node],
        'if_shape_mismatch_test',
        [condition],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [2])]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='test_if_shape_mismatch')
    model.opset_import[0].version = 13  # If operator requires opset >= 11
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


def main():
    """Generate and save the test model"""
    print("Creating test ONNX model with If node (mismatched output shapes)...")
    model = create_test_model()
    
    output_path = 'test_if_shape_mismatch.onnx'
    onnx.save(model, output_path)
    print(f"✓ Model saved to: {output_path}")
    
    print("\nModel structure:")
    print(f"  - Input: condition (bool scalar)")
    print(f"  - Then branch output: shape [2]")
    print(f"  - Else branch output: shape [1]")
    print(f"  - Expected behavior: Else output [1] should be broadcast to [2]")
    print(f"  - Final output: shape [2]")
    
    print("\nTo test with TensorRT:")
    print("  1. Build TensorRT with the fix")
    print("  2. Use trtexec or Python API to convert this model")
    print("  3. Verify no shape mismatch error occurs")
    print("\nExample command:")
    print(f"  trtexec --onnx={output_path} --saveEngine=test_if.trt")


if __name__ == '__main__':
    main()
