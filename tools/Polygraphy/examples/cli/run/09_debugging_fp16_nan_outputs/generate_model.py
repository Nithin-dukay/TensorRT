#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Generates a simple ONNX model that demonstrates FP16 numerical issues.
This model includes operations that can produce NaN values when run in FP16.
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def create_fp16_sensitive_model():
    """
    Creates an ONNX model with operations sensitive to FP16 precision.
    
    The model performs:
    1. Large multiplication (can cause overflow in FP16)
    2. Exponential operation (sensitive to input range)
    3. Division (can produce Inf/NaN)
    4. Logarithm (requires positive inputs)
    
    Returns:
        onnx.ModelProto: The generated ONNX model
    """
    
    # Input
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    
    # Constants
    large_multiplier = numpy_helper.from_array(
        np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float32).reshape(1, 4),
        name="large_multiplier"
    )
    
    small_divisor = numpy_helper.from_array(
        np.array([0.0001, 0.0002, 0.0003, 0.0004], dtype=np.float32).reshape(1, 4),
        name="small_divisor"
    )
    
    epsilon = numpy_helper.from_array(
        np.array([1e-7], dtype=np.float32),
        name="epsilon"
    )
    
    # Nodes
    nodes = []
    
    # Step 1: Multiply by large value (can overflow in FP16)
    nodes.append(
        helper.make_node(
            "Mul",
            inputs=["input", "large_multiplier"],
            outputs=["multiplied"],
            name="multiply_large"
        )
    )
    
    # Step 2: Apply exponential (very sensitive to input range in FP16)
    nodes.append(
        helper.make_node(
            "Exp",
            inputs=["multiplied"],
            outputs=["exp_result"],
            name="exponential"
        )
    )
    
    # Step 3: Divide by small value (can produce Inf in FP16)
    nodes.append(
        helper.make_node(
            "Div",
            inputs=["exp_result", "small_divisor"],
            outputs=["divided"],
            name="divide_small"
        )
    )
    
    # Step 4: Add epsilon and take log (log of Inf = Inf, log of NaN = NaN)
    nodes.append(
        helper.make_node(
            "Add",
            inputs=["divided", "epsilon"],
            outputs=["added_epsilon"],
            name="add_epsilon"
        )
    )
    
    nodes.append(
        helper.make_node(
            "Log",
            inputs=["added_epsilon"],
            outputs=["output"],
            name="logarithm"
        )
    )
    
    # Output
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        "fp16_sensitive_model",
        [input_tensor],
        [output_tensor],
        initializer=[large_multiplier, small_divisor, epsilon]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name="polygraphy_example")
    model.opset_import[0].version = 13
    
    # Check model
    onnx.checker.check_model(model)
    
    return model


def main():
    """Generate and save the model."""
    model = create_fp16_sensitive_model()
    
    output_path = "model.onnx"
    onnx.save(model, output_path)
    print(f"Model saved to {output_path}")
    
    # Print model info
    print("\nModel structure:")
    print(f"  Input: {model.graph.input[0].name}, shape: [1, 4]")
    print(f"  Output: {model.graph.output[0].name}, shape: [1, 4]")
    print(f"  Number of nodes: {len(model.graph.node)}")
    print("\nNodes:")
    for node in model.graph.node:
        print(f"    {node.name}: {node.op_type}")
    
    print("\nNote: This model is designed to demonstrate FP16 numerical issues.")
    print("      It will likely produce NaN values when run with FP16 precision.")


if __name__ == "__main__":
    main()
