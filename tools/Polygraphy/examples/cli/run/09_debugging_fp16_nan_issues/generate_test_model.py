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
Generates a simple ONNX model that produces NaN in FP16 due to overflow.

The model performs: output = exp(input * 100)
When input values are positive, this easily overflows FP16 (max ~65504).
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def create_nan_in_fp16_model():
    """
    Creates an ONNX model that will produce NaN in FP16 but works fine in FP32.
    
    The model does:
    1. Multiply input by 100 (scale up)
    2. Apply exponential function (causes overflow in FP16)
    3. Add a small value
    
    This simulates a common pattern where intermediate values exceed FP16 range.
    """
    
    # Define input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 4, 4])
    
    # Define output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 4, 4])
    
    # Create constant tensors
    scale_value = numpy_helper.from_array(np.array([100.0], dtype=np.float32), name='scale')
    add_value = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name='add_const')
    
    # Create nodes
    # Node 1: Multiply input by 100
    mul_node = helper.make_node(
        'Mul',
        inputs=['input', 'scale'],
        outputs=['scaled'],
        name='Mul_scale'
    )
    
    # Node 2: Apply exponential (this will overflow in FP16)
    exp_node = helper.make_node(
        'Exp',
        inputs=['scaled'],
        outputs=['exp_out'],
        name='Exp_overflow'
    )
    
    # Node 3: Add a constant
    add_node = helper.make_node(
        'Add',
        inputs=['exp_out', 'add_const'],
        outputs=['output'],
        name='Add_final'
    )
    
    # Create the graph
    graph = helper.make_graph(
        nodes=[mul_node, exp_node, add_node],
        name='NaN_in_FP16_Example',
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[scale_value, add_value]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='polygraphy-example')
    model.opset_import[0].version = 13
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


def create_complex_nan_model():
    """
    Creates a more complex model with multiple paths where one path causes NaN in FP16.
    
    This demonstrates a scenario where debug reduce is particularly useful.
    """
    
    # Define input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 4, 4])
    
    # Define output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 4, 4])
    
    # Create constant tensors
    scale1 = numpy_helper.from_array(np.array([2.0], dtype=np.float32), name='scale1')
    scale2 = numpy_helper.from_array(np.array([100.0], dtype=np.float32), name='scale2')
    power = numpy_helper.from_array(np.array([3.0], dtype=np.float32), name='power')
    
    # Path 1: Safe operations
    mul1_node = helper.make_node(
        'Mul',
        inputs=['input', 'scale1'],
        outputs=['path1'],
        name='Mul_safe'
    )
    
    # Path 2: Operations that overflow in FP16
    mul2_node = helper.make_node(
        'Mul',
        inputs=['input', 'scale2'],
        outputs=['scaled_large'],
        name='Mul_large'
    )
    
    pow_node = helper.make_node(
        'Pow',
        inputs=['scaled_large', 'power'],
        outputs=['path2'],
        name='Pow_overflow'
    )
    
    # Combine paths
    add_node = helper.make_node(
        'Add',
        inputs=['path1', 'path2'],
        outputs=['output'],
        name='Add_combine'
    )
    
    # Create the graph
    graph = helper.make_graph(
        nodes=[mul1_node, mul2_node, pow_node, add_node],
        name='Complex_NaN_Example',
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[scale1, scale2, power]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='polygraphy-example')
    model.opset_import[0].version = 13
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


if __name__ == '__main__':
    # Generate simple model
    simple_model = create_nan_in_fp16_model()
    onnx.save(simple_model, 'nan_in_fp16.onnx')
    print("Created nan_in_fp16.onnx")
    
    # Generate complex model
    complex_model = create_complex_nan_model()
    onnx.save(complex_model, 'complex_nan_in_fp16.onnx')
    print("Created complex_nan_in_fp16.onnx")
    
    print("\nThese models will produce NaN when run in FP16 but work correctly in FP32.")
    print("Use them to test the debugging workflow described in README.md")
