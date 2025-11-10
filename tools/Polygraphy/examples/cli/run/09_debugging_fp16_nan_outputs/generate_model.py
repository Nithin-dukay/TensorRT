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
Generate a simple ONNX model that demonstrates FP16 NaN issues.

This model intentionally includes operations that can produce NaN values
when run in FP16 precision, such as exponential operations with large inputs.
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def create_model_with_fp16_issues():
    """
    Create an ONNX model that may produce NaN in FP16.
    
    The model includes:
    1. A scale operation that produces large values
    2. An exponential operation that can overflow in FP16
    3. A softmax operation that can produce NaN with large logits
    """
    
    # Input tensor
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10])
    
    # Output tensor
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10])
    
    # Intermediate tensors
    scaled = helper.make_tensor_value_info('scaled', TensorProto.FLOAT, [1, 10])
    exp_out = helper.make_tensor_value_info('exp_out', TensorProto.FLOAT, [1, 10])
    
    # Create a constant scale factor (large value to trigger overflow in FP16)
    # FP16 max is ~65,504, so scaling by 100 can easily cause overflow
    scale_value = np.array([100.0], dtype=np.float32)
    scale_tensor = numpy_helper.from_array(scale_value, name='scale')
    
    # Create nodes
    nodes = [
        # Scale the input by a large factor
        helper.make_node(
            'Mul',
            inputs=['input', 'scale'],
            outputs=['scaled'],
            name='Scale'
        ),
        # Apply exponential (this can overflow in FP16)
        helper.make_node(
            'Exp',
            inputs=['scaled'],
            outputs=['exp_out'],
            name='Exponential'
        ),
        # Apply softmax (can produce NaN with large inputs)
        helper.make_node(
            'Softmax',
            inputs=['exp_out'],
            outputs=['output'],
            axis=1,
            name='Softmax'
        ),
    ]
    
    # Create the graph
    graph = helper.make_graph(
        nodes,
        'fp16_nan_example',
        [input_tensor],
        [output_tensor],
        initializer=[scale_tensor]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='polygraphy_example')
    model.opset_import[0].version = 13
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


def create_simple_model():
    """
    Create a simpler ONNX model for basic testing.
    
    This model is less likely to produce NaN but can still be used
    to demonstrate the debugging workflow.
    """
    
    # Input tensor
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Output tensor
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Create weight tensors for convolution
    weight_shape = [16, 3, 3, 3]
    weight_data = np.random.randn(*weight_shape).astype(np.float32) * 0.1
    weight_tensor = numpy_helper.from_array(weight_data, name='conv_weight')
    
    # Create nodes
    nodes = [
        # Convolution
        helper.make_node(
            'Conv',
            inputs=['input', 'conv_weight'],
            outputs=['conv_out'],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            name='Conv'
        ),
        # ReLU
        helper.make_node(
            'Relu',
            inputs=['conv_out'],
            outputs=['relu_out'],
            name='ReLU'
        ),
        # Another convolution to get back to original shape
        helper.make_node(
            'Conv',
            inputs=['relu_out', 'conv_weight2'],
            outputs=['output'],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            name='Conv2'
        ),
    ]
    
    # Second weight tensor
    weight_shape2 = [3, 16, 3, 3]
    weight_data2 = np.random.randn(*weight_shape2).astype(np.float32) * 0.1
    weight_tensor2 = numpy_helper.from_array(weight_data2, name='conv_weight2')
    
    # Create the graph
    graph = helper.make_graph(
        nodes,
        'simple_model',
        [input_tensor],
        [output_tensor],
        initializer=[weight_tensor, weight_tensor2]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='polygraphy_example')
    model.opset_import[0].version = 13
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate example ONNX models for FP16 NaN debugging')
    parser.add_argument('--output', '-o', default='model.onnx',
                        help='Output ONNX model path (default: model.onnx)')
    parser.add_argument('--type', choices=['nan', 'simple'], default='nan',
                        help='Type of model to generate (default: nan)')
    
    args = parser.parse_args()
    
    if args.type == 'nan':
        print("Generating model with potential FP16 NaN issues...")
        model = create_model_with_fp16_issues()
    else:
        print("Generating simple model...")
        model = create_simple_model()
    
    onnx.save(model, args.output)
    print(f"Model saved to: {args.output}")
    
    # Print model info
    print(f"\nModel info:")
    print(f"  Inputs: {[inp.name for inp in model.graph.input]}")
    print(f"  Outputs: {[out.name for out in model.graph.output]}")
    print(f"  Nodes: {len(model.graph.node)}")
