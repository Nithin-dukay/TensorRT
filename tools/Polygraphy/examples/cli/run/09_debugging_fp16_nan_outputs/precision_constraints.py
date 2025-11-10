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
Example precision constraints script for debugging FP16 NaN issues.

This script demonstrates how to constrain specific layers to run in FP32
while keeping the rest of the network in FP16.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --trt-config-script precision_constraints.py \
        --data-loader-script loader.py \
        --validate
"""

from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt


@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    """
    Set precision constraints for specific layers.
    
    This function will be called by Polygraphy to configure the TensorRT builder.
    
    Args:
        config: TensorRT builder configuration
        network: TensorRT network definition
        
    Returns:
        config: Modified builder configuration
    """
    
    # ============================================================================
    # Method 1: Constrain specific layers by name
    # ============================================================================
    
    # List of layer names that should run in FP32
    # Replace these with the actual names of problematic layers from your model
    fp32_layers = [
        # Example layer names - replace with your actual layer names
        # "Conv_0",
        # "Softmax_10",
        # "Exp_25",
    ]
    
    if fp32_layers:
        print("\n=== Constraining specific layers to FP32 ===")
        for layer_idx in range(network.num_layers):
            layer = network.get_layer(layer_idx)
            if layer.name in fp32_layers:
                layer.precision = trt.DataType.FLOAT
                # Also constrain output types
                for output_idx in range(layer.num_outputs):
                    layer.set_output_type(output_idx, trt.DataType.FLOAT)
                print(f"  ✓ Constrained layer '{layer.name}' to FP32")
    
    # ============================================================================
    # Method 2: Constrain layers by type
    # ============================================================================
    
    # Uncomment to constrain all layers of specific types to FP32
    # Common problematic layer types in FP16:
    
    # fp32_layer_types = [
    #     trt.LayerType.SOFTMAX,      # Softmax can overflow with large logits
    #     trt.LayerType.UNARY,        # Exp, Log, etc. can produce NaN
    #     # trt.LayerType.REDUCE,     # Reductions can accumulate errors
    #     # trt.LayerType.ELEMENTWISE, # Division operations
    # ]
    
    # print("\n=== Constraining layer types to FP32 ===")
    # for layer_idx in range(network.num_layers):
    #     layer = network.get_layer(layer_idx)
    #     if layer.type in fp32_layer_types:
    #         layer.precision = trt.DataType.FLOAT
    #         for output_idx in range(layer.num_outputs):
    #             layer.set_output_type(output_idx, trt.DataType.FLOAT)
    #         print(f"  ✓ Constrained {layer.type} layer '{layer.name}' to FP32")
    
    # ============================================================================
    # Method 3: Constrain layers with specific operations (for UNARY layers)
    # ============================================================================
    
    # Uncomment to constrain specific unary operations to FP32
    
    # problematic_unary_ops = [
    #     trt.UnaryOperation.EXP,
    #     trt.UnaryOperation.LOG,
    #     trt.UnaryOperation.SQRT,
    # ]
    
    # print("\n=== Constraining specific unary operations to FP32 ===")
    # for layer_idx in range(network.num_layers):
    #     layer = network.get_layer(layer_idx)
    #     if layer.type == trt.LayerType.UNARY:
    #         # Check if this is one of the problematic operations
    #         # Note: layer.op is only available for UNARY layers
    #         if hasattr(layer, 'op') and layer.op in problematic_unary_ops:
    #             layer.precision = trt.DataType.FLOAT
    #             for output_idx in range(layer.num_outputs):
    #                 layer.set_output_type(output_idx, trt.DataType.FLOAT)
    #             print(f"  ✓ Constrained {layer.op} layer '{layer.name}' to FP32")
    
    # ============================================================================
    # Method 4: Constrain layers based on output tensor names
    # ============================================================================
    
    # Uncomment to constrain layers that produce specific output tensors
    
    # fp32_output_tensors = [
    #     # "logits",
    #     # "attention_scores",
    # ]
    
    # print("\n=== Constraining layers with specific output tensors to FP32 ===")
    # for layer_idx in range(network.num_layers):
    #     layer = network.get_layer(layer_idx)
    #     for output_idx in range(layer.num_outputs):
    #         output_tensor = layer.get_output(output_idx)
    #         if output_tensor and output_tensor.name in fp32_output_tensors:
    #             layer.precision = trt.DataType.FLOAT
    #             layer.set_output_type(output_idx, trt.DataType.FLOAT)
    #             print(f"  ✓ Constrained layer '{layer.name}' (output: {output_tensor.name}) to FP32")
    
    # ============================================================================
    # Additional configuration options
    # ============================================================================
    
    # You can also set other builder configuration options here
    # For example:
    
    # Increase workspace size if needed
    # config.max_workspace_size = 4 * (1 << 30)  # 4 GB
    
    # Enable strict type constraints (recommended when using precision constraints)
    # config.set_flag(trt.BuilderFlag.STRICT_TYPES)
    
    print("\n=== Precision constraints applied ===\n")
    
    return config


# ============================================================================
# Helper function to inspect network layers (optional)
# ============================================================================

def inspect_network_layers(network):
    """
    Print information about all layers in the network.
    Useful for identifying layer names and types.
    
    Usage: Call this function before setting constraints to see available layers.
    """
    print("\n=== Network Layer Information ===")
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        print(f"Layer {layer_idx}: {layer.name}")
        print(f"  Type: {layer.type}")
        print(f"  Inputs: {[layer.get_input(i).name for i in range(layer.num_inputs)]}")
        print(f"  Outputs: {[layer.get_output(i).name for i in range(layer.num_outputs)]}")
        if layer.type == trt.LayerType.UNARY and hasattr(layer, 'op'):
            print(f"  Operation: {layer.op}")
        print()


# Uncomment to inspect layers when the script is loaded
# This can be helpful for debugging
# @func.extend(CreateConfig())
# def inspect_before_constraints(config, network):
#     inspect_network_layers(network)
#     return config
