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
Example precision constraints script for fixing FP16 NaN issues.

This script demonstrates how to constrain specific layers to FP32 precision
to avoid numerical issues when running with FP16.
"""

from polygraphy.backend.trt import network_from_onnx_path
from polygraphy import func
import tensorrt as trt


@func.extend(network_from_onnx_path("model.onnx"))
def set_precision_constraints(builder, network):
    """
    Set specific layers to FP32 to avoid NaN issues.
    
    This function identifies problematic layers (exponential, division, logarithm)
    and constrains them to FP32 precision while allowing other layers to use FP16.
    
    Args:
        builder: TensorRT builder
        network: TensorRT network definition
        
    Returns:
        Tuple of (builder, network)
    """
    
    # Define layer types that commonly cause FP16 issues
    fp16_sensitive_ops = [
        "exponential",  # Exp operations can overflow in FP16
        "divide_small", # Division by small values can produce Inf
        "logarithm",    # Log operations are sensitive to input range
    ]
    
    print("\n[Precision Constraints] Analyzing network layers...")
    print(f"[Precision Constraints] Total layers: {network.num_layers}")
    
    constrained_count = 0
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # Check if this layer should be constrained to FP32
        if layer.name in fp16_sensitive_ops:
            # Set layer precision to FP32
            layer.precision = trt.DataType.FLOAT
            
            # Also set output types to FP32
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)
            
            print(f"[Precision Constraints] ✓ Constrained '{layer.name}' ({layer.type}) to FP32")
            constrained_count += 1
        else:
            print(f"[Precision Constraints]   Allowing '{layer.name}' ({layer.type}) to use FP16")
    
    print(f"\n[Precision Constraints] Summary:")
    print(f"  - Total layers: {network.num_layers}")
    print(f"  - Constrained to FP32: {constrained_count}")
    print(f"  - Allowed FP16: {network.num_layers - constrained_count}")
    print()
    
    return builder, network


# Alternative approach: Constrain by operation type
@func.extend(network_from_onnx_path("model.onnx"))
def set_precision_constraints_by_type(builder, network):
    """
    Alternative approach: Constrain layers by operation type.
    
    This function constrains all layers of certain types (Exp, Div, Log)
    to FP32 precision, regardless of their names.
    
    Args:
        builder: TensorRT builder
        network: TensorRT network definition
        
    Returns:
        Tuple of (builder, network)
    """
    
    # Define operation types that commonly cause FP16 issues
    sensitive_layer_types = [
        trt.LayerType.UNARY,  # Includes Exp, Log, etc.
        trt.LayerType.ELEMENTWISE,  # Includes Div, etc.
    ]
    
    print("\n[Precision Constraints] Analyzing network by layer type...")
    
    constrained_count = 0
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # For demonstration, we'll be selective about which operations to constrain
        should_constrain = False
        
        if layer.type == trt.LayerType.UNARY:
            # Check the specific unary operation
            # Note: In practice, you'd need to check the actual operation type
            should_constrain = True
        elif layer.type == trt.LayerType.ELEMENTWISE:
            # Check if it's a division operation
            # Note: In practice, you'd need to check the actual operation type
            should_constrain = "div" in layer.name.lower()
        
        if should_constrain:
            layer.precision = trt.DataType.FLOAT
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)
            
            print(f"[Precision Constraints] ✓ Constrained '{layer.name}' ({layer.type}) to FP32")
            constrained_count += 1
    
    print(f"\n[Precision Constraints] Constrained {constrained_count} layers to FP32")
    
    return builder, network


if __name__ == "__main__":
    print("This script is meant to be used with Polygraphy's --layer-precisions-script option.")
    print("\nExample usage:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --precision-constraints obey \\")
    print("      --layer-precisions-script precision_constraints.py \\")
    print("      --onnxrt --validate")
