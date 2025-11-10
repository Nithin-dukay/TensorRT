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

This script demonstrates how to constrain specific layers to FP32 precision
to avoid NaN values when running TensorRT with FP16 precision.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --precision-constraints obey \
        --trt-config-script precision_constraints.py \
        --onnxrt --validate
"""

import tensorrt as trt


def set_precision_constraints(network):
    """
    Set precision constraints for specific layers to FP32.
    
    This function is called by Polygraphy when building a TensorRT engine.
    It iterates through all layers in the network and applies precision
    constraints based on layer names, types, or other criteria.
    
    Args:
        network (trt.INetworkDefinition): The TensorRT network to modify.
    """
    print(f"\n[Precision Constraints] Processing {network.num_layers} layers...")
    
    constrained_count = 0
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        should_constrain = False
        reason = ""
        
        # Strategy 1: Constrain by layer name
        # Replace "problematic_layer" with actual layer names from your model
        problematic_layer_names = [
            # "your_layer_name_here",
            # "another_problematic_layer",
        ]
        
        for name_pattern in problematic_layer_names:
            if name_pattern in layer.name:
                should_constrain = True
                reason = f"matches name pattern '{name_pattern}'"
                break
        
        # Strategy 2: Constrain by layer type
        # Uncomment the layer types that cause NaN in your model
        
        # Softmax and exponential operations (common source of overflow)
        if layer.type == trt.LayerType.SOFTMAX:
            should_constrain = True
            reason = "Softmax layer (prone to overflow)"
        
        # Normalization layers (can have numerical instability)
        if layer.type == trt.LayerType.NORMALIZATION:
            should_constrain = True
            reason = "Normalization layer"
        
        # Reduction operations (accumulation errors)
        # if layer.type == trt.LayerType.REDUCE:
        #     should_constrain = True
        #     reason = "Reduce layer (accumulation errors)"
        
        # Unary operations (exp, log, sqrt, etc.)
        # if layer.type == trt.LayerType.UNARY:
        #     should_constrain = True
        #     reason = "Unary operation"
        
        # Matrix multiplication (can overflow with large values)
        # if layer.type == trt.LayerType.MATRIX_MULTIPLY:
        #     should_constrain = True
        #     reason = "Matrix multiplication"
        
        # Strategy 3: Constrain by name patterns (e.g., all normalization layers)
        name_patterns_to_constrain = [
            "norm",      # LayerNorm, BatchNorm, etc.
            "softmax",   # Softmax operations
            # "attention", # Attention layers
            # "reduce",    # Reduction operations
        ]
        
        for pattern in name_patterns_to_constrain:
            if pattern.lower() in layer.name.lower():
                should_constrain = True
                reason = f"name contains '{pattern}'"
                break
        
        # Apply the constraint if needed
        if should_constrain:
            print(f"[Precision Constraints] Layer {layer_idx}: {layer.name} ({layer.type}) -> FP32 ({reason})")
            
            # Set layer precision to FP32
            layer.precision = trt.DataType.FLOAT
            
            # Set all output types to FP32
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)
            
            constrained_count += 1
    
    print(f"[Precision Constraints] Constrained {constrained_count} layers to FP32\n")


def set_config(config):
    """
    Optional: Configure additional TensorRT builder settings.
    
    This function can be used to set additional configuration options
    such as disabling specific tactics or setting memory limits.
    
    Args:
        config (trt.IBuilderConfig): The TensorRT builder configuration.
    """
    # Example: Set workspace size
    # config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))  # 4 GB
    
    # Example: Disable specific tactic sources (if they cause issues)
    # current_sources = config.get_tactic_sources()
    # config.set_tactic_sources(
    #     current_sources & ~(1 << int(trt.TacticSource.CUBLAS))
    # )
    
    pass


# Alternative: More aggressive constraints for severe NaN issues
def set_aggressive_precision_constraints(network):
    """
    Apply more aggressive precision constraints.
    
    This function constrains more layer types to FP32, which may be necessary
    for models with severe numerical stability issues. Use this if the standard
    constraints don't resolve the NaN issues.
    
    To use this function instead of set_precision_constraints, rename it to
    set_precision_constraints or call it from set_precision_constraints.
    """
    print(f"\n[Aggressive Precision Constraints] Processing {network.num_layers} layers...")
    
    # Layer types to constrain to FP32
    constrain_types = [
        trt.LayerType.SOFTMAX,
        trt.LayerType.NORMALIZATION,
        trt.LayerType.REDUCE,
        trt.LayerType.UNARY,
        # Add more types as needed
    ]
    
    constrained_count = 0
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        if layer.type in constrain_types:
            print(f"[Aggressive Constraints] Layer {layer_idx}: {layer.name} ({layer.type}) -> FP32")
            
            layer.precision = trt.DataType.FLOAT
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)
            
            constrained_count += 1
    
    print(f"[Aggressive Constraints] Constrained {constrained_count} layers to FP32\n")


# Example: Constrain specific layers by index
def constrain_layers_by_index(network, layer_indices):
    """
    Constrain specific layers by their index in the network.
    
    Args:
        network (trt.INetworkDefinition): The TensorRT network.
        layer_indices (list): List of layer indices to constrain to FP32.
    """
    for idx in layer_indices:
        if idx < network.num_layers:
            layer = network.get_layer(idx)
            print(f"[Index Constraint] Layer {idx}: {layer.name} -> FP32")
            
            layer.precision = trt.DataType.FLOAT
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)


if __name__ == "__main__":
    print("This script is meant to be used with Polygraphy's --trt-config-script option.")
    print("\nUsage:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --precision-constraints obey \\")
    print("      --trt-config-script precision_constraints.py \\")
    print("      --onnxrt --validate")
