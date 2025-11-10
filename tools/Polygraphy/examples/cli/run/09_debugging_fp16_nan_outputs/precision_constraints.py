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
Example script showing how to set precision constraints for specific layers
to work around FP16 NaN issues.

This script can be used with the --trt-config-script option:
    polygraphy run model.onnx --trt --fp16 \
        --trt-config-script precision_constraints.py
"""

from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt


# Approach 1: Constrain specific layers by name
@func.extend(CreateConfig())
def constrain_by_name(config, network):
    """
    Force specific layers to run in FP32 by name.
    
    This is useful when you've identified specific problematic layers
    using debug reduce or layer-wise comparison.
    """
    # List of layer names that should run in FP32
    # Replace these with your actual problematic layer names
    fp32_layers = [
        "problematic_layer_1",
        "problematic_layer_2",
        # Add more layer names as needed
    ]
    
    constrained_count = 0
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.name in fp32_layers:
            # Force this layer to run in FP32
            layer.precision = trt.DataType.FLOAT
            # Also set output types to FP32
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"[Precision Constraints] Constraining layer '{layer.name}' to FP32")
            constrained_count += 1
    
    print(f"[Precision Constraints] Constrained {constrained_count} layer(s) to FP32")
    return config


# Approach 2: Constrain specific layer types
@func.extend(CreateConfig())
def constrain_by_type(config, network):
    """
    Force specific layer types to run in FP32.
    
    This is useful when certain operation types consistently cause NaN issues.
    Common problematic types include SOFTMAX, REDUCE, and normalization layers.
    """
    # Layer types that should run in FP32
    fp32_layer_types = [
        trt.LayerType.SOFTMAX,      # Softmax often causes overflow in FP16
        trt.LayerType.REDUCE,       # Reduction operations can accumulate errors
        # Uncomment additional types as needed:
        # trt.LayerType.UNARY,      # For exp, log, etc.
        # trt.LayerType.ELEMENTWISE, # For division operations
    ]
    
    constrained_count = 0
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.type in fp32_layer_types:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"[Precision Constraints] Constraining layer '{layer.name}' "
                  f"(type: {layer.type}) to FP32")
            constrained_count += 1
    
    print(f"[Precision Constraints] Constrained {constrained_count} layer(s) to FP32")
    return config


# Approach 3: Constrain layers by pattern matching
@func.extend(CreateConfig())
def constrain_by_pattern(config, network):
    """
    Force layers matching certain name patterns to run in FP32.
    
    This is useful when you know that certain types of operations
    (e.g., attention, normalization) cause issues.
    """
    # Patterns to match in layer names
    fp32_patterns = [
        "softmax",
        "attention",
        "norm",
        "reduce",
        # Add more patterns as needed
    ]
    
    constrained_count = 0
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        layer_name_lower = layer.name.lower()
        
        # Check if any pattern matches
        if any(pattern in layer_name_lower for pattern in fp32_patterns):
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"[Precision Constraints] Constraining layer '{layer.name}' to FP32")
            constrained_count += 1
    
    print(f"[Precision Constraints] Constrained {constrained_count} layer(s) to FP32")
    return config


# Approach 4: Hybrid approach - combine multiple strategies
@func.extend(CreateConfig())
def constrain_hybrid(config, network):
    """
    Combine multiple strategies for comprehensive precision control.
    """
    # Specific layer names
    fp32_layer_names = [
        # Add specific layer names here
    ]
    
    # Layer types
    fp32_layer_types = [
        trt.LayerType.SOFTMAX,
        trt.LayerType.REDUCE,
    ]
    
    # Name patterns
    fp32_patterns = [
        "softmax",
        "attention",
    ]
    
    constrained_count = 0
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        should_constrain = False
        reason = ""
        
        # Check name match
        if layer.name in fp32_layer_names:
            should_constrain = True
            reason = "name match"
        
        # Check type match
        elif layer.type in fp32_layer_types:
            should_constrain = True
            reason = f"type match ({layer.type})"
        
        # Check pattern match
        else:
            layer_name_lower = layer.name.lower()
            for pattern in fp32_patterns:
                if pattern in layer_name_lower:
                    should_constrain = True
                    reason = f"pattern match ('{pattern}')"
                    break
        
        if should_constrain:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"[Precision Constraints] Constraining layer '{layer.name}' "
                  f"to FP32 ({reason})")
            constrained_count += 1
    
    print(f"[Precision Constraints] Constrained {constrained_count} layer(s) to FP32")
    return config


# Default: Use the hybrid approach
# To use a different approach, comment out this line and uncomment one of the others
load_config = constrain_hybrid

# Alternative approaches (uncomment to use):
# load_config = constrain_by_name
# load_config = constrain_by_type
# load_config = constrain_by_pattern
