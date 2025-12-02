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
Example script showing how to apply layer precisions based on the output
from `polygraphy debug precision`.

This script demonstrates:
1. Loading the layer mapping JSON file
2. Identifying layers that need higher precision
3. Applying precision settings during TensorRT engine building
"""

import json
import argparse
import tensorrt as trt
from polygraphy.backend.trt import CreateNetwork, EngineFromNetwork
from polygraphy.logger import G_LOGGER


def load_layer_mapping(json_path):
    """Load layer mapping from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def print_layer_summary(layer_info, num_layers_fp32):
    """Print a summary of layers that need higher precision."""
    print("\n" + "=" * 80)
    print(f"Layers requiring FP32 precision: {num_layers_fp32}")
    print("=" * 80)
    
    layers = layer_info['layers'][:num_layers_fp32]
    
    # Count by type
    type_counts = {}
    for layer in layers:
        layer_type = layer['type']
        type_counts[layer_type] = type_counts.get(layer_type, 0) + 1
    
    print("\nBreakdown by layer type:")
    for layer_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {layer_type}: {count}")
    
    print("\nFirst 10 layers:")
    for i, layer in enumerate(layers[:10]):
        print(f"  [{i}] {layer['name']} ({layer['type']})")
    
    if len(layers) > 10:
        print(f"  ... and {len(layers) - 10} more")
    print("=" * 80 + "\n")


def apply_precisions_by_index(network, num_layers_fp32):
    """
    Apply FP32 precision to the first N layers by index.
    
    Args:
        network: TensorRT INetworkDefinition
        num_layers_fp32: Number of layers to set to FP32
    """
    G_LOGGER.info(f"Setting first {num_layers_fp32} layers to FP32 precision")
    
    for i in range(min(num_layers_fp32, network.num_layers)):
        layer = network.get_layer(i)
        layer.precision = trt.float32
        
        # Set output types to FP32 as well
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
        
        G_LOGGER.extra_verbose(f"Set layer {i} ({layer.name}) to FP32")


def apply_precisions_by_name(network, layer_names):
    """
    Apply FP32 precision to layers by name.
    
    Args:
        network: TensorRT INetworkDefinition
        layer_names: List of layer names to set to FP32
    """
    G_LOGGER.info(f"Setting {len(layer_names)} layers to FP32 precision by name")
    
    name_set = set(layer_names)
    matched = 0
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in name_set:
            layer.precision = trt.float32
            
            # Set output types to FP32 as well
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            
            matched += 1
            G_LOGGER.extra_verbose(f"Set layer {i} ({layer.name}) to FP32")
    
    G_LOGGER.info(f"Matched and set {matched} out of {len(layer_names)} layers")


def main():
    parser = argparse.ArgumentParser(
        description="Apply layer precisions based on polygraphy debug precision results"
    )
    parser.add_argument(
        "model",
        help="Path to ONNX model"
    )
    parser.add_argument(
        "--layer-info",
        default="layer_info.json",
        help="Path to layer mapping JSON file from polygraphy debug precision"
    )
    parser.add_argument(
        "--num-layers-fp32",
        type=int,
        required=True,
        help="Number of layers to run in FP32 (from debug precision output)"
    )
    parser.add_argument(
        "--output",
        default="engine_with_precisions.trt",
        help="Path to save the TensorRT engine"
    )
    parser.add_argument(
        "--by-name",
        action="store_true",
        help="Apply precisions by layer name instead of index"
    )
    
    args = parser.parse_args()
    
    # Load layer mapping
    G_LOGGER.info(f"Loading layer mapping from {args.layer_info}")
    layer_info = load_layer_mapping(args.layer_info)
    
    # Print summary
    print_layer_summary(layer_info, args.num_layers_fp32)
    
    # Build engine with precision settings
    G_LOGGER.info(f"Building TensorRT engine from {args.model}")
    
    # Create network
    network_loader = CreateNetwork(
        explicit_precision=True  # Enable explicit precision mode
    )
    
    # Note: In a real application, you would parse the ONNX model here
    # This is a simplified example showing the precision application logic
    
    G_LOGGER.info("In a real application, you would:")
    G_LOGGER.info("1. Parse the ONNX model into a TensorRT network")
    G_LOGGER.info("2. Apply precision settings using one of the methods below")
    G_LOGGER.info("3. Build and serialize the engine")
    
    print("\nExample code for applying precisions:")
    print("-" * 80)
    
    if args.by_name:
        layer_names = [
            layer['name'] 
            for layer in layer_info['layers'][:args.num_layers_fp32]
        ]
        print(f"""
# Apply by name
layer_names = {layer_names[:5]}  # First 5 shown
for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.name in layer_names:
        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
""")
    else:
        print(f"""
# Apply by index
for i in range({args.num_layers_fp32}):
    layer = network.get_layer(i)
    layer.precision = trt.float32
    for j in range(layer.num_outputs):
        layer.set_output_type(j, trt.float32)
""")
    
    print("-" * 80)
    
    G_LOGGER.success("Layer precision configuration prepared!")
    G_LOGGER.info(f"Use the code above in your engine building script")


if __name__ == "__main__":
    main()
