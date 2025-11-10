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
Test script to demonstrate the layer mapping functionality.

This script creates a sample layer mapping JSON file and demonstrates
how to use the extract_layer_names.py helper script.
"""

import json
import os
import sys


def create_sample_mapping(output_file="sample_layer_mapping.json", num_layers=150):
    """
    Create a sample layer mapping file for demonstration purposes.
    
    Args:
        output_file: Path to save the sample mapping file
        num_layers: Number of sample layers to generate
    """
    layers = []
    
    # Generate sample layers with realistic names and types
    layer_types = [
        ("CONVOLUTION", "Conv"),
        ("ACTIVATION", "Relu"),
        ("POOLING", "MaxPool"),
        ("ELEMENTWISE", "Add"),
        ("SCALE", "BatchNorm"),
    ]
    
    for i in range(num_layers):
        layer_type, prefix = layer_types[i % len(layer_types)]
        
        layer = {
            "index": i,
            "name": f"{prefix}_{i}",
            "type": layer_type,
            "inputs": [f"tensor_{i}"] if i > 0 else ["input"],
            "outputs": [f"tensor_{i+1}"]
        }
        layers.append(layer)
    
    # Create the mapping data structure
    mapping_data = {
        "total_layers": num_layers,
        "layers": layers
    }
    
    # Save to file
    with open(output_file, 'w') as f:
        json.dump(mapping_data, f, indent=2)
    
    print(f"Created sample layer mapping file: {output_file}")
    print(f"Total layers: {num_layers}")
    print(f"\nFirst 5 layers:")
    for layer in layers[:5]:
        print(f"  [{layer['index']:4d}] {layer['name']:30s} | Type: {layer['type']}")
    
    return output_file


def test_extract_script(mapping_file, num_layers_to_extract=50):
    """
    Test the extract_layer_names.py script with the sample mapping file.
    
    Args:
        mapping_file: Path to the layer mapping file
        num_layers_to_extract: Number of layers to extract
    """
    print(f"\n{'='*80}")
    print("Testing extract_layer_names.py script")
    print('='*80)
    
    # Import the extract_layer_names module
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, script_dir)
    
    try:
        import extract_layer_names
        
        print(f"\n1. Extracting first {num_layers_to_extract} layers...")
        extract_layer_names.extract_layer_names(
            mapping_file, 
            num_layers_to_extract,
            output_file="test_layer_precisions.txt"
        )
        
        print(f"\n2. Showing statistics...")
        extract_layer_names.show_statistics(mapping_file)
        
        print(f"\n3. Filtering by layer type (CONVOLUTION only)...")
        extract_layer_names.filter_by_type(
            mapping_file,
            ["CONVOLUTION"],
            output_file="test_conv_layers.txt"
        )
        
        print(f"\n{'='*80}")
        print("Test completed successfully!")
        print('='*80)
        
        # Show generated files
        print("\nGenerated files:")
        for filename in ["test_layer_precisions.txt", "test_conv_layers.txt"]:
            if os.path.exists(filename):
                size = os.path.getsize(filename)
                print(f"  - {filename} ({size} bytes)")
        
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main test function."""
    print("="*80)
    print("Layer Mapping Functionality Test")
    print("="*80)
    
    # Create sample mapping file
    mapping_file = create_sample_mapping(num_layers=150)
    
    # Test the extract script
    test_extract_script(mapping_file, num_layers_to_extract=50)
    
    print("\n" + "="*80)
    print("How to use with real models:")
    print("="*80)
    print("""
1. Run debug precision on your model:
   
   polygraphy debug precision model.onnx \\
       --mode bisect \\
       --fp16 \\
       --save-layer-info layer_mapping.json \\
       --check polygraphy run polygraphy_debug.engine \\
           --trt \\
           --load-inputs input.json \\
           --load-outputs reference.json \\
           --atol 1e-3 --rtol 1e-3

2. Extract layer names from the mapping file:
   
   python extract_layer_names.py layer_mapping.json 1301

3. Apply precision constraints:
   
   polygraphy run model.onnx --trt --fp16 \\
       --layer-precisions $(cat layer_precisions.txt | tr '\\n' ' ') \\
       --save-engine final_engine.trt
    """)


if __name__ == "__main__":
    main()
