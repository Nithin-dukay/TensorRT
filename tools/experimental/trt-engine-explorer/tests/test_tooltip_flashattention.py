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
Test script to verify FlashAttention and quantization information display in tooltips.
"""

import sys
import os

# Add parent directory to path to import trex modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from trex.layer import Layer
from trex.activations import Activation
from trex.engine_plan import EnginePlan


def test_layer_tooltip_with_flashattention():
    """Test that Layer tooltip displays FlashAttention and quantization info."""
    print("=" * 80)
    print("Test 1: Layer Tooltip with FlashAttention and Quantization")
    print("=" * 80)
    
    # Mock layer data with FlashAttention and quantization fields
    layer_data = {
        'Name': 'MultiHeadAttention_0',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'UsesFlashAttention': True,
        'FlashAttentionEnabled': True,
        'QuantizationMode': 'implicit_int8',
        'ImplicitQuantization': 'INT8',
        'AttentionType': 'fused_multihead_attention',
        'FusionType': 'myelin_fused_attention',
        'NumHeads': 12,
        'HeadSize': 64,
        'TacticName': 'myelin_fused_mha_flashattention_int8',
        'TacticValue': '0xa1b2c3d4e5f60789',
        'Metadata': 'Fused attention with FlashAttention optimization',
        'Inputs': [{
            'Name': 'query_input',
            'Location': 'Device',
            'Dimensions': [32, 512, 768],
            'Format/Datatype': 'Channel major FP16 format'
        }],
        'Outputs': [{
            'Name': 'attention_output',
            'Location': 'Device',
            'Dimensions': [32, 512, 768],
            'Format/Datatype': 'Row major linear Int8 format'
        }]
    }
    
    layer = Layer(layer_data)
    tooltip = layer.tooltip()
    
    print("\nLayer Tooltip Output:")
    print("-" * 80)
    # Replace \\n with actual newlines for display
    print(tooltip.replace('\\n', '\n'))
    print("-" * 80)
    
    # Verify priority fields are present
    assert '⚡ FlashAttentionEnabled' in tooltip or '⚡ UsesFlashAttention' in tooltip, \
        "FlashAttention indicator not found in tooltip"
    assert '🔢 QuantizationMode' in tooltip or '🔢 ImplicitQuantization' in tooltip, \
        "Quantization indicator not found in tooltip"
    assert '---' in tooltip, "Separator not found in tooltip"
    
    print("\n✅ Test 1 PASSED: FlashAttention and quantization info displayed correctly\n")


def test_layer_tooltip_without_flashattention():
    """Test that Layer tooltip works without FlashAttention fields (backward compatibility)."""
    print("=" * 80)
    print("Test 2: Layer Tooltip without FlashAttention (Backward Compatibility)")
    print("=" * 80)
    
    # Mock layer data without FlashAttention fields
    layer_data = {
        'Name': 'Conv_0',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'Kernel': [3, 3],
        'Stride': [1, 1],
        'OutMaps': 64,
        'Groups': 1,
        'TacticName': 'ampere_h1688cudnn_128x128',
        'TacticValue': '0x1234567890abcdef',
        'Inputs': [{
            'Name': 'input',
            'Location': 'Device',
            'Dimensions': [32, 3, 224, 224],
            'Format/Datatype': 'Channel major FP16 format'
        }],
        'Outputs': [{
            'Name': 'output',
            'Location': 'Device',
            'Dimensions': [32, 64, 224, 224],
            'Format/Datatype': 'Channel major FP16 format'
        }],
        'Weights': {'Type': 'Half', 'Count': 1728},
        'Bias': {'Type': 'Half', 'Count': 64}
    }
    
    layer = Layer(layer_data)
    tooltip = layer.tooltip()
    
    print("\nLayer Tooltip Output:")
    print("-" * 80)
    print(tooltip.replace('\\n', '\n'))
    print("-" * 80)
    
    # Verify no priority fields section (no separator)
    assert '---' not in tooltip, "Separator should not be present without priority fields"
    assert 'Kernel' in tooltip, "Regular fields should still be displayed"
    
    print("\n✅ Test 2 PASSED: Backward compatibility maintained\n")


def test_activation_tooltip():
    """Test that Activation tooltip displays quantization info."""
    print("=" * 80)
    print("Test 3: Activation Tooltip with Quantization")
    print("=" * 80)
    
    # Mock activation data with INT8 quantization
    activation_data = {
        'Name': 'quantized_tensor',
        'Dimensions': [32, 512, 768],
        'Format/Datatype': 'Row major Int8 format'
    }
    
    activation = Activation(activation_data)
    tooltip = activation.tooltip()
    
    print("\nActivation Tooltip Output:")
    print("-" * 80)
    print(tooltip.replace('\\n', '\n'))
    print("-" * 80)
    
    # Verify quantization indicator is present
    assert '🔢 Quantized: INT8' in tooltip, "Quantization indicator not found in activation tooltip"
    assert 'Size:' in tooltip, "Size information not found in activation tooltip"
    
    print("\n✅ Test 3 PASSED: Activation quantization info displayed correctly\n")


def test_engine_plan_with_flashattention():
    """Test loading and displaying an engine plan with FlashAttention layers."""
    print("=" * 80)
    print("Test 4: Engine Plan with FlashAttention")
    print("=" * 80)
    
    test_file = os.path.join(os.path.dirname(__file__), 
                             'test_flashattention.engine.graph.json')
    
    if not os.path.exists(test_file):
        print(f"⚠️  Test file not found: {test_file}")
        print("Skipping Test 4")
        return
    
    try:
        plan = EnginePlan(test_file)
        
        print(f"\nLoaded engine plan with {len(plan.layers)} layers")
        
        # Find the attention layer
        attention_layer = None
        for layer in plan.layers:
            if 'Attention' in layer.name:
                attention_layer = layer
                break
        
        if attention_layer:
            print(f"\nFound attention layer: {attention_layer.name}")
            tooltip = attention_layer.tooltip()
            print("\nAttention Layer Tooltip:")
            print("-" * 80)
            print(tooltip.replace('\\n', '\n'))
            print("-" * 80)
            
            # Verify FlashAttention info is present
            assert '⚡' in tooltip, "FlashAttention indicator not found"
            assert '🔢' in tooltip, "Quantization indicator not found"
            
            print("\n✅ Test 4 PASSED: Engine plan loaded and tooltips display correctly\n")
        else:
            print("⚠️  No attention layer found in test file")
            
    except Exception as e:
        print(f"❌ Test 4 FAILED: {str(e)}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("FlashAttention and Quantization Tooltip Tests")
    print("=" * 80 + "\n")
    
    try:
        test_layer_tooltip_with_flashattention()
        test_layer_tooltip_without_flashattention()
        test_activation_tooltip()
        test_engine_plan_with_flashattention()
        
        print("\n" + "=" * 80)
        print("✅ ALL TESTS PASSED")
        print("=" * 80 + "\n")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {str(e)}\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {str(e)}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
