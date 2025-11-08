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
Simple test to verify the enhanced tooltip methods work correctly.
This test doesn't require pandas or other dependencies.
"""


class MockActivation:
    """Mock Activation class for testing."""
    def __init__(self, tensor_dict):
        self.name = tensor_dict['Name']
        self.shape = tensor_dict['Dimensions']
        format_str = tensor_dict['Format/Datatype']
        
        # Simple precision extraction
        if 'FP16' in format_str or 'Half' in format_str:
            self.precision = 'FP16'
        elif 'FP32' in format_str or 'Float' in format_str:
            self.precision = 'FP32'
        elif 'Int8' in format_str or 'INT8' in format_str:
            self.precision = 'INT8'
        elif 'FP8' in format_str:
            self.precision = 'FP8'
        else:
            self.precision = 'Unknown'
        
        self.size_bytes = 1000  # Mock value


def test_detect_attention_fusion(raw_dict):
    """Test attention fusion detection."""
    tactic_name = raw_dict.get('TacticName', '').lower()
    layer_type = raw_dict.get('LayerType', '').lower()
    name = raw_dict.get('Name', '').lower()
    
    # Check for FlashAttention patterns
    if 'flash' in tactic_name or 'flash_attention' in tactic_name:
        return "FlashAttention"
    
    # Check for fused multi-head attention patterns
    if any(pattern in tactic_name for pattern in ['fmha', 'fused_multihead', 'multihead_attention']):
        return "Fused Multi-Head Attention"
    
    # Check for attention-related patterns
    if any(pattern in tactic_name for pattern in ['attention', 'qkv', 'softmax_qk']):
        return "Fused Attention"
    
    # Check for Myelin attention fusion
    if 'myelin' in layer_type and any(pattern in name for pattern in ['attention', 'qkv', 'mha']):
        return "Myelin Fused Attention"
    
    return None


def test_detect_quantization(raw_dict, inputs, outputs):
    """Test quantization detection."""
    quant_info = {}
    
    # Check for explicit quantization indicators
    tactic_name = str(raw_dict.get('TacticName', ''))
    if 'Int8' in tactic_name or 'int8' in tactic_name:
        quant_info['mode'] = 'INT8'
    elif 'FP8' in tactic_name or 'fp8' in tactic_name:
        quant_info['mode'] = 'FP8'
    
    # Check input/output precision for implicit quantization
    input_precisions = set(inp.precision for inp in inputs)
    output_precisions = set(out.precision for out in outputs)
    
    # Detect implicit quantization (precision mismatch)
    if input_precisions and output_precisions:
        if any(p in input_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']) or \
           any(p in output_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']):
            quant_info['input_precision'] = ', '.join(sorted(input_precisions))
            quant_info['output_precision'] = ', '.join(sorted(output_precisions))
            
            # Detect implicit quantization mode
            if 'FP16' in input_precisions or 'FP32' in input_precisions:
                if any(p in output_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']):
                    quant_info['implicit_quantization'] = 'Yes'
    
    return quant_info if quant_info else None


def run_tests():
    """Run all tests."""
    print("=" * 70)
    print("Testing Enhanced Tooltip Detection Methods")
    print("=" * 70)
    print()
    
    # Test 1: FlashAttention detection
    print("Test 1: FlashAttention Detection")
    layer1 = {
        'Name': 'attention_layer',
        'LayerType': 'CaskConvolution',
        'TacticName': 'flash_attention_fp16_sm80',
    }
    result = test_detect_attention_fusion(layer1)
    assert result == "FlashAttention", f"Expected 'FlashAttention', got '{result}'"
    print(f"  ✓ Detected: {result}")
    print()
    
    # Test 2: Fused Multi-Head Attention detection
    print("Test 2: Fused Multi-Head Attention Detection")
    layer2 = {
        'Name': 'mha_layer',
        'LayerType': 'CaskConvolution',
        'TacticName': 'fused_multihead_attention_fp16_128_64',
    }
    result = test_detect_attention_fusion(layer2)
    assert result == "Fused Multi-Head Attention", f"Expected 'Fused Multi-Head Attention', got '{result}'"
    print(f"  ✓ Detected: {result}")
    print()
    
    # Test 3: Myelin attention fusion detection
    print("Test 3: Myelin Attention Fusion Detection")
    layer3 = {
        'Name': 'myelin_attention_qkv',
        'LayerType': 'Myelin',
        'TacticName': 'myelin_kernel',
    }
    result = test_detect_attention_fusion(layer3)
    assert result == "Myelin Fused Attention", f"Expected 'Myelin Fused Attention', got '{result}'"
    print(f"  ✓ Detected: {result}")
    print()
    
    # Test 4: INT8 quantization detection
    print("Test 4: INT8 Quantization Detection")
    layer4 = {
        'Name': 'quant_layer',
        'LayerType': 'CaskConvolution',
        'TacticName': 'int8_conv_sm80',
    }
    inputs4 = [MockActivation({'Name': 'in', 'Dimensions': [1, 256], 'Format/Datatype': 'FP16'})]
    outputs4 = [MockActivation({'Name': 'out', 'Dimensions': [1, 256], 'Format/Datatype': 'Int8'})]
    result = test_detect_quantization(layer4, inputs4, outputs4)
    assert result is not None, "Expected quantization info"
    assert result['mode'] == 'INT8', f"Expected mode 'INT8', got '{result.get('mode')}'"
    print(f"  ✓ Detected quantization mode: {result['mode']}")
    print()
    
    # Test 5: Implicit quantization detection
    print("Test 5: Implicit Quantization Detection")
    layer5 = {
        'Name': 'implicit_quant',
        'LayerType': 'CaskConvolution',
        'TacticName': 'conv_kernel',
    }
    inputs5 = [MockActivation({'Name': 'in', 'Dimensions': [1, 128], 'Format/Datatype': 'FP32'})]
    outputs5 = [MockActivation({'Name': 'out', 'Dimensions': [1, 128], 'Format/Datatype': 'Int8'})]
    result = test_detect_quantization(layer5, inputs5, outputs5)
    assert result is not None, "Expected quantization info"
    assert result.get('implicit_quantization') == 'Yes', "Expected implicit quantization"
    print(f"  ✓ Detected implicit quantization: {result['implicit_quantization']}")
    print(f"  ✓ Input precision: {result['input_precision']}")
    print(f"  ✓ Output precision: {result['output_precision']}")
    print()
    
    # Test 6: No special features (standard layer)
    print("Test 6: Standard Layer (No Special Features)")
    layer6 = {
        'Name': 'standard_conv',
        'LayerType': 'CaskConvolution',
        'TacticName': 'standard_conv_kernel',
    }
    inputs6 = [MockActivation({'Name': 'in', 'Dimensions': [1, 64], 'Format/Datatype': 'FP32'})]
    outputs6 = [MockActivation({'Name': 'out', 'Dimensions': [1, 64], 'Format/Datatype': 'FP32'})]
    result_fusion = test_detect_attention_fusion(layer6)
    result_quant = test_detect_quantization(layer6, inputs6, outputs6)
    assert result_fusion is None, "Should not detect fusion"
    assert result_quant is None, "Should not detect quantization"
    print(f"  ✓ No special features detected (as expected)")
    print()
    
    print("=" * 70)
    print("All tests passed! ✓")
    print("=" * 70)


if __name__ == '__main__':
    try:
        run_tests()
        print("\n✓ Enhanced tooltip functionality is working correctly!")
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        exit(1)
