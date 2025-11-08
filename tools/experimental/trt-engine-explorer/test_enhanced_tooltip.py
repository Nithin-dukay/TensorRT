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
Test script for enhanced tooltip functionality in TensorRT Engine Explorer.

This script tests the new attention fusion and quantization detection features.
"""

import sys
from trex.layer import Layer


def test_flashattention_detection():
    """Test FlashAttention detection in tooltip."""
    print("Testing FlashAttention detection...")
    
    layer_dict = {
        'Name': 'attention_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'flash_attention_fp16_sm80',
        'Inputs': [{
            'Name': 'input',
            'Dimensions': [1, 512, 64],
            'Format/Datatype': 'Row major linear FP16 format'
        }],
        'Outputs': [{
            'Name': 'output',
            'Dimensions': [1, 512, 64],
            'Format/Datatype': 'Row major linear FP16 format'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[FUSION INFO]' in tooltip, "Fusion info section not found"
    assert 'FlashAttention' in tooltip, "FlashAttention not detected"
    print("✓ FlashAttention detection works correctly")
    return True


def test_quantization_detection():
    """Test quantization detection in tooltip."""
    print("Testing quantization detection...")
    
    layer_dict = {
        'Name': 'quantized_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'int8_conv_sm80',
        'Inputs': [{
            'Name': 'input',
            'Dimensions': [1, 256, 56, 56],
            'Format/Datatype': 'Row major linear FP16 format'
        }],
        'Outputs': [{
            'Name': 'output',
            'Dimensions': [1, 256, 56, 56],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[QUANTIZATION INFO]' in tooltip, "Quantization info section not found"
    assert 'INT8' in tooltip or 'Int8' in tooltip, "INT8 quantization not detected"
    print("✓ Quantization detection works correctly")
    return True


def test_myelin_detection():
    """Test Myelin layer detection in tooltip."""
    print("Testing Myelin layer detection...")
    
    layer_dict = {
        'Name': 'myelin_fused_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'myelin_gemm_kernel',
        'Inputs': [{
            'Name': 'input',
            'Dimensions': [1, 1024],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output',
            'Dimensions': [1, 1024],
            'Format/Datatype': 'Row major linear FP32'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[MYELIN OPTIMIZATION]' in tooltip, "Myelin optimization section not found"
    assert 'Myelin' in tooltip, "Myelin not detected"
    print("✓ Myelin detection works correctly")
    return True


def test_fused_multihead_attention():
    """Test fused multi-head attention detection."""
    print("Testing fused multi-head attention detection...")
    
    layer_dict = {
        'Name': 'mha_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'fused_multihead_attention_fp16_128_64',
        'Inputs': [{
            'Name': 'qkv_input',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'Row major linear FP16 format'
        }],
        'Outputs': [{
            'Name': 'attention_output',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'Row major linear FP16 format'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[FUSION INFO]' in tooltip, "Fusion info section not found"
    assert 'Multi-Head Attention' in tooltip, "Fused MHA not detected"
    print("✓ Fused multi-head attention detection works correctly")
    return True


def test_implicit_quantization():
    """Test implicit quantization detection."""
    print("Testing implicit quantization detection...")
    
    layer_dict = {
        'Name': 'implicit_quant_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'conv_kernel',
        'Inputs': [{
            'Name': 'input',
            'Dimensions': [1, 128, 28, 28],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output',
            'Dimensions': [1, 128, 28, 28],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[QUANTIZATION INFO]' in tooltip, "Quantization info section not found"
    assert 'Implicit Quantization' in tooltip, "Implicit quantization not detected"
    print("✓ Implicit quantization detection works correctly")
    return True


def test_standard_layer():
    """Test that standard layers still work correctly."""
    print("Testing standard layer (no special features)...")
    
    layer_dict = {
        'Name': 'standard_conv',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'standard_conv_kernel',
        'Inputs': [{
            'Name': 'input',
            'Dimensions': [1, 64, 112, 112],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output',
            'Dimensions': [1, 64, 112, 112],
            'Format/Datatype': 'Row major linear FP32'
        }]
    }
    
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    assert '[LAYER DETAILS]' in tooltip, "Layer details section not found"
    assert 'LayerType' in tooltip, "LayerType not in tooltip"
    print("✓ Standard layer tooltip works correctly")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Enhanced Tooltip Functionality")
    print("=" * 60)
    print()
    
    tests = [
        test_flashattention_detection,
        test_quantization_detection,
        test_myelin_detection,
        test_fused_multihead_attention,
        test_implicit_quantization,
        test_standard_layer,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except AssertionError as e:
            print(f"✗ Test failed: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ Test error: {e}")
            failed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
