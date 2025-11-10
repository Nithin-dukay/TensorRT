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
Test script for attention fusion detection in TensorRT Engine Explorer.

This script tests the enhanced tooltip functionality that detects FlashAttention,
Fused MultiHead Attention, and quantization modes.
"""

import sys
from trex.layer import Layer


def test_fused_attention_v2_detection():
    """Test detection of Fused MultiHead Attention v2."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'Plugin',
        'ParameterType': 'Plugin',
        'TacticName': 'fmha_v2_fp16_128_64_sm80_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    fusion_type = layer._detect_attention_fusion_type()
    assert fusion_type == 'Fused MultiHead Attention v2', f"Expected 'Fused MultiHead Attention v2', got '{fusion_type}'"
    print("✓ Test passed: Fused MultiHead Attention v2 detection")


def test_flash_attention_detection():
    """Test detection of FlashAttention."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'FlashAttention',
        'ParameterType': 'Attention',
        'TacticName': 'flash_attention_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    fusion_type = layer._detect_attention_fusion_type()
    assert fusion_type == 'FlashAttention', f"Expected 'FlashAttention', got '{fusion_type}'"
    print("✓ Test passed: FlashAttention detection")


def test_qkv_plugin_detection():
    """Test detection of QKV-to-Context plugin."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'CustomQKVToContextPluginDynamic',
        'ParameterType': 'Plugin',
        'TacticName': 'qkvtocontext_plugin',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    fusion_type = layer._detect_attention_fusion_type()
    assert fusion_type == 'QKV-to-Context Plugin (Fused Attention)', f"Expected 'QKV-to-Context Plugin (Fused Attention)', got '{fusion_type}'"
    print("✓ Test passed: QKV-to-Context Plugin detection")


def test_myelin_attention_detection():
    """Test detection of Myelin fused attention."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'MatrixMultiply',
        'TacticName': 'myelin_matmul',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    fusion_type = layer._detect_attention_fusion_type()
    assert fusion_type == 'Myelin Fused Attention', f"Expected 'Myelin Fused Attention', got '{fusion_type}'"
    print("✓ Test passed: Myelin Fused Attention detection")


def test_implicit_int8_detection():
    """Test detection of implicit INT8 quantization."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'Plugin',
        'ParameterType': 'Plugin',
        'TacticName': 'fmha_v2_il_int8_128_64_sm80_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    quant_mode = layer._detect_quantization_mode()
    assert quant_mode == 'Implicit INT8 (Interleaved)', f"Expected 'Implicit INT8 (Interleaved)', got '{quant_mode}'"
    print("✓ Test passed: Implicit INT8 (Interleaved) detection")


def test_fp16_detection():
    """Test detection of FP16 precision."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'Plugin',
        'ParameterType': 'Plugin',
        'TacticName': 'fmha_v2_fp16_128_64_sm80_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    quant_mode = layer._detect_quantization_mode()
    assert quant_mode == 'FP16', f"Expected 'FP16', got '{quant_mode}'"
    print("✓ Test passed: FP16 detection")


def test_kernel_variant_detection():
    """Test detection of kernel optimization variants."""
    layer_dict = {
        'Name': 'test_layer',
        'LayerType': 'Plugin',
        'ParameterType': 'Plugin',
        'TacticName': 'fmha_v2_il_int8_128_64_sm80_kernel_nl_xmma',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    kernel_variant = layer._detect_kernel_variant()
    assert 'No-Loop' in kernel_variant, f"Expected 'No-Loop' in kernel variant, got '{kernel_variant}'"
    assert 'Interleaved' in kernel_variant, f"Expected 'Interleaved' in kernel variant, got '{kernel_variant}'"
    assert 'Tensor Core (XMMA)' in kernel_variant, f"Expected 'Tensor Core (XMMA)' in kernel variant, got '{kernel_variant}'"
    print("✓ Test passed: Kernel variant detection (No-Loop, Interleaved, Tensor Core)")


def test_tooltip_format():
    """Test tooltip formatting with attention information."""
    layer_dict = {
        'Name': 'attention_layer',
        'LayerType': 'Plugin',
        'ParameterType': 'Plugin',
        'TacticName': 'fmha_v2_il_int8_128_64_sm80_kernel_nl',
        'TacticValue': '0x1234567890abcdef',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Check that attention details section is present
    assert '=== Attention/Fusion Details ===' in tooltip, "Tooltip should contain attention details section"
    assert 'Attention Fusion:' in tooltip, "Tooltip should contain attention fusion information"
    assert 'Precision/Quantization:' in tooltip, "Tooltip should contain quantization information"
    assert 'Kernel Optimizations:' in tooltip, "Tooltip should contain kernel optimization information"
    assert '=== Layer Details ===' in tooltip, "Tooltip should contain layer details section"
    
    print("✓ Test passed: Tooltip formatting with attention information")


def test_no_attention_layer():
    """Test that non-attention layers don't show attention information."""
    layer_dict = {
        'Name': 'conv_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16_nhwckrsc_nhwc',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Check that attention details section is NOT present
    assert '=== Attention/Fusion Details ===' not in tooltip, "Non-attention layer should not show attention details"
    
    print("✓ Test passed: Non-attention layer doesn't show attention information")


def run_all_tests():
    """Run all test cases."""
    print("Running attention fusion detection tests...\n")
    
    tests = [
        test_fused_attention_v2_detection,
        test_flash_attention_detection,
        test_qkv_plugin_detection,
        test_myelin_attention_detection,
        test_implicit_int8_detection,
        test_fp16_detection,
        test_kernel_variant_detection,
        test_tooltip_format,
        test_no_attention_layer
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ Test failed: {test.__name__}")
            print(f"  Error: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ Test error: {test.__name__}")
            print(f"  Error: {e}")
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"Test Results: {passed} passed, {failed} failed")
    print(f"{'='*60}")
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
