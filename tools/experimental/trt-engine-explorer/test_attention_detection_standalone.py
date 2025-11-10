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
Standalone test script for attention fusion detection.

This script tests the detection logic without requiring full trex dependencies.
"""

import sys


class MockActivation:
    """Mock Activation class for testing."""
    def __init__(self, tensor_dict):
        self.name = tensor_dict.get('Name', 'test_tensor')
        self.shape = tensor_dict.get('Dimensions', [1, 1, 1, 1])
        self.format = 'FP16'
        self.precision = 'FP16'
        self.data_size = 2
        self.size_bytes = 1024


class TestLayer:
    """Simplified Layer class for testing detection methods."""
    
    def __init__(self, raw_dict):
        self.raw_dict = raw_dict
        self.name = raw_dict['Name']
        self.type = raw_dict.get('ParameterType', raw_dict.get('LayerType'))
        self.subtype = raw_dict['LayerType']
        self.inputs = [MockActivation({})]
        self.outputs = [MockActivation({})]
        self.precision = 'FP16'
    
    def _detect_attention_fusion_type(self):
        """Detect the type of attention fusion from layer metadata."""
        tactic_name = self.raw_dict.get('TacticName', '')
        tactic_value = str(self.raw_dict.get('TacticValue', ''))
        layer_type = self.raw_dict.get('LayerType', '')
        param_type = self.raw_dict.get('ParameterType', '')
        
        # Check for fused multihead attention patterns
        if 'fmha' in tactic_name.lower() or 'fused_multihead_attention' in tactic_name.lower():
            if '_v2_' in tactic_name.lower():
                return 'Fused MultiHead Attention v2'
            return 'Fused MultiHead Attention'
        
        # Check for FlashAttention patterns
        if 'flash' in tactic_name.lower() or 'flash' in layer_type.lower():
            return 'FlashAttention'
        
        # Check for plugin-based attention
        if 'qkvtocontext' in layer_type.lower() or 'qkvtocontext' in tactic_name.lower():
            return 'QKV-to-Context Plugin (Fused Attention)'
        
        # Check for Myelin attention fusion
        if 'myelin' in layer_type.lower():
            # Check if it's attention-related (attention, matmul, or matrix multiply operations)
            if ('attention' in param_type.lower() or 
                'matmul' in param_type.lower() or 
                'matrixmultiply' in param_type.lower() or
                'attention' in tactic_name.lower()):
                return 'Myelin Fused Attention'
        
        return None
    
    def _detect_quantization_mode(self):
        """Detect quantization mode from layer metadata."""
        tactic_name = self.raw_dict.get('TacticName', '')
        layer_type = self.raw_dict.get('LayerType', '')
        
        # Check for INT8 patterns
        if 'int8' in tactic_name.lower() or 'int8' in layer_type.lower():
            # Check for interleaved INT8 (often indicates implicit quantization)
            if '_il_' in tactic_name.lower() or 'interleaved' in tactic_name.lower():
                return 'Implicit INT8 (Interleaved)'
            return 'INT8'
        
        # Check for FP8
        if 'fp8' in tactic_name.lower() or 'fp8' in layer_type.lower():
            return 'FP8'
        
        # Check for FP16
        if 'fp16' in tactic_name.lower() or 'fp16' in layer_type.lower():
            return 'FP16'
        
        # Check precision from inputs
        if self.precision:
            return self.precision
        
        return None
    
    def _detect_kernel_variant(self):
        """Detect kernel optimization variant from tactic name."""
        tactic_name = self.raw_dict.get('TacticName', '')
        variants = []
        
        # Check for no-loop optimization
        if '_nl' in tactic_name.lower() or 'noloop' in tactic_name.lower():
            variants.append('No-Loop')
        
        # Check for interleaved format
        if '_il_' in tactic_name.lower() or 'interleaved' in tactic_name.lower():
            variants.append('Interleaved')
        
        # Check for Tensor Core usage
        if 'xmma' in tactic_name.lower():
            variants.append('Tensor Core (XMMA)')
        elif 'hmma' in tactic_name.lower():
            variants.append('Tensor Core (HMMA)')
        elif 'imma' in tactic_name.lower():
            variants.append('Tensor Core (IMMA)')
        
        return ', '.join(variants) if variants else None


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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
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
    layer = TestLayer(layer_dict)
    kernel_variant = layer._detect_kernel_variant()
    assert 'No-Loop' in kernel_variant, f"Expected 'No-Loop' in kernel variant, got '{kernel_variant}'"
    assert 'Interleaved' in kernel_variant, f"Expected 'Interleaved' in kernel variant, got '{kernel_variant}'"
    assert 'Tensor Core (XMMA)' in kernel_variant, f"Expected 'Tensor Core (XMMA)' in kernel variant, got '{kernel_variant}'"
    print("✓ Test passed: Kernel variant detection (No-Loop, Interleaved, Tensor Core)")


def test_no_attention_detection():
    """Test that non-attention layers return None."""
    layer_dict = {
        'Name': 'conv_layer',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16_nhwckrsc_nhwc',
        'Inputs': [],
        'Outputs': []
    }
    layer = TestLayer(layer_dict)
    fusion_type = layer._detect_attention_fusion_type()
    assert fusion_type is None, f"Expected None for non-attention layer, got '{fusion_type}'"
    print("✓ Test passed: Non-attention layer returns None")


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
        test_no_attention_detection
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
