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
Tests for the enhanced tooltip feature that displays FlashAttention and quantization information.
"""

from trex import Layer


class TestTooltipEnhancement:
    """Test suite for FlashAttention and quantization detection in tooltips."""
    
    def test_flash_attention_detection_tactic_name(self):
        """Test FlashAttention detection via TacticName."""
        layer_dict = {
            'Name': 'attention_layer',
            'LayerType': 'Myelin',
            'ParameterType': 'Myelin',
            'TacticName': 'fused_multi_head_flash_attention_v2',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }]
        }
        
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == True
        tooltip = layer.tooltip()
        assert 'ATTENTION INFO' in tooltip
        assert 'FlashAttention: YES' in tooltip
    
    def test_flash_attention_detection_fmha(self):
        """Test FlashAttention detection via FMHA keyword."""
        layer_dict = {
            'Name': 'fmha_layer',
            'LayerType': 'Myelin',
            'ParameterType': 'Myelin',
            'TacticName': 'fmha_kernel_optimized',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }]
        }
        
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == True
    
    def test_flash_attention_detection_metadata(self):
        """Test FlashAttention detection via Metadata."""
        layer_dict = {
            'Name': 'attention_layer',
            'LayerType': 'Myelin',
            'ParameterType': 'Myelin',
            'TacticName': 'some_kernel',
            'Metadata': 'Fused attention with flash optimization',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }]
        }
        
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == True
    
    def test_no_flash_attention(self):
        """Test that regular layers don't trigger FlashAttention detection."""
        layer_dict = {
            'Name': 'conv_layer',
            'LayerType': 'Convolution',
            'ParameterType': 'Convolution',
            'TacticName': 'standard_conv_kernel',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 3, 224, 224],
                'Format/Datatype': 'Row major linear FP32'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 64, 224, 224],
                'Format/Datatype': 'Row major linear FP32'
            }]
        }
        
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == False
        tooltip = layer.tooltip()
        assert 'ATTENTION INFO' not in tooltip
    
    def test_quantization_mode_detection(self):
        """Test quantization mode detection."""
        layer_dict = {
            'Name': 'quantized_conv',
            'LayerType': 'Convolution',
            'ParameterType': 'Convolution',
            'QuantizationMode': 'Implicit INT8',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 64, 56, 56],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 128, 56, 56],
                'Format/Datatype': 'Row major Int8 format'
            }]
        }
        
        layer = Layer(layer_dict)
        quant_info = layer._get_quantization_info()
        assert quant_info is not None
        assert 'mode' in quant_info
        assert quant_info['mode'] == 'Implicit INT8'
        
        tooltip = layer.tooltip()
        assert 'QUANTIZATION INFO' in tooltip
        assert 'Mode: Implicit INT8' in tooltip
    
    def test_implicit_quantization_detection(self):
        """Test implicit quantization flag detection."""
        layer_dict = {
            'Name': 'quantized_layer',
            'LayerType': 'Convolution',
            'ParameterType': 'Convolution',
            'ImplicitQuantization': True,
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 64, 56, 56],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 128, 56, 56],
                'Format/Datatype': 'Row major Int8 format'
            }]
        }
        
        layer = Layer(layer_dict)
        quant_info = layer._get_quantization_info()
        assert quant_info is not None
        assert 'implicit' in quant_info
        assert quant_info['implicit'] == True
    
    def test_qdq_detection(self):
        """Test QDQ origin detection."""
        layer_dict = {
            'Name': 'reformat_qdq',
            'LayerType': 'Reformat',
            'ParameterType': 'Reformat',
            'Origin': 'QDQ',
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
        quant_info = layer._get_quantization_info()
        assert quant_info is not None
        assert 'type' in quant_info
        assert quant_info['type'] == 'QDQ'
        
        tooltip = layer.tooltip()
        assert 'QUANTIZATION INFO' in tooltip
        assert 'Type: QDQ' in tooltip
    
    def test_no_quantization(self):
        """Test that regular layers don't trigger quantization detection."""
        layer_dict = {
            'Name': 'regular_layer',
            'LayerType': 'Pooling',
            'ParameterType': 'Pooling',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 64, 112, 112],
                'Format/Datatype': 'Row major linear FP32'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 64, 56, 56],
                'Format/Datatype': 'Row major linear FP32'
            }]
        }
        
        layer = Layer(layer_dict)
        quant_info = layer._get_quantization_info()
        assert quant_info is None
        
        tooltip = layer.tooltip()
        assert 'QUANTIZATION INFO' not in tooltip
    
    def test_combined_flash_and_quantization(self):
        """Test layer with both FlashAttention and quantization."""
        layer_dict = {
            'Name': 'quantized_flash_attention',
            'LayerType': 'Myelin',
            'ParameterType': 'Myelin',
            'TacticName': 'fmha_int8_kernel',
            'QuantizationMode': 'Implicit INT8',
            'ImplicitQuantization': True,
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major Int8 format'
            }]
        }
        
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == True
        
        quant_info = layer._get_quantization_info()
        assert quant_info is not None
        
        tooltip = layer.tooltip()
        assert 'ATTENTION INFO' in tooltip
        assert 'FlashAttention: YES' in tooltip
        assert 'QUANTIZATION INFO' in tooltip
        assert 'Mode: Implicit INT8' in tooltip
    
    def test_backward_compatibility(self):
        """Test that minimal layer dicts still work (backward compatibility)."""
        layer_dict = {
            'Name': 'minimal_layer',
            'LayerType': 'Pooling',
            'ParameterType': 'Pooling',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 64, 112, 112],
                'Format/Datatype': 'Row major linear FP32'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 64, 56, 56],
                'Format/Datatype': 'Row major linear FP32'
            }]
        }
        
        # Should not raise any exceptions
        layer = Layer(layer_dict)
        assert layer._detect_flash_attention() == False
        assert layer._get_quantization_info() is None
        
        # Tooltip should still work
        tooltip = layer.tooltip()
        assert isinstance(tooltip, str)
        assert len(tooltip) > 0
    
    def test_tooltip_format(self):
        """Test that tooltip maintains proper format."""
        layer_dict = {
            'Name': 'test_layer',
            'LayerType': 'Myelin',
            'ParameterType': 'Myelin',
            'TacticName': 'flash_attention_kernel',
            'QuantizationMode': 'Implicit INT8',
            'SomeOtherField': 'value',
            'Inputs': [{
                'Name': 'input',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major linear FP16'
            }],
            'Outputs': [{
                'Name': 'output',
                'Dimensions': [1, 512, 768],
                'Format/Datatype': 'Row major Int8 format'
            }]
        }
        
        layer = Layer(layer_dict)
        tooltip = layer.tooltip()
        
        # Check that attention info comes first
        attention_idx = tooltip.find('ATTENTION INFO')
        quant_idx = tooltip.find('QUANTIZATION INFO')
        other_idx = tooltip.find('LayerType')
        
        assert attention_idx < quant_idx < other_idx
        
        # Check that all expected fields are present
        assert 'FlashAttention: YES' in tooltip
        assert 'Mode: Implicit INT8' in tooltip
        assert 'LayerType:Myelin' in tooltip
        assert 'Name:test_layer' in tooltip
