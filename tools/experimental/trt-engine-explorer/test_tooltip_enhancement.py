#!/usr/bin/env python3
"""
Test script to verify FlashAttention and quantization information in tooltips.
"""

import sys
import os

# Add the trex module to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trex.layer import Layer
from trex.activations import Activation


def test_flash_attention_detection():
    """Test FlashAttention detection in tooltips."""
    print("=" * 60)
    print("Test 1: FlashAttention Detection")
    print("=" * 60)
    
    # Test case 1: Layer with FlashAttention in TacticName
    layer_dict_flash = {
        'Name': 'attention_layer_1',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'fused_multi_head_flash_attention_v2',
        'Inputs': [{
            'Name': 'input_tensor',
            'Dimensions': [1, 512, 768],
            'Format/Datatype': 'Row major linear FP16'
        }],
        'Outputs': [{
            'Name': 'output_tensor',
            'Dimensions': [1, 512, 768],
            'Format/Datatype': 'Row major linear FP16'
        }]
    }
    
    layer_flash = Layer(layer_dict_flash)
    tooltip_flash = layer_flash.tooltip()
    
    print("\nLayer with FlashAttention:")
    print(f"Layer Name: {layer_flash.name}")
    print(f"FlashAttention Detected: {layer_flash._detect_flash_attention()}")
    print("\nTooltip content:")
    print(tooltip_flash.replace('\\n', '\n'))
    
    # Test case 2: Layer without FlashAttention
    layer_dict_no_flash = {
        'Name': 'conv_layer_1',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'TacticName': 'standard_conv_kernel',
        'Inputs': [{
            'Name': 'input_tensor',
            'Dimensions': [1, 3, 224, 224],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output_tensor',
            'Dimensions': [1, 64, 224, 224],
            'Format/Datatype': 'Row major linear FP32'
        }]
    }
    
    layer_no_flash = Layer(layer_dict_no_flash)
    tooltip_no_flash = layer_no_flash.tooltip()
    
    print("\n" + "-" * 60)
    print("\nLayer without FlashAttention:")
    print(f"Layer Name: {layer_no_flash.name}")
    print(f"FlashAttention Detected: {layer_no_flash._detect_flash_attention()}")
    print("\nTooltip content:")
    print(tooltip_no_flash.replace('\\n', '\n'))


def test_quantization_detection():
    """Test quantization information in tooltips."""
    print("\n" + "=" * 60)
    print("Test 2: Quantization Detection")
    print("=" * 60)
    
    # Test case 1: Layer with explicit quantization mode
    layer_dict_quant = {
        'Name': 'quantized_conv',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'QuantizationMode': 'Implicit INT8',
        'ImplicitQuantization': True,
        'Inputs': [{
            'Name': 'input_tensor',
            'Dimensions': [1, 64, 56, 56],
            'Format/Datatype': 'Row major linear FP16'
        }],
        'Outputs': [{
            'Name': 'output_tensor',
            'Dimensions': [1, 128, 56, 56],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer_quant = Layer(layer_dict_quant)
    tooltip_quant = layer_quant.tooltip()
    quant_info = layer_quant._get_quantization_info()
    
    print("\nLayer with Quantization:")
    print(f"Layer Name: {layer_quant.name}")
    print(f"Quantization Info: {quant_info}")
    print("\nTooltip content:")
    print(tooltip_quant.replace('\\n', '\n'))
    
    # Test case 2: Layer with QDQ origin
    layer_dict_qdq = {
        'Name': 'reformat_qdq',
        'LayerType': 'Reformat',
        'ParameterType': 'Reformat',
        'Origin': 'QDQ',
        'Inputs': [{
            'Name': 'input_tensor',
            'Dimensions': [1, 128, 28, 28],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output_tensor',
            'Dimensions': [1, 128, 28, 28],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer_qdq = Layer(layer_dict_qdq)
    tooltip_qdq = layer_qdq.tooltip()
    quant_info_qdq = layer_qdq._get_quantization_info()
    
    print("\n" + "-" * 60)
    print("\nLayer with QDQ:")
    print(f"Layer Name: {layer_qdq.name}")
    print(f"Quantization Info: {quant_info_qdq}")
    print("\nTooltip content:")
    print(tooltip_qdq.replace('\\n', '\n'))


def test_combined_features():
    """Test layer with both FlashAttention and quantization."""
    print("\n" + "=" * 60)
    print("Test 3: Combined FlashAttention + Quantization")
    print("=" * 60)
    
    layer_dict_combined = {
        'Name': 'quantized_flash_attention',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'fmha_int8_kernel',
        'QuantizationMode': 'Implicit INT8',
        'Metadata': 'Fused attention with flash optimization',
        'Inputs': [{
            'Name': 'input_tensor',
            'Dimensions': [1, 512, 768],
            'Format/Datatype': 'Row major linear FP16'
        }],
        'Outputs': [{
            'Name': 'output_tensor',
            'Dimensions': [1, 512, 768],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer_combined = Layer(layer_dict_combined)
    tooltip_combined = layer_combined.tooltip()
    
    print("\nLayer with both FlashAttention and Quantization:")
    print(f"Layer Name: {layer_combined.name}")
    print(f"FlashAttention Detected: {layer_combined._detect_flash_attention()}")
    print(f"Quantization Info: {layer_combined._get_quantization_info()}")
    print("\nTooltip content:")
    print(tooltip_combined.replace('\\n', '\n'))


def test_backward_compatibility():
    """Test that existing layers without new fields still work."""
    print("\n" + "=" * 60)
    print("Test 4: Backward Compatibility")
    print("=" * 60)
    
    # Minimal layer dict (like older TensorRT versions)
    layer_dict_minimal = {
        'Name': 'simple_layer',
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
    
    layer_minimal = Layer(layer_dict_minimal)
    tooltip_minimal = layer_minimal.tooltip()
    
    print("\nMinimal layer (backward compatibility):")
    print(f"Layer Name: {layer_minimal.name}")
    print(f"FlashAttention Detected: {layer_minimal._detect_flash_attention()}")
    print(f"Quantization Info: {layer_minimal._get_quantization_info()}")
    print("\nTooltip content:")
    print(tooltip_minimal.replace('\\n', '\n'))
    print("\n✓ Backward compatibility maintained - no errors with minimal layer dict")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("TREx Tooltip Enhancement Test Suite")
    print("Testing FlashAttention and Quantization Detection")
    print("=" * 60)
    
    try:
        test_flash_attention_detection()
        test_quantization_detection()
        test_combined_features()
        test_backward_compatibility()
        
        print("\n" + "=" * 60)
        print("✓ All tests completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
