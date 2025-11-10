#!/usr/bin/env python3
"""
Test script for enhanced layer tooltip functionality.
Tests the new Myelin, FlashAttention, and quantization detection features.
"""

import sys
import json
sys.path.insert(0, '/vercel/sandbox/tools/experimental/trt-engine-explorer')

from trex.layer import Layer

def test_myelin_layer():
    """Test Myelin layer detection and tooltip."""
    print("=" * 80)
    print("TEST 1: Myelin Layer Detection")
    print("=" * 80)
    
    myelin_layer_data = {
        'Name': 'myelin_attention_fusion',
        'LayerType': 'Myelin',
        'ParameterType': 'Attention',
        'TacticName': 'sm80_xmma_fmha_fp16_128x64x32',
        'Origin': 'USER',
        'Inputs': [{
            'Name': 'input_0',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'Row major linear FP16 format'
        }],
        'Outputs': [{
            'Name': 'output_0',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'Row major linear FP16 format'
        }]
    }
    
    layer = Layer(myelin_layer_data)
    print(f"Is Myelin Layer: {layer._is_myelin_layer()}")
    print(f"Is Attention Layer: {layer._is_attention_layer()}")
    print(f"Fusion Type: {layer._detect_fusion_type()}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

def test_attention_layer():
    """Test attention layer detection."""
    print("=" * 80)
    print("TEST 2: Attention Layer Detection (MatMul)")
    print("=" * 80)
    
    attention_layer_data = {
        'Name': 'query_key_matmul',
        'LayerType': 'MatrixMultiply',
        'ParameterType': 'MatrixMultiply',
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16_nhwckrsc_nhwc_tilesize256x64x32',
        'Origin': 'USER',
        'Inputs': [
            {
                'Name': 'query',
                'Dimensions': [1, 12, 128, 64],
                'Format/Datatype': 'Row major linear FP16 format'
            },
            {
                'Name': 'key',
                'Dimensions': [1, 12, 128, 64],
                'Format/Datatype': 'Row major linear FP16 format'
            }
        ],
        'Outputs': [{
            'Name': 'attention_scores',
            'Dimensions': [1, 12, 128, 128],
            'Format/Datatype': 'Row major linear FP16 format'
        }]
    }
    
    layer = Layer(attention_layer_data)
    print(f"Is Attention Layer: {layer._is_attention_layer()}")
    print(f"Fusion Type: {layer._detect_fusion_type()}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

def test_quantized_layer():
    """Test quantization detection."""
    print("=" * 80)
    print("TEST 3: Quantized Layer (INT8)")
    print("=" * 80)
    
    quantized_layer_data = {
        'Name': 'conv_int8',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticName': 'ampere_fp32_icudnn_int8x4_128x64_relu_medium_nn_v1',
        'Origin': 'USER',
        'Activation': 'RELU',
        'Weights': {
            'Type': 'Int8',
            'Count': 9408
        },
        'Bias': {
            'Type': 'Float',
            'Count': 64
        },
        'Inputs': [{
            'Name': 'input_0',
            'Dimensions': [1, 3, 224, 224],
            'Format/Datatype': 'Four wide channel vectorized row major Int8 format'
        }],
        'Outputs': [{
            'Name': 'output_0',
            'Dimensions': [1, 64, 112, 112],
            'Format/Datatype': 'Row major linear FP32'
        }]
    }
    
    layer = Layer(quantized_layer_data)
    print(f"Fusion Type: {layer._detect_fusion_type()}")
    quant_info = layer._get_quantization_info()
    print(f"Quantization Info: {quant_info}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

def test_qdq_layer():
    """Test explicit QDQ quantization detection."""
    print("=" * 80)
    print("TEST 4: Explicit QDQ Layer")
    print("=" * 80)
    
    qdq_layer_data = {
        'Name': 'QuantizeLinear_2',
        'LayerType': 'Reformat',
        'ParameterType': 'Reformat',
        'Origin': 'QDQ',
        'Inputs': [{
            'Name': 'input_fp32',
            'Dimensions': [1, 64, 112, 112],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output_int8',
            'Dimensions': [1, 64, 112, 112],
            'Format/Datatype': 'Row major Int8 format'
        }]
    }
    
    layer = Layer(qdq_layer_data)
    quant_info = layer._get_quantization_info()
    print(f"Quantization Info: {quant_info}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

def test_flash_attention():
    """Test FlashAttention detection."""
    print("=" * 80)
    print("TEST 5: FlashAttention Detection")
    print("=" * 80)
    
    flash_attention_data = {
        'Name': 'flash_attention_layer',
        'LayerType': 'kgen',
        'ParameterType': 'Attention',
        'TacticName': 'sm90_flash_attention_fp16_tilesize128x128x64',
        'Origin': 'USER',
        'Inputs': [
            {
                'Name': 'query',
                'Dimensions': [1, 12, 128, 64],
                'Format/Datatype': 'Row major linear FP16 format'
            },
            {
                'Name': 'key',
                'Dimensions': [1, 12, 128, 64],
                'Format/Datatype': 'Row major linear FP16 format'
            },
            {
                'Name': 'value',
                'Dimensions': [1, 12, 128, 64],
                'Format/Datatype': 'Row major linear FP16 format'
            }
        ],
        'Outputs': [{
            'Name': 'attention_output',
            'Dimensions': [1, 12, 128, 64],
            'Format/Datatype': 'Row major linear FP16 format'
        }]
    }
    
    layer = Layer(flash_attention_data)
    print(f"Is Myelin Layer: {layer._is_myelin_layer()}")
    print(f"Is Attention Layer: {layer._is_attention_layer()}")
    print(f"Fusion Type: {layer._detect_fusion_type()}")
    tactic_info = layer._parse_tactic_name()
    print(f"Tactic Info: {tactic_info}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

def test_regular_layer():
    """Test regular layer (backward compatibility)."""
    print("=" * 80)
    print("TEST 6: Regular Layer (Backward Compatibility)")
    print("=" * 80)
    
    regular_layer_data = {
        'Name': 'conv1',
        'LayerType': 'CaskConvolution',
        'ParameterType': 'Convolution',
        'TacticValue': '0x123456789abcdef0',
        'Origin': 'USER',
        'Kernel': [3, 3],
        'Stride': [1, 1],
        'Inputs': [{
            'Name': 'input_0',
            'Dimensions': [1, 3, 224, 224],
            'Format/Datatype': 'Row major linear FP32'
        }],
        'Outputs': [{
            'Name': 'output_0',
            'Dimensions': [1, 64, 224, 224],
            'Format/Datatype': 'Row major linear FP32'
        }]
    }
    
    layer = Layer(regular_layer_data)
    print(f"Is Myelin Layer: {layer._is_myelin_layer()}")
    print(f"Is Attention Layer: {layer._is_attention_layer()}")
    print(f"Fusion Type: {layer._detect_fusion_type()}")
    print("\nTooltip:")
    print(layer.tooltip().replace('\\n', '\n'))
    print()

if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("TESTING ENHANCED LAYER TOOLTIP FUNCTIONALITY")
    print("=" * 80 + "\n")
    
    try:
        test_myelin_layer()
        test_attention_layer()
        test_quantized_layer()
        test_qdq_layer()
        test_flash_attention()
        test_regular_layer()
        
        print("=" * 80)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
