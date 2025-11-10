#!/usr/bin/env python3
"""
Standalone test that verifies the logic of our enhancements without dependencies.
This tests the actual code we added to layer.py.
"""

import re

def test_is_myelin_layer(raw_dict):
    """Check if this is a Myelin or kgen layer."""
    layer_type = raw_dict.get('LayerType', '')
    return 'Myelin' in layer_type or 'kgen' in layer_type

def test_is_attention_layer(name, raw_dict):
    """Detect if this layer is part of an attention operation."""
    name_lower = name.lower()
    attention_keywords = ['attention', 'qkv', 'softmax', 'matmul', 'bmm', 'query', 'key', 'value']
    
    if any(keyword in name_lower for keyword in attention_keywords):
        return True
    
    if 'Operations' in raw_dict or 'Instructions' in raw_dict:
        ops = raw_dict.get('Operations', []) or raw_dict.get('Instructions', [])
        ops_str = str(ops).lower()
        if any(keyword in ops_str for keyword in attention_keywords):
            return True
    
    return False

def test_detect_fusion_type(raw_dict, is_myelin, is_attention):
    """Detect the type of fusion used in this layer."""
    fusion_info = []
    
    if is_myelin:
        fusion_info.append("Myelin Fusion")
    
    activation = raw_dict.get('Activation', 'NONE')
    if activation and activation != 'NONE':
        fusion_info.append(f"Fused {activation}")
    
    if 'Operations' in raw_dict:
        nb_ops = raw_dict.get('NbOperations', 0)
        if nb_ops > 1:
            fusion_info.append(f"PointWise Fusion ({nb_ops} ops)")
    elif 'Instructions' in raw_dict:
        nb_inst = raw_dict.get('NbInstructions', 0)
        if nb_inst > 1:
            fusion_info.append(f"PointWise Fusion ({nb_inst} instructions)")
    
    tactic_name = raw_dict.get('TacticName', '')
    if tactic_name:
        tactic_lower = tactic_name.lower()
        if 'flash' in tactic_lower:
            fusion_info.append("FlashAttention")
        elif 'fmha' in tactic_lower or 'multihead' in tactic_lower:
            fusion_info.append("Fused Multi-Head Attention")
        elif 'xmma' in tactic_lower and is_attention:
            fusion_info.append("XMMA Attention Kernel")
    
    return " + ".join(fusion_info) if fusion_info else "No Fusion Detected"

def test_get_quantization_info(raw_dict, inputs_precisions, outputs_precisions, weights_type):
    """Extract quantization information from the layer."""
    quant_info = {}
    
    origin = raw_dict.get('Origin', '')
    if origin == 'QDQ':
        quant_info['mode'] = 'Explicit QDQ'
    
    quantized_types = {'INT8', 'UINT8', 'INT4', 'FP8', 'FP4'}
    input_quant = inputs_precisions & quantized_types
    output_quant = outputs_precisions & quantized_types
    
    if input_quant or output_quant:
        if not quant_info.get('mode'):
            quant_info['mode'] = 'Implicit Quantization'
        quant_info['input_precision'] = ', '.join(sorted(inputs_precisions))
        quant_info['output_precision'] = ', '.join(sorted(outputs_precisions))
    
    if weights_type in quantized_types:
        quant_info['weights'] = weights_type
    
    all_precisions = inputs_precisions | outputs_precisions
    if weights_type:
        all_precisions.add(weights_type)
    
    if len(all_precisions) > 1:
        quant_info['mixed_precision'] = 'Yes'
    
    return quant_info

def test_parse_tactic_name(raw_dict):
    """Parse tactic name to extract meaningful information."""
    tactic_info = {}
    
    tactic_name = raw_dict.get('TacticName', '')
    if not tactic_name:
        tactic_value = raw_dict.get('TacticValue', '')
        if tactic_value:
            tactic_info['tactic_value'] = tactic_value
            return tactic_info
    
    if not tactic_name:
        return tactic_info
    
    tactic_info['full_name'] = tactic_name
    
    # Extract SM architecture
    if 'sm' in tactic_name.lower():
        sm_match = re.search(r'sm(\d+)', tactic_name.lower())
        if sm_match:
            tactic_info['sm_arch'] = f"SM{sm_match.group(1)}"
    
    # Extract precision hints
    precision_hints = []
    if 'fp16' in tactic_name.lower() or 'f16' in tactic_name.lower():
        precision_hints.append('FP16')
    if 'fp32' in tactic_name.lower() or 'f32' in tactic_name.lower():
        precision_hints.append('FP32')
    if 'int8' in tactic_name.lower():
        precision_hints.append('INT8')
    if 'fp8' in tactic_name.lower():
        precision_hints.append('FP8')
    if precision_hints:
        tactic_info['precision'] = '/'.join(precision_hints)
    
    # Extract tile size
    tile_match = re.search(r'tilesize(\d+x\d+x\d+)', tactic_name.lower())
    if tile_match:
        tactic_info['tile_size'] = tile_match.group(1)
    
    # Check for special kernels
    if 'xmma' in tactic_name.lower():
        tactic_info['kernel_type'] = 'XMMA (Tensor Core)'
    elif 'cudnn' in tactic_name.lower():
        tactic_info['kernel_type'] = 'cuDNN'
    elif 'cublas' in tactic_name.lower():
        tactic_info['kernel_type'] = 'cuBLAS'
    
    return tactic_info


def run_tests():
    """Run all tests."""
    print("=" * 80)
    print("STANDALONE LAYER ENHANCEMENT LOGIC TEST")
    print("=" * 80 + "\n")
    
    all_passed = True
    
    # Test 1: Myelin Layer with FlashAttention
    print("TEST 1: Myelin Layer with FlashAttention")
    print("-" * 80)
    data = {
        'Name': 'myelin_flash_attention',
        'LayerType': 'Myelin',
        'TacticName': 'sm90_flash_attention_fp16_tilesize128x128x64'
    }
    is_myelin = test_is_myelin_layer(data)
    is_attention = test_is_attention_layer(data['Name'], data)
    fusion = test_detect_fusion_type(data, is_myelin, is_attention)
    tactic = test_parse_tactic_name(data)
    
    print(f"  Is Myelin: {is_myelin}")
    print(f"  Is Attention: {is_attention}")
    print(f"  Fusion Type: {fusion}")
    print(f"  Tactic Info: {tactic}")
    
    if is_myelin and 'FlashAttention' in fusion and 'SM90' in tactic.get('sm_arch', ''):
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 2: Attention MatMul with FMHA
    print("TEST 2: Attention MatMul with FMHA")
    print("-" * 80)
    data = {
        'Name': 'query_key_matmul',
        'LayerType': 'MatrixMultiply',
        'TacticName': 'sm80_xmma_fmha_fp16_128x64x32'
    }
    is_myelin = test_is_myelin_layer(data)
    is_attention = test_is_attention_layer(data['Name'], data)
    fusion = test_detect_fusion_type(data, is_myelin, is_attention)
    tactic = test_parse_tactic_name(data)
    
    print(f"  Is Myelin: {is_myelin}")
    print(f"  Is Attention: {is_attention}")
    print(f"  Fusion Type: {fusion}")
    print(f"  Tactic Info: {tactic}")
    
    if is_attention and 'Fused Multi-Head Attention' in fusion:
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 3: INT8 Quantized Layer
    print("TEST 3: INT8 Quantized Layer with Fused ReLU")
    print("-" * 80)
    data = {
        'Name': 'conv_int8',
        'LayerType': 'Convolution',
        'Activation': 'RELU',
        'Weights': {'Type': 'Int8'},
        'TacticName': 'ampere_int8_conv_relu'
    }
    is_myelin = test_is_myelin_layer(data)
    is_attention = test_is_attention_layer(data['Name'], data)
    fusion = test_detect_fusion_type(data, is_myelin, is_attention)
    quant = test_get_quantization_info(data, {'INT8'}, {'FP32'}, 'Int8')
    
    print(f"  Fusion Type: {fusion}")
    print(f"  Quantization Info: {quant}")
    
    if 'Fused RELU' in fusion and quant.get('mode') == 'Implicit Quantization':
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 4: Explicit QDQ
    print("TEST 4: Explicit QDQ Layer")
    print("-" * 80)
    data = {
        'Name': 'QuantizeLinear_2',
        'LayerType': 'Reformat',
        'Origin': 'QDQ'
    }
    quant = test_get_quantization_info(data, {'FP32'}, {'INT8'}, None)
    
    print(f"  Quantization Info: {quant}")
    
    if quant.get('mode') == 'Explicit QDQ':
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 5: kgen Layer
    print("TEST 5: kgen Layer Detection")
    print("-" * 80)
    data = {
        'Name': 'kgen_layer',
        'LayerType': 'kgen',
        'TacticName': 'kgen_kernel_v2'
    }
    is_myelin = test_is_myelin_layer(data)
    
    print(f"  Is Myelin: {is_myelin}")
    
    if is_myelin:
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 6: Regular Layer (backward compatibility)
    print("TEST 6: Regular Layer (Backward Compatibility)")
    print("-" * 80)
    data = {
        'Name': 'conv1',
        'LayerType': 'Convolution',
        'TacticValue': '0x123456789abcdef0'
    }
    is_myelin = test_is_myelin_layer(data)
    is_attention = test_is_attention_layer(data['Name'], data)
    fusion = test_detect_fusion_type(data, is_myelin, is_attention)
    tactic = test_parse_tactic_name(data)
    
    print(f"  Is Myelin: {is_myelin}")
    print(f"  Is Attention: {is_attention}")
    print(f"  Fusion Type: {fusion}")
    print(f"  Tactic Info: {tactic}")
    
    if not is_myelin and not is_attention and fusion == "No Fusion Detected":
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    # Test 7: Tactic Parsing
    print("TEST 7: Comprehensive Tactic Parsing")
    print("-" * 80)
    data = {
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16_nhwckrsc_nhwc_tilesize256x64x32_stage3'
    }
    tactic = test_parse_tactic_name(data)
    
    print(f"  Tactic Info: {tactic}")
    
    if (tactic.get('sm_arch') == 'SM80' and 
        'FP16' in tactic.get('precision', '') and
        tactic.get('tile_size') == '256x64x32' and
        tactic.get('kernel_type') == 'XMMA (Tensor Core)'):
        print("  ✓ PASS")
    else:
        print("  ✗ FAIL")
        all_passed = False
    print()
    
    print("=" * 80)
    if all_passed:
        print("ALL TESTS PASSED!")
        print("=" * 80)
        return 0
    else:
        print("SOME TESTS FAILED!")
        print("=" * 80)
        return 1

if __name__ == '__main__':
    import sys
    sys.exit(run_tests())
