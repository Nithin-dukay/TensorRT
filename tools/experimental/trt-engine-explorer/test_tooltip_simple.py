#!/usr/bin/env python3
"""
Simple standalone test to verify the tooltip enhancement logic.
This test doesn't require pandas or other dependencies.
"""


def _detect_flash_attention(raw_dict):
    """Detect if this layer uses FlashAttention."""
    # Check TacticName for FlashAttention indicators
    tactic_name = raw_dict.get('TacticName', '').lower()
    if any(keyword in tactic_name for keyword in ['flash', 'fmha', 'flashattention']):
        return True
    
    # Check Metadata for FlashAttention indicators
    metadata = raw_dict.get('Metadata', '').lower()
    if any(keyword in metadata for keyword in ['flash', 'fmha', 'flashattention']):
        return True
    
    # Check LayerType for attention-specific types
    layer_type = raw_dict.get('LayerType', '').lower()
    if 'flashattention' in layer_type:
        return True
    
    return False


def _get_quantization_info(raw_dict):
    """Extract quantization mode information from the layer."""
    quant_info = {}
    
    # Check for explicit quantization mode field
    if 'QuantizationMode' in raw_dict:
        quant_info['mode'] = raw_dict['QuantizationMode']
    
    # Check for implicit quantization field
    if 'ImplicitQuantization' in raw_dict:
        quant_info['implicit'] = raw_dict['ImplicitQuantization']
    
    # Check for QDQ (Quantize-Dequantize) in Origin field
    if raw_dict.get('Origin') == 'QDQ':
        quant_info['type'] = 'QDQ'
    
    return quant_info if quant_info else None


def generate_tooltip(raw_dict):
    """Generate tooltip text with enhanced information."""
    tip = ""
    
    # Add FlashAttention information at the top if detected
    uses_flash_attention = _detect_flash_attention(raw_dict)
    if uses_flash_attention:
        tip += "=== ATTENTION INFO ===\\n"
        tip += "FlashAttention: YES\\n"
        tip += "=====================\\n"
    
    # Add quantization information if present
    quant_info = _get_quantization_info(raw_dict)
    if quant_info:
        tip += "=== QUANTIZATION INFO ===\\n"
        if 'mode' in quant_info:
            tip += f"Mode: {quant_info['mode']}\\n"
        if 'implicit' in quant_info:
            tip += f"Implicit: {quant_info['implicit']}\\n"
        if 'type' in quant_info:
            tip += f"Type: {quant_info['type']}\\n"
        tip += "=========================\\n"
    
    # Add all other layer properties
    for key, value in sorted(raw_dict.items()):
        if key not in ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
                'ParameterType', 'LayerName']:
            tip += f"{key}:{value}\\n"
    return tip


def test_flash_attention():
    """Test FlashAttention detection."""
    print("=" * 60)
    print("Test 1: FlashAttention Detection")
    print("=" * 60)
    
    # Test with FlashAttention
    layer_flash = {
        'Name': 'attention_layer_1',
        'LayerType': 'Myelin',
        'TacticName': 'fused_multi_head_flash_attention_v2',
    }
    
    detected = _detect_flash_attention(layer_flash)
    tooltip = generate_tooltip(layer_flash)
    
    print(f"\n✓ FlashAttention detected: {detected}")
    assert detected == True, "FlashAttention should be detected"
    assert "ATTENTION INFO" in tooltip, "Tooltip should contain attention info"
    assert "FlashAttention: YES" in tooltip, "Tooltip should indicate FlashAttention"
    print("✓ Tooltip contains FlashAttention information")
    
    # Test without FlashAttention
    layer_no_flash = {
        'Name': 'conv_layer',
        'LayerType': 'Convolution',
        'TacticName': 'standard_conv_kernel',
    }
    
    detected_no = _detect_flash_attention(layer_no_flash)
    tooltip_no = generate_tooltip(layer_no_flash)
    
    print(f"✓ No FlashAttention detected: {not detected_no}")
    assert detected_no == False, "FlashAttention should not be detected"
    assert "ATTENTION INFO" not in tooltip_no, "Tooltip should not contain attention info"
    print("✓ Tooltip does not contain FlashAttention information")


def test_quantization():
    """Test quantization detection."""
    print("\n" + "=" * 60)
    print("Test 2: Quantization Detection")
    print("=" * 60)
    
    # Test with quantization mode
    layer_quant = {
        'Name': 'quantized_conv',
        'LayerType': 'Convolution',
        'QuantizationMode': 'Implicit INT8',
        'ImplicitQuantization': True,
    }
    
    quant_info = _get_quantization_info(layer_quant)
    tooltip = generate_tooltip(layer_quant)
    
    print(f"\n✓ Quantization detected: {quant_info is not None}")
    assert quant_info is not None, "Quantization should be detected"
    assert 'mode' in quant_info, "Quantization mode should be present"
    assert quant_info['mode'] == 'Implicit INT8', "Quantization mode should match"
    assert "QUANTIZATION INFO" in tooltip, "Tooltip should contain quantization info"
    assert "Mode: Implicit INT8" in tooltip, "Tooltip should show quantization mode"
    print("✓ Tooltip contains quantization information")
    
    # Test with QDQ
    layer_qdq = {
        'Name': 'reformat_qdq',
        'LayerType': 'Reformat',
        'Origin': 'QDQ',
    }
    
    quant_info_qdq = _get_quantization_info(layer_qdq)
    tooltip_qdq = generate_tooltip(layer_qdq)
    
    print("✓ QDQ quantization detected")
    assert quant_info_qdq is not None, "QDQ should be detected"
    assert 'type' in quant_info_qdq, "QDQ type should be present"
    assert "Type: QDQ" in tooltip_qdq, "Tooltip should show QDQ type"
    print("✓ Tooltip contains QDQ information")


def test_combined():
    """Test combined FlashAttention and quantization."""
    print("\n" + "=" * 60)
    print("Test 3: Combined Features")
    print("=" * 60)
    
    layer_combined = {
        'Name': 'quantized_flash_attention',
        'LayerType': 'Myelin',
        'TacticName': 'fmha_int8_kernel',
        'QuantizationMode': 'Implicit INT8',
        'Metadata': 'Fused attention',
    }
    
    flash_detected = _detect_flash_attention(layer_combined)
    quant_info = _get_quantization_info(layer_combined)
    tooltip = generate_tooltip(layer_combined)
    
    print(f"\n✓ FlashAttention detected: {flash_detected}")
    print(f"✓ Quantization detected: {quant_info is not None}")
    
    assert flash_detected == True, "FlashAttention should be detected"
    assert quant_info is not None, "Quantization should be detected"
    assert "ATTENTION INFO" in tooltip, "Tooltip should contain attention info"
    assert "QUANTIZATION INFO" in tooltip, "Tooltip should contain quantization info"
    
    print("✓ Tooltip contains both FlashAttention and quantization information")
    print("\nSample tooltip output:")
    print("-" * 60)
    print(tooltip.replace('\\n', '\n'))
    print("-" * 60)


def test_backward_compatibility():
    """Test backward compatibility with minimal layer dict."""
    print("\n" + "=" * 60)
    print("Test 4: Backward Compatibility")
    print("=" * 60)
    
    layer_minimal = {
        'Name': 'simple_layer',
        'LayerType': 'Pooling',
    }
    
    try:
        flash_detected = _detect_flash_attention(layer_minimal)
        quant_info = _get_quantization_info(layer_minimal)
        tooltip = generate_tooltip(layer_minimal)
        
        print("\n✓ No errors with minimal layer dict")
        print(f"✓ FlashAttention detected: {flash_detected}")
        print(f"✓ Quantization detected: {quant_info is not None}")
        assert flash_detected == False, "Should not detect FlashAttention"
        assert quant_info is None, "Should not detect quantization"
        print("✓ Backward compatibility maintained")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        raise


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("TREx Tooltip Enhancement Test Suite")
    print("=" * 60)
    
    try:
        test_flash_attention()
        test_quantization()
        test_combined()
        test_backward_compatibility()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
        print("\nSummary:")
        print("- FlashAttention detection: Working")
        print("- Quantization detection: Working")
        print("- Combined features: Working")
        print("- Backward compatibility: Working")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
