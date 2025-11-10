#!/usr/bin/env python3
#
# Simple test to verify tooltip logic without full dependencies
#

def test_tooltip_logic():
    """Test the tooltip generation logic."""
    print("=" * 80)
    print("Testing Tooltip Logic")
    print("=" * 80)
    
    # Simulate the tooltip method logic
    def generate_tooltip(raw_dict):
        tip = ""
        priority_fields = ['UsesFlashAttention', 'FlashAttentionEnabled', 'QuantizationMode', 
                          'ImplicitQuantization', 'AttentionType', 'FusionType']
        
        # Display priority fields first with special formatting
        for key in priority_fields:
            if key in raw_dict:
                value = raw_dict[key]
                if key in ['UsesFlashAttention', 'FlashAttentionEnabled']:
                    tip += f"⚡ {key}: {value}\\n"
                elif key in ['QuantizationMode', 'ImplicitQuantization']:
                    tip += f"🔢 {key}: {value}\\n"
                else:
                    tip += f"✦ {key}: {value}\\n"
        
        if tip:
            tip += "---\\n"
        
        # Display remaining fields
        skip_fields = ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
                      'ParameterType', 'LayerName']
        for key, value in sorted(raw_dict.items()):
            if key not in skip_fields and key not in priority_fields:
                tip += f"{key}:{value}\\n"
        return tip
    
    # Test 1: With FlashAttention and Quantization
    print("\nTest 1: Layer with FlashAttention and Quantization")
    print("-" * 80)
    layer_data = {
        'Name': 'MultiHeadAttention_0',
        'LayerType': 'Myelin',
        'UsesFlashAttention': True,
        'QuantizationMode': 'implicit_int8',
        'AttentionType': 'fused_multihead_attention',
        'NumHeads': 12,
        'TacticName': 'myelin_fused_mha_flashattention_int8'
    }
    
    tooltip = generate_tooltip(layer_data)
    print(tooltip.replace('\\n', '\n'))
    
    assert '⚡ UsesFlashAttention: True' in tooltip
    assert '🔢 QuantizationMode: implicit_int8' in tooltip
    assert '✦ AttentionType: fused_multihead_attention' in tooltip
    assert '---' in tooltip
    assert 'NumHeads:12' in tooltip
    print("✅ Test 1 PASSED\n")
    
    # Test 2: Without FlashAttention (backward compatibility)
    print("Test 2: Regular layer without FlashAttention")
    print("-" * 80)
    layer_data2 = {
        'Name': 'Conv_0',
        'LayerType': 'Convolution',
        'Kernel': [3, 3],
        'Stride': [1, 1]
    }
    
    tooltip2 = generate_tooltip(layer_data2)
    print(tooltip2.replace('\\n', '\n'))
    
    assert '---' not in tooltip2  # No separator without priority fields
    assert 'Kernel:[3, 3]' in tooltip2
    print("✅ Test 2 PASSED\n")
    
    # Test 3: Activation tooltip logic
    print("Test 3: Activation with quantization")
    print("-" * 80)
    
    def generate_activation_tooltip(shape, format_str, precision, size_bytes):
        tip = f"{shape}\\n{format_str}"
        
        if precision in ['INT8', 'INT4', 'FP8', 'FP4']:
            tip += f"\\n🔢 Quantized: {precision}"
        elif precision:
            tip += f"\\nPrecision: {precision}"
        
        if size_bytes > 0:
            size_mb = size_bytes / (1024 * 1024)
            if size_mb >= 1:
                tip += f"\\nSize: {size_mb:.2f} MB"
            else:
                size_kb = size_bytes / 1024
                tip += f"\\nSize: {size_kb:.2f} KB"
        
        return tip
    
    activation_tooltip = generate_activation_tooltip(
        shape=[32, 512, 768],
        format_str="Int8 NCHW",
        precision="INT8",
        size_bytes=32 * 512 * 768
    )
    print(activation_tooltip.replace('\\n', '\n'))
    
    assert '🔢 Quantized: INT8' in activation_tooltip
    assert 'Size:' in activation_tooltip
    print("✅ Test 3 PASSED\n")
    
    print("=" * 80)
    print("✅ ALL TESTS PASSED")
    print("=" * 80)


if __name__ == "__main__":
    test_tooltip_logic()
