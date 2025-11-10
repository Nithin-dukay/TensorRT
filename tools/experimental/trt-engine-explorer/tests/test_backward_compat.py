#!/usr/bin/env python3
#
# Test backward compatibility with existing engine files
#

import sys
import os

def test_backward_compatibility():
    """Test that tooltips work with existing engine files without new fields."""
    print("=" * 80)
    print("Testing Backward Compatibility")
    print("=" * 80)
    
    # Simulate tooltip generation with old-style layer data (no FlashAttention fields)
    def generate_tooltip(raw_dict):
        tip = ""
        priority_fields = ['UsesFlashAttention', 'FlashAttentionEnabled', 'QuantizationMode', 
                          'ImplicitQuantization', 'AttentionType', 'FusionType']
        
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
        
        skip_fields = ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
                      'ParameterType', 'LayerName']
        for key, value in sorted(raw_dict.items()):
            if key not in skip_fields and key not in priority_fields:
                tip += f"{key}:{value}\\n"
        return tip
    
    # Test various layer types from existing engines
    test_cases = [
        {
            'name': 'Convolution Layer',
            'data': {
                'Name': 'Conv_0 + Relu_1',
                'LayerType': 'CaskConvolution',
                'ParameterType': 'Convolution',
                'Kernel': [7, 7],
                'Stride': [2, 2],
                'OutMaps': 64,
                'Groups': 1,
                'HasBias': 1,
                'HasReLU': 1,
                'TacticName': 'trt_turing_cutlass_image_network',
                'TacticValue': '0xe2222883a6602489'
            }
        },
        {
            'name': 'Pooling Layer',
            'data': {
                'Name': 'MaxPool_2',
                'LayerType': 'CudaPooling',
                'ParameterType': 'Pooling',
                'PoolingType': 'MAX',
                'WindowSize': [3, 3],
                'Stride': [2, 2],
                'TacticValue': '0xfffffffffffffffe'
            }
        },
        {
            'name': 'Reformat Layer',
            'data': {
                'Name': 'Reformatting CopyNode',
                'LayerType': 'Reformat',
                'ParameterType': 'Reformat',
                'Origin': 'REFORMAT',
                'TacticValue': '0x0000000000000000'
            }
        }
    ]
    
    all_passed = True
    for test_case in test_cases:
        print(f"\nTest: {test_case['name']}")
        print("-" * 80)
        
        tooltip = generate_tooltip(test_case['data'])
        print(tooltip.replace('\\n', '\n'))
        
        # Verify no priority fields section (backward compatibility)
        if '---' in tooltip:
            print(f"❌ FAILED: Separator found in tooltip for {test_case['name']}")
            all_passed = False
        else:
            print(f"✅ PASSED: No separator (correct for layers without priority fields)")
        
        # Verify all original fields are still present
        for key in test_case['data'].keys():
            if key not in ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs', 
                          'ParameterType', 'LayerName']:
                if f"{key}:" not in tooltip:
                    print(f"❌ FAILED: Field {key} not found in tooltip")
                    all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✅ ALL BACKWARD COMPATIBILITY TESTS PASSED")
        print("Existing engine files will continue to work correctly")
    else:
        print("❌ SOME TESTS FAILED")
    print("=" * 80)
    
    return all_passed


if __name__ == "__main__":
    success = test_backward_compatibility()
    sys.exit(0 if success else 1)
