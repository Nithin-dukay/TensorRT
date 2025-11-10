#!/usr/bin/env python3
"""
Example demonstrating the enhanced tooltip feature with FlashAttention and quantization.

This script shows how the tooltip enhancement works with realistic layer data.
"""

import json


def create_example_engine_graph():
    """Create an example engine graph with various layer types."""
    
    layers = [
        # Regular convolution layer
        {
            "Name": "Conv_0",
            "LayerType": "CaskConvolution",
            "ParameterType": "Convolution",
            "TacticName": "ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1",
            "Inputs": [{
                "Name": "input",
                "Dimensions": [1, 3, 224, 224],
                "Format/Datatype": "Row major linear FP32"
            }],
            "Outputs": [{
                "Name": "conv_output",
                "Dimensions": [1, 64, 224, 224],
                "Format/Datatype": "Row major linear FP32"
            }]
        },
        
        # Quantized convolution with implicit quantization
        {
            "Name": "Conv_1_Quantized",
            "LayerType": "CaskConvolution",
            "ParameterType": "Convolution",
            "TacticName": "sm80_xmma_fprop_implicit_gemm_interleaved_i8i8_i8i32_f32_nchw_vect_c_32kcrs_vect_c_32_nchw_vect_c_32_tilesize256x128x64",
            "QuantizationMode": "Implicit INT8",
            "ImplicitQuantization": True,
            "Inputs": [{
                "Name": "conv_output",
                "Dimensions": [1, 64, 224, 224],
                "Format/Datatype": "Row major linear FP16"
            }],
            "Outputs": [{
                "Name": "quantized_output",
                "Dimensions": [1, 128, 224, 224],
                "Format/Datatype": "Row major Int8 format"
            }]
        },
        
        # QDQ Reformat layer
        {
            "Name": "Reformat_QDQ",
            "LayerType": "Reformat",
            "ParameterType": "Reformat",
            "Origin": "QDQ",
            "TacticValue": "0x0000000000000000",
            "Inputs": [{
                "Name": "quantized_output",
                "Dimensions": [1, 128, 224, 224],
                "Format/Datatype": "Row major Int8 format"
            }],
            "Outputs": [{
                "Name": "dequantized_output",
                "Dimensions": [1, 128, 224, 224],
                "Format/Datatype": "Row major linear FP16"
            }]
        },
        
        # Myelin fused attention with FlashAttention
        {
            "Name": "Myelin_Attention_Flash",
            "LayerType": "Myelin",
            "ParameterType": "Myelin",
            "TacticName": "fused_multi_head_flash_attention_v2_fp16_128_64_kernel_sm80",
            "Metadata": "Fused attention operation with flash optimization",
            "Inputs": [{
                "Name": "query",
                "Dimensions": [1, 12, 512, 64],
                "Format/Datatype": "Row major linear FP16"
            }],
            "Outputs": [{
                "Name": "attention_output",
                "Dimensions": [1, 12, 512, 64],
                "Format/Datatype": "Row major linear FP16"
            }]
        },
        
        # Quantized FlashAttention (combined features)
        {
            "Name": "Myelin_Attention_Flash_INT8",
            "LayerType": "Myelin",
            "ParameterType": "Myelin",
            "TacticName": "fmha_int8_kernel_sm80_optimized",
            "QuantizationMode": "Implicit INT8",
            "ImplicitQuantization": True,
            "Metadata": "Quantized fused multi-head attention with flash",
            "Inputs": [{
                "Name": "query_int8",
                "Dimensions": [1, 12, 512, 64],
                "Format/Datatype": "Row major Int8 format"
            }],
            "Outputs": [{
                "Name": "attention_output_int8",
                "Dimensions": [1, 12, 512, 64],
                "Format/Datatype": "Row major Int8 format"
            }]
        },
        
        # Regular Myelin layer without FlashAttention
        {
            "Name": "Myelin_Fused_Ops",
            "LayerType": "Myelin",
            "ParameterType": "Myelin",
            "TacticName": "myelin_fused_elementwise_kernel",
            "Metadata": "Fused elementwise operations",
            "Inputs": [{
                "Name": "input_a",
                "Dimensions": [1, 768],
                "Format/Datatype": "Row major linear FP16"
            }],
            "Outputs": [{
                "Name": "output_fused",
                "Dimensions": [1, 768],
                "Format/Datatype": "Row major linear FP16"
            }]
        }
    ]
    
    return {
        "Layers": layers,
        "Bindings": ["input", "output_fused"]
    }


def print_layer_analysis(layer):
    """Print analysis of a layer showing what would appear in the tooltip."""
    print(f"\n{'='*70}")
    print(f"Layer: {layer['Name']}")
    print(f"Type: {layer['LayerType']}")
    print(f"{'='*70}")
    
    # Check FlashAttention
    tactic_name = layer.get('TacticName', '').lower()
    metadata = layer.get('Metadata', '').lower()
    layer_type = layer.get('LayerType', '').lower()
    
    has_flash = any(keyword in tactic_name for keyword in ['flash', 'fmha', 'flashattention']) or \
                any(keyword in metadata for keyword in ['flash', 'fmha', 'flashattention']) or \
                'flashattention' in layer_type
    
    if has_flash:
        print("\n🔥 FLASHATTENTION DETECTED!")
        print("   This layer uses FlashAttention optimization")
    
    # Check Quantization
    has_quant = False
    quant_details = []
    
    if 'QuantizationMode' in layer:
        has_quant = True
        quant_details.append(f"Mode: {layer['QuantizationMode']}")
    
    if 'ImplicitQuantization' in layer:
        has_quant = True
        quant_details.append(f"Implicit: {layer['ImplicitQuantization']}")
    
    if layer.get('Origin') == 'QDQ':
        has_quant = True
        quant_details.append("Type: QDQ")
    
    if has_quant:
        print("\n⚡ QUANTIZATION DETECTED!")
        for detail in quant_details:
            print(f"   {detail}")
    
    # Show what would be in tooltip
    print("\n📋 Tooltip Preview:")
    print("-" * 70)
    
    if has_flash:
        print("=== ATTENTION INFO ===")
        print("FlashAttention: YES")
        print("=====================")
    
    if has_quant:
        print("=== QUANTIZATION INFO ===")
        for detail in quant_details:
            print(detail)
        print("=========================")
    
    # Show key fields
    print(f"LayerType: {layer['LayerType']}")
    print(f"Name: {layer['Name']}")
    if 'TacticName' in layer:
        print(f"TacticName: {layer['TacticName']}")
    if 'Metadata' in layer:
        print(f"Metadata: {layer['Metadata']}")
    
    print("-" * 70)


def main():
    """Main function to demonstrate the enhanced tooltip feature."""
    
    print("=" * 70)
    print("TREx Enhanced Tooltip Feature Demonstration")
    print("=" * 70)
    print("\nThis example shows how the enhanced tooltips display FlashAttention")
    print("and quantization information for different layer types.")
    
    # Create example engine graph
    engine_graph = create_example_engine_graph()
    
    # Analyze each layer
    for layer in engine_graph["Layers"]:
        print_layer_analysis(layer)
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    
    flash_count = 0
    quant_count = 0
    combined_count = 0
    
    for layer in engine_graph["Layers"]:
        tactic_name = layer.get('TacticName', '').lower()
        metadata = layer.get('Metadata', '').lower()
        
        has_flash = any(keyword in tactic_name for keyword in ['flash', 'fmha']) or \
                    any(keyword in metadata for keyword in ['flash', 'fmha'])
        
        has_quant = 'QuantizationMode' in layer or \
                    'ImplicitQuantization' in layer or \
                    layer.get('Origin') == 'QDQ'
        
        if has_flash:
            flash_count += 1
        if has_quant:
            quant_count += 1
        if has_flash and has_quant:
            combined_count += 1
    
    print(f"\nTotal Layers: {len(engine_graph['Layers'])}")
    print(f"Layers with FlashAttention: {flash_count}")
    print(f"Layers with Quantization: {quant_count}")
    print(f"Layers with Both: {combined_count}")
    
    print("\n" + "=" * 70)
    print("✓ Enhanced tooltips provide clear visibility into:")
    print("  • FlashAttention usage in Myelin fused operations")
    print("  • Quantization modes (implicit, explicit, QDQ)")
    print("  • Combined optimizations (quantized FlashAttention)")
    print("=" * 70)
    
    # Save example to JSON file
    output_file = "example_engine_with_enhanced_features.json"
    with open(output_file, 'w') as f:
        json.dump(engine_graph, f, indent=2)
    
    print(f"\n💾 Example engine graph saved to: {output_file}")
    print("   You can load this in TREx to see the enhanced tooltips in action!")


if __name__ == '__main__':
    main()
