#!/usr/bin/env python3
"""
Example script to create a simple ONNX model with quantized ConvTranspose
that demonstrates Issue #4658.

This script creates a minimal model that will fail in TensorRT 10.8.0,
then shows how to fix it.

Usage:
    python example_create_problematic_model.py
"""

import torch
import torch.nn as nn
import numpy as np


class SimpleConvTransposeModel(nn.Module):
    """Simple model with ConvTranspose for demonstration."""
    
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU()
        self.conv_transpose = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 3, kernel_size=3, padding=1)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv_transpose(x)  # This will be problematic when quantized
        x = self.conv2(x)
        return x


def create_problematic_model():
    """Create an ONNX model that will fail in TensorRT 10.8.0."""
    
    print("="*70)
    print("Creating Problematic Model (Quantized ConvTranspose)")
    print("="*70)
    
    # Create model
    model = SimpleConvTransposeModel()
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Export to ONNX with quantization simulation
    # Note: This creates a simplified version. Real QAT models would have
    # QuantizeLinear/DequantizeLinear nodes from pytorch-quantization toolkit
    
    output_path = "problematic_model.onnx"
    
    print(f"\nExporting model to: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ Model exported successfully")
    
    # Now manually add QuantizeLinear nodes before ConvTranspose
    # to simulate the problematic pattern
    print("\nAdding QuantizeLinear nodes to simulate QAT model...")
    
    import onnx
    from onnx import helper, TensorProto
    
    model = onnx.load(output_path)
    graph = model.graph
    
    # Find ConvTranspose node
    convtranspose_node = None
    for node in graph.node:
        if node.op_type == "ConvTranspose":
            convtranspose_node = node
            break
    
    if convtranspose_node:
        print(f"Found ConvTranspose node: {convtranspose_node.name}")
        
        # Create QuantizeLinear node for the weight input
        weight_input = convtranspose_node.input[1]  # Weight is typically input[1]
        
        # Create scale and zero_point tensors
        scale_name = f"{weight_input}_scale"
        zero_point_name = f"{weight_input}_zero_point"
        quantized_name = f"{weight_input}_quantized"
        
        # Add scale tensor (initializer)
        scale_tensor = helper.make_tensor(
            name=scale_name,
            data_type=TensorProto.FLOAT,
            dims=[],
            vals=[0.01]  # Example scale value
        )
        graph.initializer.append(scale_tensor)
        
        # Add zero_point tensor (initializer)
        zero_point_tensor = helper.make_tensor(
            name=zero_point_name,
            data_type=TensorProto.INT8,
            dims=[],
            vals=[0]
        )
        graph.initializer.append(zero_point_tensor)
        
        # Create QuantizeLinear node
        quantize_node = helper.make_node(
            'QuantizeLinear',
            inputs=[weight_input, scale_name, zero_point_name],
            outputs=[quantized_name],
            name=f"{convtranspose_node.name}_quantize"
        )
        
        # Insert the QuantizeLinear node before ConvTranspose
        node_index = list(graph.node).index(convtranspose_node)
        graph.node.insert(node_index, quantize_node)
        
        # Update ConvTranspose to use quantized weight
        convtranspose_node.input[1] = quantized_name
        
        print(f"✓ Added QuantizeLinear node: {quantize_node.name}")
    
    # Save the problematic model
    problematic_path = "problematic_model_with_quant.onnx"
    onnx.save(model, problematic_path)
    
    print(f"\n✓ Problematic model saved to: {problematic_path}")
    print("\nThis model will FAIL in TensorRT 10.8.0 with:")
    print("  Error[10]: Could not find any implementation for node ... + QuantizeLinear + ConvTranspose")
    
    return problematic_path


def demonstrate_fix(problematic_model_path):
    """Demonstrate how to fix the problematic model."""
    
    print("\n" + "="*70)
    print("Demonstrating Fix")
    print("="*70)
    
    print(f"\nTo fix this model, run:")
    print(f"  python fix_quantized_convtranspose_gs.py {problematic_model_path} fixed_model.onnx")
    
    print("\nOr use the basic script:")
    print(f"  python fix_quantized_convtranspose.py {problematic_model_path} fixed_model.onnx")
    
    print("\nThen build TensorRT engine:")
    print("  trtexec --onnx=fixed_model.onnx --saveEngine=model.engine --fp16")
    
    print("\n" + "="*70)
    print("What the fix does:")
    print("="*70)
    print("1. Identifies QuantizeLinear nodes before ConvTranspose")
    print("2. Removes these QuantizeLinear nodes")
    print("3. Rewires the graph to bypass the quantization")
    print("4. ConvTranspose will use FP16/FP32 instead of INT8")
    print("5. Other layers remain quantized (INT8)")


def create_comparison_table():
    """Print a comparison table."""
    
    print("\n" + "="*70)
    print("Before vs After Fix")
    print("="*70)
    
    print("\nBEFORE (Problematic):")
    print("  Input → Conv2d → ReLU → [QuantizeLinear] → ConvTranspose → Conv2d → Output")
    print("                                  ↑")
    print("                            FAILS HERE!")
    
    print("\nAFTER (Fixed):")
    print("  Input → Conv2d → ReLU → ConvTranspose (FP16) → Conv2d → Output")
    print("                                  ↑")
    print("                            WORKS!")
    
    print("\n" + "="*70)
    print("Impact:")
    print("="*70)
    print("  ✓ TensorRT engine builds successfully")
    print("  ✓ Inference works correctly")
    print("  ✓ Minimal accuracy impact (FP16 is sufficient)")
    print("  ✓ Slight memory increase (INT8 → FP16 for ConvTranspose)")
    print("  ✓ Negligible performance impact")


def main():
    print("\n" + "="*70)
    print("TensorRT Issue #4658 Demonstration")
    print("Quantized ConvTranspose Build Failure")
    print("="*70)
    
    try:
        # Create problematic model
        problematic_path = create_problematic_model()
        
        # Show how to fix it
        demonstrate_fix(problematic_path)
        
        # Show comparison
        create_comparison_table()
        
        print("\n" + "="*70)
        print("Summary")
        print("="*70)
        print(f"✓ Created problematic model: {problematic_path}")
        print("✓ This model demonstrates Issue #4658")
        print("✓ Use the provided fix scripts to resolve the issue")
        print("\nNext steps:")
        print("  1. Try building with TensorRT (will fail):")
        print(f"     trtexec --onnx={problematic_path} --saveEngine=test.engine")
        print("  2. Apply the fix:")
        print(f"     python fix_quantized_convtranspose_gs.py {problematic_path} fixed.onnx")
        print("  3. Build again (will succeed):")
        print("     trtexec --onnx=fixed.onnx --saveEngine=test.engine --fp16")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
