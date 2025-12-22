#!/usr/bin/env python3
"""
Advanced workaround script for TensorRT Issue #4658 using ONNX GraphSurgeon
Removes QuantizeLinear/DequantizeLinear nodes before ConvTranspose operations.

This version uses ONNX GraphSurgeon for more robust graph manipulation.

Usage:
    python fix_quantized_convtranspose_gs.py input_model.onnx output_model.onnx

Requirements:
    pip install onnx onnx-graphsurgeon
"""

import sys
import argparse
from typing import List, Set
import onnx

try:
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError:
    print("Error: onnx-graphsurgeon is required. Install it with:")
    print("  pip install onnx-graphsurgeon")
    sys.exit(1)


def find_and_fix_quantized_convtranspose(graph: gs.Graph) -> int:
    """
    Find and fix quantized ConvTranspose operations in the graph.
    
    Args:
        graph: ONNX GraphSurgeon graph
        
    Returns:
        Number of nodes fixed
    """
    fixed_count = 0
    
    # Find all ConvTranspose nodes
    convtranspose_nodes = [node for node in graph.nodes if node.op == "ConvTranspose"]
    
    print(f"Found {len(convtranspose_nodes)} ConvTranspose node(s)")
    
    for conv_node in convtranspose_nodes:
        print(f"\nAnalyzing ConvTranspose: {conv_node.name}")
        
        # Check each input
        for i, inp in enumerate(conv_node.inputs):
            if inp is None:
                continue
                
            # Check if input comes from QuantizeLinear or DequantizeLinear
            if len(inp.inputs) > 0:
                producer = inp.inputs[0]
                
                # Pattern 1: QuantizeLinear -> ConvTranspose
                if producer.op == "QuantizeLinear":
                    print(f"  Found QuantizeLinear before input {i}")
                    # Bypass the QuantizeLinear node
                    if len(producer.inputs) > 0:
                        conv_node.inputs[i] = producer.inputs[0]
                        fixed_count += 1
                        print(f"  ✓ Bypassed QuantizeLinear node")
                
                # Pattern 2: DequantizeLinear -> ConvTranspose
                # (Keep DequantizeLinear but remove preceding QuantizeLinear if present)
                elif producer.op == "DequantizeLinear":
                    print(f"  Found DequantizeLinear before input {i}")
                    if len(producer.inputs) > 0 and len(producer.inputs[0].inputs) > 0:
                        prev_producer = producer.inputs[0].inputs[0]
                        if prev_producer.op == "QuantizeLinear":
                            print(f"  Found QuantizeLinear->DequantizeLinear pattern")
                            # Bypass both nodes
                            if len(prev_producer.inputs) > 0:
                                conv_node.inputs[i] = prev_producer.inputs[0]
                                fixed_count += 1
                                print(f"  ✓ Bypassed QuantizeLinear->DequantizeLinear pattern")
                
                # Pattern 3: Weight -> QuantizeLinear -> DequantizeLinear -> ConvTranspose
                # This is common in QAT models
                elif producer.op == "DequantizeLinear" and i == 1:  # Weight input
                    print(f"  Found DequantizeLinear on weight input")
                    # For weights, we might want to keep the pattern but check if it causes issues
                    # In this case, we'll convert the weight to FP32
                    if len(producer.inputs) > 0:
                        quant_input = producer.inputs[0]
                        if len(quant_input.inputs) > 0:
                            quant_node = quant_input.inputs[0]
                            if quant_node.op == "QuantizeLinear":
                                # Get the original weight
                                if len(quant_node.inputs) > 0:
                                    original_weight = quant_node.inputs[0]
                                    # Bypass the quantization for this weight
                                    conv_node.inputs[i] = original_weight
                                    fixed_count += 1
                                    print(f"  ✓ Bypassed weight quantization")
    
    return fixed_count


def remove_unused_nodes(graph: gs.Graph) -> int:
    """
    Remove nodes that are no longer connected to the graph.
    
    Args:
        graph: ONNX GraphSurgeon graph
        
    Returns:
        Number of nodes removed
    """
    initial_count = len(graph.nodes)
    graph.cleanup()
    removed_count = initial_count - len(graph.nodes)
    
    if removed_count > 0:
        print(f"\nRemoved {removed_count} unused node(s)")
    
    return removed_count


def fix_model(input_path: str, output_path: str, keep_dequant: bool = False) -> None:
    """
    Fix ONNX model by removing problematic quantization nodes before ConvTranspose.
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path to save fixed ONNX model
        keep_dequant: Whether to keep DequantizeLinear nodes (default: False)
    """
    print(f"Loading ONNX model from: {input_path}")
    model = onnx.load(input_path)
    
    print(f"\nModel IR version: {model.ir_version}")
    print(f"Model opset version: {model.opset_import[0].version if model.opset_import else 'unknown'}")
    
    # Import to GraphSurgeon
    print("\nImporting model to ONNX GraphSurgeon...")
    graph = gs.import_onnx(model)
    
    print(f"Total nodes in graph: {len(graph.nodes)}")
    print(f"Total tensors in graph: {len(graph.tensors())}")
    
    # Find and fix quantized ConvTranspose operations
    print("\n" + "="*70)
    print("Searching for problematic quantization patterns...")
    print("="*70)
    
    fixed_count = find_and_fix_quantized_convtranspose(graph)
    
    if fixed_count == 0:
        print("\n✓ No problematic patterns found!")
        print("The model may not have the issue, or it's already fixed.")
        print("Saving model as-is...")
    else:
        print(f"\n✓ Fixed {fixed_count} quantization pattern(s)")
    
    # Clean up unused nodes
    print("\nCleaning up unused nodes...")
    removed_count = remove_unused_nodes(graph)
    
    # Export back to ONNX
    print("\nExporting fixed model...")
    fixed_model = gs.export_onnx(graph)
    
    # Run model checker
    print("Validating fixed model...")
    try:
        onnx.checker.check_model(fixed_model)
        print("✓ Model validation passed!")
    except Exception as e:
        print(f"⚠ Warning: Model validation failed: {e}")
        print("The model may still work, but please verify carefully.")
    
    # Save the fixed model
    print(f"\nSaving fixed model to: {output_path}")
    onnx.save(fixed_model, output_path)
    
    # Print statistics
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Patterns fixed: {fixed_count}")
    print(f"Nodes removed: {removed_count}")
    print(f"Output model: {output_path}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("1. Test the fixed model with TensorRT:")
    print(f"   trtexec --onnx={output_path} --saveEngine=model.engine")
    print("\n2. For FP16 precision:")
    print(f"   trtexec --onnx={output_path} --saveEngine=model.engine --fp16")
    print("\n3. Verify inference accuracy with your test data")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description="Fix quantized ONNX models with ConvTranspose for TensorRT (using GraphSurgeon)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fix_quantized_convtranspose_gs.py model.onnx model_fixed.onnx
  python fix_quantized_convtranspose_gs.py input.onnx output.onnx --keep-dequant

This script addresses TensorRT Issue #4658 where quantized ConvTranspose
operations fail to build in TensorRT 10.8.0.

The script removes QuantizeLinear nodes before ConvTranspose operations,
allowing the model to build successfully in TensorRT.
        """
    )
    
    parser.add_argument(
        "input_model",
        help="Path to input ONNX model"
    )
    
    parser.add_argument(
        "output_model",
        help="Path to save fixed ONNX model"
    )
    
    parser.add_argument(
        "--keep-dequant",
        action="store_true",
        help="Keep DequantizeLinear nodes (only remove QuantizeLinear)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        fix_model(args.input_model, args.output_model, args.keep_dequant)
        print("\n✓ Success!")
    except FileNotFoundError:
        print(f"✗ Error: Input file '{args.input_model}' not found", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"✗ Error: {e}", file=sys.stderr)
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
