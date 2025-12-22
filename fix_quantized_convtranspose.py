#!/usr/bin/env python3
"""
Workaround script for TensorRT Issue #4658
Removes QuantizeLinear nodes before ConvTranspose operations in ONNX models
to enable successful TensorRT engine building.

Usage:
    python fix_quantized_convtranspose.py input_model.onnx output_model.onnx
"""

import sys
import argparse
import onnx
import onnx.helper as helper
from typing import List, Dict, Set


def find_quantize_nodes_before_convtranspose(model: onnx.ModelProto) -> Set[str]:
    """
    Find all QuantizeLinear nodes that feed into ConvTranspose operations.
    
    Args:
        model: ONNX model proto
        
    Returns:
        Set of QuantizeLinear node names to remove
    """
    graph = model.graph
    
    # Build a map of tensor name to producing node
    tensor_to_node: Dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for output in node.output:
            tensor_to_node[output] = node
    
    # Find ConvTranspose nodes
    quantize_nodes_to_remove = set()
    convtranspose_nodes = [n for n in graph.node if n.op_type == "ConvTranspose"]
    
    print(f"Found {len(convtranspose_nodes)} ConvTranspose node(s)")
    
    for conv_node in convtranspose_nodes:
        print(f"\nAnalyzing ConvTranspose node: {conv_node.name}")
        
        # Check each input to the ConvTranspose
        for i, input_name in enumerate(conv_node.input):
            if input_name in tensor_to_node:
                producer = tensor_to_node[input_name]
                
                # Check if the producer is a QuantizeLinear node
                if producer.op_type == "QuantizeLinear":
                    print(f"  Input {i} ({input_name}) comes from QuantizeLinear node: {producer.name}")
                    quantize_nodes_to_remove.add(producer.name)
                    
                # Also check for DequantizeLinear -> QuantizeLinear pattern
                elif producer.op_type == "DequantizeLinear":
                    if producer.input[0] in tensor_to_node:
                        prev_producer = tensor_to_node[producer.input[0]]
                        if prev_producer.op_type == "QuantizeLinear":
                            print(f"  Input {i} has QuantizeLinear->DequantizeLinear pattern")
                            quantize_nodes_to_remove.add(prev_producer.name)
    
    return quantize_nodes_to_remove


def remove_quantize_nodes(model: onnx.ModelProto, nodes_to_remove: Set[str]) -> onnx.ModelProto:
    """
    Remove specified QuantizeLinear nodes and rewire the graph.
    
    Args:
        model: ONNX model proto
        nodes_to_remove: Set of node names to remove
        
    Returns:
        Modified ONNX model
    """
    graph = model.graph
    
    # Build mapping of outputs to nodes
    output_to_node: Dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for output in node.output:
            output_to_node[output] = node
    
    # Build mapping of node outputs to their inputs (for rewiring)
    node_input_map: Dict[str, str] = {}
    for node in graph.node:
        if node.name in nodes_to_remove and node.op_type == "QuantizeLinear":
            # Map the output of QuantizeLinear to its input
            if len(node.output) > 0 and len(node.input) > 0:
                node_input_map[node.output[0]] = node.input[0]
                print(f"Will bypass {node.name}: {node.output[0]} -> {node.input[0]}")
    
    # Create new node list without the nodes to remove
    new_nodes = []
    for node in graph.node:
        if node.name not in nodes_to_remove:
            # Rewire inputs if they come from removed nodes
            new_inputs = []
            for inp in node.input:
                if inp in node_input_map:
                    new_inputs.append(node_input_map[inp])
                    print(f"Rewiring {node.name}: input {inp} -> {node_input_map[inp]}")
                else:
                    new_inputs.append(inp)
            
            # Create new node with updated inputs
            new_node = helper.make_node(
                node.op_type,
                inputs=new_inputs,
                outputs=list(node.output),
                name=node.name,
                domain=node.domain
            )
            
            # Copy attributes
            new_node.attribute.extend(node.attribute)
            new_nodes.append(new_node)
        else:
            print(f"Removing node: {node.name}")
    
    # Clear and rebuild the graph nodes
    del graph.node[:]
    graph.node.extend(new_nodes)
    
    return model


def fix_model(input_path: str, output_path: str) -> None:
    """
    Fix ONNX model by removing QuantizeLinear nodes before ConvTranspose.
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path to save fixed ONNX model
    """
    print(f"Loading ONNX model from: {input_path}")
    model = onnx.load(input_path)
    
    print(f"\nModel IR version: {model.ir_version}")
    print(f"Model opset version: {model.opset_import[0].version if model.opset_import else 'unknown'}")
    print(f"Total nodes in graph: {len(model.graph.node)}")
    
    # Find problematic QuantizeLinear nodes
    nodes_to_remove = find_quantize_nodes_before_convtranspose(model)
    
    if not nodes_to_remove:
        print("\nNo QuantizeLinear nodes found before ConvTranspose operations.")
        print("The model may not have the issue, or it's already fixed.")
        print("Saving model as-is...")
        onnx.save(model, output_path)
        return
    
    print(f"\nFound {len(nodes_to_remove)} QuantizeLinear node(s) to remove")
    
    # Remove the nodes and rewire the graph
    fixed_model = remove_quantize_nodes(model, nodes_to_remove)
    
    # Run model checker
    print("\nValidating fixed model...")
    try:
        onnx.checker.check_model(fixed_model)
        print("Model validation passed!")
    except Exception as e:
        print(f"Warning: Model validation failed: {e}")
        print("The model may still work, but please verify carefully.")
    
    # Save the fixed model
    print(f"\nSaving fixed model to: {output_path}")
    onnx.save(fixed_model, output_path)
    print("Done!")
    
    print("\n" + "="*70)
    print("IMPORTANT NOTES:")
    print("="*70)
    print("1. The ConvTranspose layers will now use FP32/FP16 precision")
    print("2. This may slightly increase model size and memory usage")
    print("3. Inference accuracy should remain similar")
    print("4. Test the fixed model with TensorRT:")
    print(f"   trtexec --onnx={output_path} --saveEngine=model.engine --fp16")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description="Fix quantized ONNX models with ConvTranspose for TensorRT compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fix_quantized_convtranspose.py model.onnx model_fixed.onnx
  python fix_quantized_convtranspose.py input.onnx output.onnx --verbose

This script addresses TensorRT Issue #4658 where quantized ConvTranspose
operations fail to build in TensorRT 10.8.0.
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
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        fix_model(args.input_model, args.output_model)
    except FileNotFoundError:
        print(f"Error: Input file '{args.input_model}' not found", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
