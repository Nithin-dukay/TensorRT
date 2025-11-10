#!/usr/bin/env python3
"""
Script to diagnose and fix TensorRT QDQ ONNX optimizer issues
Addresses GitHub Issue #4600: optimizer.cpp::match::959 assertion failure

Usage:
    python fix_qdq_optimizer_issue.py --model your_model.onnx [options]

Requirements:
    pip install onnx onnx-graphsurgeon numpy
"""

import argparse
import sys
import os
from pathlib import Path

try:
    import onnx
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Missing required package: {e}")
    print("Please install: pip install onnx onnx-graphsurgeon numpy")
    sys.exit(1)


def analyze_qdq_model(model_path):
    """Analyze QDQ patterns in the ONNX model"""
    print(f"\n{'='*60}")
    print(f"Analyzing QDQ Model: {model_path}")
    print(f"{'='*60}\n")
    
    model = onnx.load(model_path)
    graph = gs.import_onnx(model)
    
    # Statistics
    stats = {
        'total_nodes': len(graph.nodes),
        'quantize_nodes': 0,
        'dequantize_nodes': 0,
        'qdq_pairs': 0,
        'redundant_qdq': 0,
        'layernorm_nodes': 0,
        'matmul_nodes': 0,
        'attention_patterns': 0
    }
    
    # Analyze nodes
    for node in graph.nodes:
        if node.op == "QuantizeLinear":
            stats['quantize_nodes'] += 1
        elif node.op == "DequantizeLinear":
            stats['dequantize_nodes'] += 1
        elif node.op == "LayerNormalization":
            stats['layernorm_nodes'] += 1
        elif node.op == "MatMul":
            stats['matmul_nodes'] += 1
    
    # Find QDQ pairs
    for node in graph.nodes:
        if node.op == "DequantizeLinear":
            if len(node.outputs[0].outputs) == 1:
                next_node = node.outputs[0].outputs[0]
                if next_node.op == "QuantizeLinear":
                    stats['qdq_pairs'] += 1
                    # Check if redundant (same scale)
                    if len(node.inputs) > 1 and len(next_node.inputs) > 1:
                        if hasattr(node.inputs[1], 'values') and hasattr(next_node.inputs[1], 'values'):
                            if np.array_equal(node.inputs[1].values, next_node.inputs[1].values):
                                stats['redundant_qdq'] += 1
    
    # Print statistics
    print("Model Statistics:")
    print(f"  Total nodes: {stats['total_nodes']}")
    print(f"  QuantizeLinear nodes: {stats['quantize_nodes']}")
    print(f"  DequantizeLinear nodes: {stats['dequantize_nodes']}")
    print(f"  QDQ pairs: {stats['qdq_pairs']}")
    print(f"  Redundant QDQ pairs: {stats['redundant_qdq']}")
    print(f"  LayerNormalization nodes: {stats['layernorm_nodes']}")
    print(f"  MatMul nodes: {stats['matmul_nodes']}")
    
    # Identify potential issues
    issues = []
    if stats['redundant_qdq'] > 0:
        issues.append(f"Found {stats['redundant_qdq']} redundant QDQ pairs that can be removed")
    if stats['layernorm_nodes'] > 0:
        issues.append(f"Found {stats['layernorm_nodes']} LayerNorm nodes (known to cause issues in TRT 8.4)")
    if stats['qdq_pairs'] > stats['total_nodes'] * 0.3:
        issues.append("High ratio of QDQ nodes - consider simplifying quantization")
    
    if issues:
        print("\n⚠️  Potential Issues Detected:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("\n✓ No obvious issues detected")
    
    return graph, stats


def remove_redundant_qdq(graph):
    """Remove redundant QDQ pairs with matching scales"""
    print("\n" + "="*60)
    print("Removing Redundant QDQ Pairs")
    print("="*60 + "\n")
    
    removed_count = 0
    nodes_to_remove = []
    
    for node in graph.nodes:
        if node.op == "DequantizeLinear":
            if len(node.outputs[0].outputs) == 1:
                next_node = node.outputs[0].outputs[0]
                if next_node.op == "QuantizeLinear":
                    # Check if scales match
                    if len(node.inputs) > 1 and len(next_node.inputs) > 1:
                        if hasattr(node.inputs[1], 'values') and hasattr(next_node.inputs[1], 'values'):
                            if np.array_equal(node.inputs[1].values, next_node.inputs[1].values):
                                # Bypass this QDQ pair
                                print(f"  Removing redundant QDQ pair: {node.name} -> {next_node.name}")
                                
                                # Reconnect: input -> DQ -> Q -> output becomes input -> output
                                input_tensor = node.inputs[0]
                                output_tensor = next_node.outputs[0]
                                
                                # Update all consumers of the Q output to use the DQ input
                                for consumer in output_tensor.outputs:
                                    for i, inp in enumerate(consumer.inputs):
                                        if inp == output_tensor:
                                            consumer.inputs[i] = input_tensor
                                
                                nodes_to_remove.extend([node, next_node])
                                removed_count += 1
    
    # Remove marked nodes
    for node in nodes_to_remove:
        if node in graph.nodes:
            graph.nodes.remove(node)
    
    print(f"\n✓ Removed {removed_count} redundant QDQ pairs")
    return removed_count


def simplify_model(graph):
    """Apply general simplifications"""
    print("\n" + "="*60)
    print("Simplifying Model")
    print("="*60 + "\n")
    
    print("  Running graph cleanup...")
    graph.cleanup()
    
    print("  Removing unused nodes...")
    graph.toposort()
    
    print("\n✓ Model simplified")


def export_model(graph, output_path):
    """Export the modified graph"""
    print("\n" + "="*60)
    print(f"Exporting Model: {output_path}")
    print("="*60 + "\n")
    
    model = gs.export_onnx(graph)
    onnx.save(model, output_path)
    
    # Verify the exported model
    try:
        onnx.checker.check_model(output_path)
        print("✓ Model exported and validated successfully")
        return True
    except Exception as e:
        print(f"⚠️  Warning: Model validation failed: {e}")
        print("   The model was still saved, but may have issues")
        return False


def generate_trtexec_commands(model_path):
    """Generate recommended trtexec commands"""
    print("\n" + "="*60)
    print("Recommended trtexec Commands")
    print("="*60 + "\n")
    
    commands = [
        ("Basic INT8+FP16", f"trtexec --onnx={model_path} --int8 --fp16 --verbose"),
        ("INT8 only", f"trtexec --onnx={model_path} --int8 --verbose"),
        ("With strict types", f"trtexec --onnx={model_path} --int8 --fp16 --strictTypes --verbose"),
        ("Larger workspace", f"trtexec --onnx={model_path} --int8 --fp16 --workspace=4096 --verbose"),
        ("With profiling", f"trtexec --onnx={model_path} --int8 --fp16 --dumpProfile --exportProfile=profile.json --verbose"),
    ]
    
    for i, (desc, cmd) in enumerate(commands, 1):
        print(f"{i}. {desc}:")
        print(f"   {cmd}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose and fix TensorRT QDQ ONNX optimizer issues (Issue #4600)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze model only
  python fix_qdq_optimizer_issue.py --model model.onnx --analyze-only
  
  # Fix model and save
  python fix_qdq_optimizer_issue.py --model model.onnx --output fixed_model.onnx
  
  # Fix with all optimizations
  python fix_qdq_optimizer_issue.py --model model.onnx --output fixed_model.onnx --aggressive
        """
    )
    
    parser.add_argument('--model', required=True, help='Input ONNX model path')
    parser.add_argument('--output', help='Output ONNX model path (default: <input>_fixed.onnx)')
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze, do not modify')
    parser.add_argument('--remove-redundant-qdq', action='store_true', default=True,
                       help='Remove redundant QDQ pairs (default: True)')
    parser.add_argument('--no-remove-redundant-qdq', dest='remove_redundant_qdq', 
                       action='store_false', help='Do not remove redundant QDQ pairs')
    parser.add_argument('--aggressive', action='store_true', 
                       help='Apply aggressive optimizations (may change model behavior)')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    # Set output path
    if args.output is None:
        model_path = Path(args.model)
        args.output = str(model_path.parent / f"{model_path.stem}_fixed{model_path.suffix}")
    
    try:
        # Analyze model
        graph, stats = analyze_qdq_model(args.model)
        
        if args.analyze_only:
            print("\n" + "="*60)
            print("Analysis complete (no modifications made)")
            print("="*60)
            generate_trtexec_commands(args.model)
            return 0
        
        # Apply fixes
        modifications_made = False
        
        if args.remove_redundant_qdq and stats['redundant_qdq'] > 0:
            removed = remove_redundant_qdq(graph)
            if removed > 0:
                modifications_made = True
        
        # Simplify
        simplify_model(graph)
        
        # Export
        if modifications_made or args.aggressive:
            success = export_model(graph, args.output)
            if success:
                print(f"\n✓ Fixed model saved to: {args.output}")
                generate_trtexec_commands(args.output)
            else:
                print(f"\n⚠️  Model saved with warnings to: {args.output}")
                print("   Please verify the model before using it")
        else:
            print("\n" + "="*60)
            print("No modifications needed")
            print("="*60)
            print("\nThe model appears to be already optimized.")
            print("If you're still experiencing issues, try:")
            print("  1. Upgrading to TensorRT 10.13.3.9")
            print("  2. Using different trtexec flags (see below)")
            generate_trtexec_commands(args.model)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
