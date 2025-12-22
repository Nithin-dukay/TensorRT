#!/usr/bin/env python3
"""
Test script for verifying fixed ONNX models after applying the ConvTranspose quantization fix.

Usage:
    python test_fixed_model.py model_fixed.onnx
    python test_fixed_model.py model_fixed.onnx --compare original_model.onnx
"""

import sys
import argparse
import onnx
import numpy as np
from typing import Optional, Tuple


def check_model_validity(model_path: str) -> bool:
    """
    Check if ONNX model is valid.
    
    Args:
        model_path: Path to ONNX model
        
    Returns:
        True if valid, False otherwise
    """
    try:
        print(f"Loading model: {model_path}")
        model = onnx.load(model_path)
        
        print("Running ONNX checker...")
        onnx.checker.check_model(model)
        
        print("✓ Model is valid")
        return True
    except Exception as e:
        print(f"✗ Model validation failed: {e}")
        return False


def analyze_model(model_path: str) -> dict:
    """
    Analyze ONNX model structure.
    
    Args:
        model_path: Path to ONNX model
        
    Returns:
        Dictionary with model statistics
    """
    model = onnx.load(model_path)
    graph = model.graph
    
    # Count node types
    node_types = {}
    for node in graph.node:
        node_types[node.op_type] = node_types.get(node.op_type, 0) + 1
    
    # Count quantization nodes
    quant_nodes = node_types.get('QuantizeLinear', 0)
    dequant_nodes = node_types.get('DequantizeLinear', 0)
    convtranspose_nodes = node_types.get('ConvTranspose', 0)
    
    # Get input/output info
    inputs = [(inp.name, [d.dim_value for d in inp.type.tensor_type.shape.dim]) 
              for inp in graph.input]
    outputs = [(out.name, [d.dim_value for d in out.type.tensor_type.shape.dim]) 
               for out in graph.output]
    
    stats = {
        'total_nodes': len(graph.node),
        'node_types': node_types,
        'quantize_nodes': quant_nodes,
        'dequantize_nodes': dequant_nodes,
        'convtranspose_nodes': convtranspose_nodes,
        'inputs': inputs,
        'outputs': outputs,
        'ir_version': model.ir_version,
        'opset_version': model.opset_import[0].version if model.opset_import else None
    }
    
    return stats


def print_model_stats(stats: dict, title: str = "Model Statistics"):
    """Print model statistics in a formatted way."""
    print("\n" + "="*70)
    print(title)
    print("="*70)
    
    print(f"IR Version: {stats['ir_version']}")
    print(f"Opset Version: {stats['opset_version']}")
    print(f"Total Nodes: {stats['total_nodes']}")
    
    print(f"\nQuantization Nodes:")
    print(f"  QuantizeLinear: {stats['quantize_nodes']}")
    print(f"  DequantizeLinear: {stats['dequantize_nodes']}")
    print(f"  ConvTranspose: {stats['convtranspose_nodes']}")
    
    print(f"\nInputs:")
    for name, shape in stats['inputs']:
        shape_str = 'x'.join(str(d) if d > 0 else '?' for d in shape)
        print(f"  {name}: [{shape_str}]")
    
    print(f"\nOutputs:")
    for name, shape in stats['outputs']:
        shape_str = 'x'.join(str(d) if d > 0 else '?' for d in shape)
        print(f"  {name}: [{shape_str}]")
    
    print(f"\nTop 10 Node Types:")
    sorted_types = sorted(stats['node_types'].items(), key=lambda x: x[1], reverse=True)
    for op_type, count in sorted_types[:10]:
        print(f"  {op_type}: {count}")


def check_quantized_convtranspose(model_path: str) -> Tuple[int, list]:
    """
    Check for QuantizeLinear nodes before ConvTranspose operations.
    
    Args:
        model_path: Path to ONNX model
        
    Returns:
        Tuple of (count, list of problematic node names)
    """
    model = onnx.load(model_path)
    graph = model.graph
    
    # Build tensor to node mapping
    tensor_to_node = {}
    for node in graph.node:
        for output in node.output:
            tensor_to_node[output] = node
    
    # Find problematic patterns
    problematic_nodes = []
    convtranspose_nodes = [n for n in graph.node if n.op_type == "ConvTranspose"]
    
    for conv_node in convtranspose_nodes:
        for input_name in conv_node.input:
            if input_name in tensor_to_node:
                producer = tensor_to_node[input_name]
                if producer.op_type == "QuantizeLinear":
                    problematic_nodes.append({
                        'convtranspose': conv_node.name,
                        'quantize': producer.name,
                        'tensor': input_name
                    })
    
    return len(problematic_nodes), problematic_nodes


def test_with_onnxruntime(model_path: str) -> bool:
    """
    Test model inference with ONNX Runtime.
    
    Args:
        model_path: Path to ONNX model
        
    Returns:
        True if inference succeeds, False otherwise
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠ ONNX Runtime not installed. Skipping inference test.")
        print("  Install with: pip install onnxruntime")
        return None
    
    try:
        print("\nTesting inference with ONNX Runtime...")
        
        # Create session
        session = ort.InferenceSession(model_path)
        
        # Get input info
        input_info = session.get_inputs()[0]
        input_name = input_info.name
        input_shape = input_info.shape
        
        # Handle dynamic dimensions
        input_shape = [d if isinstance(d, int) and d > 0 else 1 for d in input_shape]
        
        print(f"Input: {input_name}, Shape: {input_shape}")
        
        # Create dummy input
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        # Run inference
        outputs = session.run(None, {input_name: dummy_input})
        
        print(f"✓ Inference successful!")
        print(f"  Output shape: {outputs[0].shape}")
        print(f"  Output dtype: {outputs[0].dtype}")
        print(f"  Output range: [{outputs[0].min():.4f}, {outputs[0].max():.4f}]")
        
        return True
    except Exception as e:
        print(f"✗ Inference failed: {e}")
        return False


def compare_models(original_path: str, fixed_path: str):
    """
    Compare original and fixed models.
    
    Args:
        original_path: Path to original ONNX model
        fixed_path: Path to fixed ONNX model
    """
    print("\n" + "="*70)
    print("COMPARING MODELS")
    print("="*70)
    
    print("\nAnalyzing original model...")
    original_stats = analyze_model(original_path)
    
    print("\nAnalyzing fixed model...")
    fixed_stats = analyze_model(fixed_path)
    
    # Compare statistics
    print("\n" + "="*70)
    print("COMPARISON")
    print("="*70)
    
    print(f"\nTotal Nodes:")
    print(f"  Original: {original_stats['total_nodes']}")
    print(f"  Fixed: {fixed_stats['total_nodes']}")
    print(f"  Difference: {fixed_stats['total_nodes'] - original_stats['total_nodes']}")
    
    print(f"\nQuantizeLinear Nodes:")
    print(f"  Original: {original_stats['quantize_nodes']}")
    print(f"  Fixed: {fixed_stats['quantize_nodes']}")
    print(f"  Removed: {original_stats['quantize_nodes'] - fixed_stats['quantize_nodes']}")
    
    print(f"\nDequantizeLinear Nodes:")
    print(f"  Original: {original_stats['dequantize_nodes']}")
    print(f"  Fixed: {fixed_stats['dequantize_nodes']}")
    print(f"  Removed: {original_stats['dequantize_nodes'] - fixed_stats['dequantize_nodes']}")
    
    print(f"\nConvTranspose Nodes:")
    print(f"  Original: {original_stats['convtranspose_nodes']}")
    print(f"  Fixed: {fixed_stats['convtranspose_nodes']}")
    
    # Check for problematic patterns
    print("\n" + "="*70)
    print("PROBLEMATIC PATTERNS CHECK")
    print("="*70)
    
    orig_count, orig_problems = check_quantized_convtranspose(original_path)
    fixed_count, fixed_problems = check_quantized_convtranspose(fixed_path)
    
    print(f"\nQuantizeLinear before ConvTranspose:")
    print(f"  Original: {orig_count}")
    print(f"  Fixed: {fixed_count}")
    
    if fixed_count == 0 and orig_count > 0:
        print("\n✓ All problematic patterns have been fixed!")
    elif fixed_count > 0:
        print(f"\n⚠ Warning: {fixed_count} problematic pattern(s) still remain:")
        for problem in fixed_problems:
            print(f"  - ConvTranspose '{problem['convtranspose']}' has QuantizeLinear input")


def main():
    parser = argparse.ArgumentParser(
        description="Test and verify fixed ONNX models",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "model",
        help="Path to ONNX model to test"
    )
    
    parser.add_argument(
        "--compare",
        metavar="ORIGINAL",
        help="Path to original model for comparison"
    )
    
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip ONNX Runtime inference test"
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("ONNX MODEL VERIFICATION TOOL")
    print("="*70)
    
    # Check model validity
    if not check_model_validity(args.model):
        sys.exit(1)
    
    # Analyze model
    stats = analyze_model(args.model)
    print_model_stats(stats, "Fixed Model Statistics")
    
    # Check for problematic patterns
    print("\n" + "="*70)
    print("CHECKING FOR PROBLEMATIC PATTERNS")
    print("="*70)
    
    count, problems = check_quantized_convtranspose(args.model)
    
    if count == 0:
        print("\n✓ No QuantizeLinear nodes found before ConvTranspose operations")
        print("  The model should build successfully in TensorRT!")
    else:
        print(f"\n⚠ Warning: Found {count} QuantizeLinear node(s) before ConvTranspose")
        print("  This may cause TensorRT build failures!")
        for problem in problems:
            print(f"\n  Problem:")
            print(f"    ConvTranspose: {problem['convtranspose']}")
            print(f"    QuantizeLinear: {problem['quantize']}")
            print(f"    Tensor: {problem['tensor']}")
    
    # Test inference
    if not args.skip_inference:
        test_with_onnxruntime(args.model)
    
    # Compare with original if provided
    if args.compare:
        compare_models(args.compare, args.model)
    
    # Final recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    if count == 0:
        print("\n✓ Model looks good! Next steps:")
        print("  1. Build TensorRT engine:")
        print(f"     trtexec --onnx={args.model} --saveEngine=model.engine")
        print("  2. For FP16 precision:")
        print(f"     trtexec --onnx={args.model} --saveEngine=model.engine --fp16")
        print("  3. Test inference with your data")
    else:
        print("\n⚠ Model still has problematic patterns!")
        print("  1. Run the fix script again:")
        print(f"     python fix_quantized_convtranspose_gs.py {args.model} model_fixed.onnx")
        print("  2. Or manually remove QuantizeLinear nodes before ConvTranspose")
    
    print("="*70)


if __name__ == "__main__":
    main()
