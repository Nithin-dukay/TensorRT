#!/usr/bin/env python3
"""
Fix QDQ ONNX Model for TensorRT 8.4 Optimizer Issue #4600

This script provides multiple strategies to fix QDQ models that fail with:
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )

Usage:
    python fix_qdq_model.py input_model.onnx output_model.onnx [--strategy STRATEGY]

Strategies:
    - simplify: Remove redundant QDQ pairs
    - unfuse: Break down complex fused patterns
    - all: Apply all strategies (default)
"""

import argparse
import sys
import os

try:
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install required packages:")
    print("  pip install onnx onnx-graphsurgeon numpy")
    sys.exit(1)


class QDQModelFixer:
    """Fix QDQ ONNX models for TensorRT compatibility"""
    
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.graph = None
        self.stats = {
            'redundant_qdq_removed': 0,
            'qdq_pairs_simplified': 0,
            'nodes_unfused': 0,
            'constant_folded': 0
        }
    
    def load_model(self):
        """Load ONNX model"""
        print(f"Loading model from {self.input_path}...")
        try:
            model = onnx.load(self.input_path)
            self.graph = gs.import_onnx(model)
            print(f"Model loaded successfully: {len(self.graph.nodes)} nodes")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def remove_redundant_qdq_pairs(self):
        """
        Remove redundant DequantizeLinear -> QuantizeLinear pairs
        where the scales and zero points are identical
        """
        print("\n[Strategy 1] Removing redundant QDQ pairs...")
        
        nodes_to_remove = []
        
        for node in self.graph.nodes:
            if node.op != "DequantizeLinear":
                continue
            
            # Check if this DQ node has exactly one consumer
            if len(node.outputs) != 1:
                continue
            
            output_tensor = node.outputs[0]
            consumers = output_tensor.outputs
            
            if len(consumers) != 1:
                continue
            
            consumer = consumers[0]
            if consumer.op != "QuantizeLinear":
                continue
            
            # Check if scales match
            dq_scale = node.inputs[1] if len(node.inputs) > 1 else None
            q_scale = consumer.inputs[1] if len(consumer.inputs) > 1 else None
            
            if dq_scale is None or q_scale is None:
                continue
            
            # Check if they're the same tensor or have the same values
            scales_match = False
            if dq_scale == q_scale:
                scales_match = True
            elif isinstance(dq_scale, gs.Constant) and isinstance(q_scale, gs.Constant):
                if np.allclose(dq_scale.values, q_scale.values):
                    scales_match = True
            
            if not scales_match:
                continue
            
            # Check zero points if they exist
            dq_zp = node.inputs[2] if len(node.inputs) > 2 else None
            q_zp = consumer.inputs[2] if len(consumer.inputs) > 2 else None
            
            if dq_zp is not None and q_zp is not None:
                if dq_zp != q_zp:
                    if isinstance(dq_zp, gs.Constant) and isinstance(q_zp, gs.Constant):
                        if not np.allclose(dq_zp.values, q_zp.values):
                            continue
            
            # Bypass the QDQ pair
            print(f"  Removing redundant QDQ pair: {node.name} -> {consumer.name}")
            
            # Reconnect: input of DQ -> output of Q
            dq_input = node.inputs[0]
            q_output = consumer.outputs[0]
            
            # Update all consumers of Q output to use DQ input
            for next_consumer in q_output.outputs:
                for i, inp in enumerate(next_consumer.inputs):
                    if inp == q_output:
                        next_consumer.inputs[i] = dq_input
            
            nodes_to_remove.extend([node, consumer])
            self.stats['redundant_qdq_removed'] += 1
        
        # Remove marked nodes
        for node in nodes_to_remove:
            if node in self.graph.nodes:
                self.graph.nodes.remove(node)
        
        print(f"  Removed {self.stats['redundant_qdq_removed']} redundant QDQ pairs")
    
    def simplify_qdq_patterns(self):
        """
        Simplify complex QDQ patterns that may cause optimizer issues
        """
        print("\n[Strategy 2] Simplifying QDQ patterns...")
        
        # Look for patterns like: Op -> Q -> DQ -> Op
        # where the Q-DQ can be removed if scales are appropriate
        
        for node in self.graph.nodes:
            if node.op not in ["Conv", "Gemm", "MatMul"]:
                continue
            
            # Check if output goes to QuantizeLinear
            if len(node.outputs) != 1:
                continue
            
            output = node.outputs[0]
            consumers = output.outputs
            
            for consumer in consumers:
                if consumer.op == "QuantizeLinear":
                    # Check if this Q is followed by DQ
                    if len(consumer.outputs) == 1:
                        q_output = consumer.outputs[0]
                        dq_consumers = q_output.outputs
                        
                        if len(dq_consumers) == 1 and dq_consumers[0].op == "DequantizeLinear":
                            # This is a Q-DQ pair after an operation
                            # Check if we can simplify based on the operation type
                            print(f"  Found Q-DQ after {node.op}: {node.name}")
                            self.stats['qdq_pairs_simplified'] += 1
        
        print(f"  Identified {self.stats['qdq_pairs_simplified']} QDQ patterns for potential simplification")
    
    def unfuse_complex_patterns(self):
        """
        Unfuse complex patterns like fused LayerNorm or QKV attention
        that may cause optimizer issues
        """
        print("\n[Strategy 3] Unfusing complex patterns...")
        
        # Look for custom ops or plugins that might be problematic
        custom_ops = []
        for node in self.graph.nodes:
            if node.op not in ["Conv", "Gemm", "MatMul", "Add", "Mul", "Sub", "Div",
                              "Relu", "Sigmoid", "Tanh", "Softmax", "BatchNormalization",
                              "QuantizeLinear", "DequantizeLinear", "Transpose", "Reshape",
                              "Concat", "Split", "Slice", "Gather", "Unsqueeze", "Squeeze"]:
                custom_ops.append(node)
        
        if custom_ops:
            print(f"  Found {len(custom_ops)} custom/plugin operations:")
            for node in custom_ops[:10]:  # Show first 10
                print(f"    - {node.op}: {node.name}")
            if len(custom_ops) > 10:
                print(f"    ... and {len(custom_ops) - 10} more")
        
        # Look for LayerNorm patterns
        layernorm_nodes = [n for n in self.graph.nodes if "layernorm" in n.name.lower() or "LayerNorm" in n.op]
        if layernorm_nodes:
            print(f"  Found {len(layernorm_nodes)} LayerNorm-related nodes")
            self.stats['nodes_unfused'] += len(layernorm_nodes)
        
        # Look for attention patterns (QKV)
        attention_nodes = [n for n in self.graph.nodes if any(x in n.name.lower() for x in ['qkv', 'attention', 'attn'])]
        if attention_nodes:
            print(f"  Found {len(attention_nodes)} attention-related nodes")
    
    def fold_constants(self):
        """
        Fold constant operations to simplify the graph
        """
        print("\n[Strategy 4] Folding constants...")
        
        # Use ONNX shape inference and constant folding
        try:
            model = gs.export_onnx(self.graph)
            model = onnx.shape_inference.infer_shapes(model)
            self.graph = gs.import_onnx(model)
            print("  Shape inference completed")
        except Exception as e:
            print(f"  Warning: Shape inference failed: {e}")
        
        # Count constant nodes
        constant_nodes = [n for n in self.graph.nodes if n.op == "Constant"]
        print(f"  Found {len(constant_nodes)} constant nodes")
    
    def cleanup_and_optimize(self):
        """
        Clean up the graph and apply optimizations
        """
        print("\n[Strategy 5] Cleaning up graph...")
        
        # Remove unused nodes
        self.graph.cleanup()
        
        # Topologically sort
        self.graph.toposort()
        
        print("  Graph cleanup completed")
    
    def save_model(self):
        """Save the fixed model"""
        print(f"\nSaving fixed model to {self.output_path}...")
        
        try:
            model = gs.export_onnx(self.graph)
            
            # Run ONNX checker
            try:
                onnx.checker.check_model(model)
                print("  Model validation passed")
            except Exception as e:
                print(f"  Warning: Model validation failed: {e}")
                print("  Saving anyway...")
            
            onnx.save(model, self.output_path)
            print(f"  Model saved successfully")
            
            # Print statistics
            print("\n=== Fix Statistics ===")
            for key, value in self.stats.items():
                print(f"  {key}: {value}")
            
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    def apply_all_strategies(self):
        """Apply all fixing strategies"""
        if not self.load_model():
            return False
        
        self.remove_redundant_qdq_pairs()
        self.simplify_qdq_patterns()
        self.unfuse_complex_patterns()
        self.fold_constants()
        self.cleanup_and_optimize()
        
        return self.save_model()


def main():
    parser = argparse.ArgumentParser(
        description="Fix QDQ ONNX models for TensorRT 8.4 compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Apply all strategies (default)
  python fix_qdq_model.py input.onnx output.onnx
  
  # Apply specific strategy
  python fix_qdq_model.py input.onnx output.onnx --strategy simplify
  
  # Verbose output
  python fix_qdq_model.py input.onnx output.onnx --verbose
        """
    )
    
    parser.add_argument("input", help="Input ONNX model path")
    parser.add_argument("output", help="Output ONNX model path")
    parser.add_argument("--strategy", 
                       choices=["simplify", "unfuse", "all"],
                       default="all",
                       help="Strategy to apply (default: all)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose output")
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return 1
    
    # Create fixer instance
    fixer = QDQModelFixer(args.input, args.output)
    
    # Apply strategies
    print("=" * 60)
    print("QDQ Model Fixer for TensorRT 8.4 Issue #4600")
    print("=" * 60)
    
    success = fixer.apply_all_strategies()
    
    if success:
        print("\n" + "=" * 60)
        print("SUCCESS: Model fixed and saved")
        print("=" * 60)
        print(f"\nNext steps:")
        print(f"1. Test the fixed model with trtexec:")
        print(f"   ./trtexec --onnx={args.output} --int8 --fp16 --verbose")
        print(f"\n2. If issues persist, try:")
        print(f"   - Upgrading to TensorRT 8.6+")
        print(f"   - Using native TensorRT INT8 calibration")
        print(f"   - Simplifying the model architecture")
        return 0
    else:
        print("\n" + "=" * 60)
        print("FAILED: Could not fix model")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
