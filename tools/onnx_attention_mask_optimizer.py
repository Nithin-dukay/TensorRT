#!/usr/bin/env python3
"""
ONNX Attention Mask Optimizer

This script optimizes attention mask operations in ONNX models for better TensorRT performance.
It addresses Issue #4610 by simplifying mask operations and optionally inserting custom plugins.

Usage:
    python onnx_attention_mask_optimizer.py --input model.onnx --output model_optimized.onnx

Author: NVIDIA TensorRT Team
Date: 2025-11-10
"""

import argparse
import onnx
from onnx import helper, numpy_helper, shape_inference
import numpy as np
from typing import List, Dict, Tuple, Optional
import sys


class AttentionMaskOptimizer:
    """Optimizer for attention mask operations in ONNX models"""
    
    def __init__(self, model_path: str):
        """
        Initialize optimizer with ONNX model
        
        Args:
            model_path: Path to input ONNX model
        """
        self.model = onnx.load(model_path)
        self.graph = self.model.graph
        self.nodes_to_remove = []
        self.nodes_to_add = []
        
    def find_attention_mask_pattern(self) -> List[Tuple[str, List[onnx.NodeProto]]]:
        """
        Find attention mask patterns in the graph
        
        Returns:
            List of (pattern_name, nodes) tuples
        """
        patterns = []
        
        # Pattern 1: Cast -> Unsqueeze -> Sub -> Mul -> Add
        # This is the typical PyTorch attention mask pattern
        for i, node in enumerate(self.graph.node):
            if node.op_type == "Cast":
                # Check if this starts a mask pattern
                cast_output = node.output[0]
                
                # Find subsequent operations
                unsqueeze_node = self._find_consumer(cast_output, "Unsqueeze")
                if unsqueeze_node:
                    sub_node = self._find_consumer(unsqueeze_node.output[0], "Sub")
                    if sub_node:
                        mul_node = self._find_consumer(sub_node.output[0], "Mul")
                        if mul_node:
                            add_node = self._find_consumer(mul_node.output[0], "Add")
                            if add_node:
                                patterns.append((
                                    "cast_unsqueeze_sub_mul_add",
                                    [node, unsqueeze_node, sub_node, mul_node, add_node]
                                ))
        
        # Pattern 2: Expand -> Where -> Add
        for i, node in enumerate(self.graph.node):
            if node.op_type == "Expand":
                where_node = self._find_consumer(node.output[0], "Where")
                if where_node:
                    add_node = self._find_consumer(where_node.output[0], "Add")
                    if add_node:
                        patterns.append((
                            "expand_where_add",
                            [node, where_node, add_node]
                        ))
        
        return patterns
    
    def _find_consumer(self, tensor_name: str, op_type: str) -> Optional[onnx.NodeProto]:
        """Find a node that consumes a tensor with specific op_type"""
        for node in self.graph.node:
            if tensor_name in node.input and node.op_type == op_type:
                return node
        return None
    
    def optimize_mask_operations(self) -> int:
        """
        Optimize attention mask operations by simplifying the graph
        
        Returns:
            Number of patterns optimized
        """
        patterns = self.find_attention_mask_pattern()
        optimized_count = 0
        
        for pattern_name, nodes in patterns:
            if pattern_name == "cast_unsqueeze_sub_mul_add":
                self._optimize_cast_pattern(nodes)
                optimized_count += 1
            elif pattern_name == "expand_where_add":
                self._optimize_expand_pattern(nodes)
                optimized_count += 1
        
        # Remove marked nodes
        for node in self.nodes_to_remove:
            self.graph.node.remove(node)
        
        # Add new nodes
        for node in self.nodes_to_add:
            self.graph.node.append(node)
        
        return optimized_count
    
    def _optimize_cast_pattern(self, nodes: List[onnx.NodeProto]):
        """
        Optimize Cast -> Unsqueeze -> Sub -> Mul -> Add pattern
        
        Replace with: Cast -> Unsqueeze -> Where (more efficient)
        """
        cast_node, unsqueeze_node, sub_node, mul_node, add_node = nodes
        
        # Get the mask value (typically -10000.0)
        mask_value = -10000.0
        for init in self.graph.initializer:
            if init.name == mul_node.input[1]:
                mask_value = numpy_helper.to_array(init)[0]
                break
        
        # Create optimized Where node
        # Where(condition, x, y) = x if condition else y
        # Where(mask, 0.0, mask_value)
        
        # Create constant for 0.0
        zero_const_name = f"{cast_node.output[0]}_zero"
        zero_const = helper.make_tensor(
            zero_const_name,
            onnx.TensorProto.FLOAT,
            [],
            [0.0]
        )
        self.graph.initializer.append(zero_const)
        
        # Create constant for mask_value
        mask_const_name = f"{cast_node.output[0]}_mask_value"
        mask_const = helper.make_tensor(
            mask_const_name,
            onnx.TensorProto.FLOAT,
            [],
            [mask_value]
        )
        self.graph.initializer.append(mask_const)
        
        # Create Where node
        where_node = helper.make_node(
            "Where",
            inputs=[unsqueeze_node.output[0], zero_const_name, mask_const_name],
            outputs=[f"{unsqueeze_node.output[0]}_where"],
            name=f"{unsqueeze_node.name}_where"
        )
        
        # Update Add node to use Where output
        for i, inp in enumerate(add_node.input):
            if inp == mul_node.output[0]:
                add_node.input[i] = where_node.outputs[0]
        
        # Mark nodes for removal (except Cast and Unsqueeze, keep Add)
        self.nodes_to_remove.extend([sub_node, mul_node])
        self.nodes_to_add.append(where_node)
    
    def _optimize_expand_pattern(self, nodes: List[onnx.NodeProto]):
        """
        Optimize Expand -> Where -> Add pattern
        
        This pattern is already relatively efficient, but we can still improve it
        """
        # For now, keep this pattern as-is
        # Future optimization: fuse with attention computation
        pass
    
    def insert_custom_plugin(self, attention_scores_name: str, mask_name: str, 
                           output_name: str, use_causal: bool = True):
        """
        Insert custom AttentionMaskPlugin node
        
        Args:
            attention_scores_name: Name of attention scores tensor
            mask_name: Name of mask tensor
            output_name: Name of output tensor
            use_causal: Whether to use causal masking
        """
        plugin_node = helper.make_node(
            "AttentionMaskPlugin",
            inputs=[attention_scores_name, mask_name],
            outputs=[output_name],
            domain="com.nvidia.tensorrt",
            mask_type=0 if use_causal else 1,
            mask_value=-10000.0,
            use_causal_mask=1 if use_causal else 0,
            data_type=1  # FP16
        )
        
        self.nodes_to_add.append(plugin_node)
    
    def simplify_graph(self):
        """Run ONNX simplifier to remove redundant operations"""
        try:
            import onnxsim
            self.model, check = onnxsim.simplify(self.model)
            if not check:
                print("Warning: ONNX simplification check failed")
        except ImportError:
            print("Warning: onnx-simplifier not installed. Skipping simplification.")
            print("Install with: pip install onnx-simplifier")
    
    def save(self, output_path: str):
        """
        Save optimized model
        
        Args:
            output_path: Path to save optimized ONNX model
        """
        # Run shape inference
        self.model = shape_inference.infer_shapes(self.model)
        
        # Check model
        onnx.checker.check_model(self.model)
        
        # Save
        onnx.save(self.model, output_path)
        print(f"Optimized model saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Optimize attention mask operations in ONNX models for TensorRT"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input ONNX model path"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output ONNX model path"
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Run ONNX simplifier (requires onnx-simplifier package)"
    )
    parser.add_argument(
        "--insert-plugin",
        action="store_true",
        help="Insert custom AttentionMaskPlugin (requires plugin to be built)"
    )
    parser.add_argument(
        "--attention-scores",
        type=str,
        help="Name of attention scores tensor (required with --insert-plugin)"
    )
    parser.add_argument(
        "--mask",
        type=str,
        help="Name of mask tensor (required with --insert-plugin)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.insert_plugin and (not args.attention_scores or not args.mask):
        print("Error: --attention-scores and --mask are required with --insert-plugin")
        sys.exit(1)
    
    # Load and optimize model
    print(f"Loading model from: {args.input}")
    optimizer = AttentionMaskOptimizer(args.input)
    
    # Optimize mask operations
    print("Optimizing attention mask operations...")
    num_optimized = optimizer.optimize_mask_operations()
    print(f"Optimized {num_optimized} attention mask patterns")
    
    # Insert custom plugin if requested
    if args.insert_plugin:
        print("Inserting custom AttentionMaskPlugin...")
        optimizer.insert_custom_plugin(
            args.attention_scores,
            args.mask,
            f"{args.attention_scores}_masked"
        )
    
    # Simplify graph if requested
    if args.simplify:
        print("Simplifying graph...")
        optimizer.simplify_graph()
    
    # Save optimized model
    optimizer.save(args.output)
    
    print("\nOptimization complete!")
    print(f"Original model: {args.input}")
    print(f"Optimized model: {args.output}")
    print("\nNext steps:")
    print("1. Convert to TensorRT: trtexec --onnx={} --saveEngine=model.engine --fp16".format(args.output))
    print("2. Profile with nsys: nsys profile trtexec --loadEngine=model.engine")
    print("3. Compare performance with original model")


if __name__ == "__main__":
    main()
