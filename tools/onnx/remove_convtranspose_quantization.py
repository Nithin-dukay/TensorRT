#!/usr/bin/env python3
"""
ONNX Model Fixer for Quantized ConvTranspose Issue

This script detects and fixes quantized ConvTranspose patterns in ONNX models
that cause TensorRT engine build failures (Issue #4658).

The script:
1. Identifies QuantizeLinear nodes feeding into ConvTranspose operations
2. Removes problematic QuantizeLinear nodes
3. Adjusts the graph to maintain correctness
4. Generates a detailed report of changes

Usage:
    python remove_convtranspose_quantization.py --input model.onnx --output fixed_model.onnx

For more information, see: documents/quantized_convtranspose_issue.md
"""

import argparse
import sys
from typing import List, Tuple, Set
import logging

try:
    import onnx
    from onnx import helper, numpy_helper
    import numpy as np
except ImportError:
    print("Error: This script requires the 'onnx' package.")
    print("Install it with: pip install onnx")
    sys.exit(1)


class ConvTransposeQuantizationFixer:
    """Fixes quantized ConvTranspose patterns in ONNX models."""
    
    def __init__(self, model_path: str, verbose: bool = False):
        self.model_path = model_path
        self.verbose = verbose
        self.model = None
        self.graph = None
        self.modified_nodes = []
        self.removed_nodes = []
        
        # Setup logging
        log_level = logging.DEBUG if verbose else logging.INFO
        logging.basicConfig(
            level=log_level,
            format='%(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def load_model(self):
        """Load and validate the ONNX model."""
        self.logger.info(f"Loading ONNX model from: {self.model_path}")
        try:
            self.model = onnx.load(self.model_path)
            onnx.checker.check_model(self.model)
            self.graph = self.model.graph
            self.logger.info(f"Model loaded successfully. IR version: {self.model.ir_version}")
            self.logger.info(f"Graph contains {len(self.graph.node)} nodes")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def find_convtranspose_nodes(self) -> List[onnx.NodeProto]:
        """Find all ConvTranspose nodes in the graph."""
        convtranspose_nodes = []
        for node in self.graph.node:
            if node.op_type == "ConvTranspose":
                convtranspose_nodes.append(node)
        
        self.logger.info(f"Found {len(convtranspose_nodes)} ConvTranspose node(s)")
        return convtranspose_nodes
    
    def find_quantize_linear_nodes(self) -> dict:
        """Find all QuantizeLinear nodes and map their outputs."""
        quantize_nodes = {}
        for node in self.graph.node:
            if node.op_type == "QuantizeLinear":
                # Map output name to node
                quantize_nodes[node.output[0]] = node
        
        self.logger.info(f"Found {len(quantize_nodes)} QuantizeLinear node(s)")
        return quantize_nodes
    
    def get_node_by_output(self, output_name: str) -> onnx.NodeProto:
        """Find a node that produces the given output."""
        for node in self.graph.node:
            if output_name in node.output:
                return node
        return None
    
    def find_problematic_patterns(self) -> List[Tuple[onnx.NodeProto, onnx.NodeProto]]:
        """
        Find QuantizeLinear -> ConvTranspose patterns.
        Returns list of (QuantizeLinear node, ConvTranspose node) tuples.
        """
        convtranspose_nodes = self.find_convtranspose_nodes()
        quantize_nodes = self.find_quantize_linear_nodes()
        
        problematic_patterns = []
        
        for conv_node in convtranspose_nodes:
            # Check each input of ConvTranspose
            for input_idx, input_name in enumerate(conv_node.input):
                if input_name in quantize_nodes:
                    quant_node = quantize_nodes[input_name]
                    problematic_patterns.append((quant_node, conv_node, input_idx))
                    self.logger.warning(
                        f"Found problematic pattern: {quant_node.name} -> {conv_node.name} "
                        f"(input {input_idx})"
                    )
        
        return problematic_patterns
    
    def remove_quantize_node(self, quant_node: onnx.NodeProto, conv_node: onnx.NodeProto, 
                            input_idx: int):
        """
        Remove a QuantizeLinear node and reconnect the graph.
        
        Pattern: Input -> QuantizeLinear -> ConvTranspose
        Becomes: Input -> ConvTranspose
        """
        # Get the input to the QuantizeLinear node
        quant_input = quant_node.input[0]
        
        # Replace the ConvTranspose input with the QuantizeLinear's input
        conv_node.input[input_idx] = quant_input
        
        self.logger.info(
            f"Bypassing {quant_node.name}: "
            f"Connecting {quant_input} directly to {conv_node.name}"
        )
        
        self.modified_nodes.append(conv_node.name)
        self.removed_nodes.append(quant_node.name)
    
    def check_if_node_used_elsewhere(self, node: onnx.NodeProto) -> bool:
        """Check if a node's output is used by other nodes."""
        output_name = node.output[0]
        usage_count = 0
        
        for other_node in self.graph.node:
            if other_node.name != node.name:
                if output_name in other_node.input:
                    usage_count += 1
        
        return usage_count > 0
    
    def remove_unused_nodes(self):
        """Remove nodes that are no longer used in the graph."""
        nodes_to_remove = set(self.removed_nodes)
        
        # Keep only nodes that are not in the removal list
        new_nodes = []
        for node in self.graph.node:
            if node.name not in nodes_to_remove:
                new_nodes.append(node)
            else:
                self.logger.debug(f"Removing node: {node.name}")
        
        # Clear and rebuild the node list
        del self.graph.node[:]
        self.graph.node.extend(new_nodes)
    
    def fix_model(self) -> bool:
        """
        Apply fixes to the model.
        Returns True if any changes were made.
        """
        self.logger.info("Analyzing model for problematic patterns...")
        
        problematic_patterns = self.find_problematic_patterns()
        
        if not problematic_patterns:
            self.logger.info("✓ No problematic quantized ConvTranspose patterns found!")
            return False
        
        self.logger.warning(
            f"Found {len(problematic_patterns)} problematic pattern(s) that may cause "
            "TensorRT build failures"
        )
        
        # Fix each pattern
        for quant_node, conv_node, input_idx in problematic_patterns:
            self.remove_quantize_node(quant_node, conv_node, input_idx)
        
        # Remove unused nodes
        self.remove_unused_nodes()
        
        self.logger.info(f"✓ Fixed {len(problematic_patterns)} pattern(s)")
        return True
    
    def save_model(self, output_path: str):
        """Save the modified model."""
        self.logger.info(f"Saving fixed model to: {output_path}")
        try:
            # Validate the model before saving
            onnx.checker.check_model(self.model)
            onnx.save(self.model, output_path)
            self.logger.info("✓ Model saved successfully")
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            raise
    
    def print_report(self):
        """Print a summary report of changes."""
        print("\n" + "="*70)
        print("MODIFICATION REPORT")
        print("="*70)
        
        if not self.modified_nodes and not self.removed_nodes:
            print("No modifications were made to the model.")
        else:
            print(f"\nRemoved QuantizeLinear nodes: {len(self.removed_nodes)}")
            for node_name in self.removed_nodes:
                print(f"  - {node_name}")
            
            print(f"\nModified ConvTranspose nodes: {len(set(self.modified_nodes))}")
            for node_name in set(self.modified_nodes):
                print(f"  - {node_name}")
        
        print("\n" + "="*70)
        print("RECOMMENDATIONS")
        print("="*70)
        print("1. Verify the fixed model with: onnx.checker.check_model()")
        print("2. Test with ONNXRuntime: polygraphy run fixed_model.onnx --onnxrt")
        print("3. Build TensorRT engine: trtexec --onnx=fixed_model.onnx --saveEngine=test.engine")
        print("4. Compare accuracy between original and fixed models")
        print("\nFor more information, see: documents/quantized_convtranspose_issue.md")
        print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Fix quantized ConvTranspose patterns in ONNX models for TensorRT compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python remove_convtranspose_quantization.py --input model.onnx --output fixed_model.onnx
  
  # With verbose output
  python remove_convtranspose_quantization.py --input model.onnx --output fixed_model.onnx --verbose
  
  # Check only (no output file)
  python remove_convtranspose_quantization.py --input model.onnx --check-only

For more information about this issue, see:
  documents/quantized_convtranspose_issue.md
  https://github.com/NVIDIA/TensorRT/issues/4658
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input ONNX model"
    )
    
    parser.add_argument(
        "--output", "-o",
        help="Path to output fixed ONNX model (required unless --check-only is used)"
    )
    
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check for problematic patterns without modifying the model"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.check_only and not args.output:
        parser.error("--output is required unless --check-only is specified")
    
    try:
        # Create fixer instance
        fixer = ConvTransposeQuantizationFixer(args.input, verbose=args.verbose)
        
        # Load model
        fixer.load_model()
        
        # Fix model
        changes_made = fixer.fix_model()
        
        # Print report
        fixer.print_report()
        
        # Save if not check-only mode
        if not args.check_only:
            if changes_made:
                fixer.save_model(args.output)
                print(f"\n✓ Fixed model saved to: {args.output}")
            else:
                print("\n✓ No changes needed. Original model is compatible.")
                if args.output != args.input:
                    import shutil
                    shutil.copy(args.input, args.output)
                    print(f"  Copied original model to: {args.output}")
        
        # Exit with appropriate code
        sys.exit(0 if not changes_made else 0)
        
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
