#!/usr/bin/env python3
"""
TensorRT Issue #4600 Fix Script
================================

This script helps diagnose and fix QDQ (Quantize-Dequantize) ONNX models
that fail with the error:
  Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error
  (Assertion !n23->cost.empty() failed. Node: )

Usage:
    python ISSUE_4600_FIX_SCRIPT.py --input model.onnx --output fixed_model.onnx

Requirements:
    pip install onnx onnx-graphsurgeon numpy
"""

import argparse
import sys
from typing import List, Dict, Set, Tuple
import logging

try:
    import onnx
    from onnx import helper, numpy_helper
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install required packages:")
    print("  pip install onnx onnx-graphsurgeon numpy")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QDQModelOptimizer:
    """Optimizer for QDQ ONNX models to fix TensorRT 8.4 compatibility issues."""
    
    def __init__(self, model_path: str):
        """
        Initialize the optimizer with an ONNX model.
        
        Args:
            model_path: Path to the input ONNX model
        """
        self.model_path = model_path
        self.graph = None
        self.model = None
        self.issues_found = []
        
    def load_model(self) -> bool:
        """Load the ONNX model using ONNX GraphSurgeon."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            self.model = onnx.load(self.model_path)
            self.graph = gs.import_onnx(self.model)
            logger.info(f"Model loaded successfully")
            logger.info(f"  Nodes: {len(self.graph.nodes)}")
            logger.info(f"  Inputs: {len(self.graph.inputs)}")
            logger.info(f"  Outputs: {len(self.graph.outputs)}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def analyze_model(self) -> Dict:
        """Analyze the model for potential issues."""
        logger.info("Analyzing model for QDQ patterns...")
        
        analysis = {
            'total_nodes': len(self.graph.nodes),
            'quantize_nodes': 0,
            'dequantize_nodes': 0,
            'qdq_pairs': 0,
            'layernorm_nodes': 0,
            'layernorm_with_qdq': 0,
            'matmul_nodes': 0,
            'matmul_with_qdq': 0,
            'attention_patterns': 0,
            'problematic_patterns': []
        }
        
        # Count QDQ nodes
        for node in self.graph.nodes:
            if node.op == 'QuantizeLinear':
                analysis['quantize_nodes'] += 1
            elif node.op == 'DequantizeLinear':
                analysis['dequantize_nodes'] += 1
            elif 'LayerNorm' in node.op or 'InstanceNormalization' in node.op:
                analysis['layernorm_nodes'] += 1
            elif node.op == 'MatMul':
                analysis['matmul_nodes'] += 1
        
        # Detect QDQ pairs
        qdq_pairs = self._find_qdq_pairs()
        analysis['qdq_pairs'] = len(qdq_pairs)
        
        # Detect problematic patterns
        analysis['problematic_patterns'] = self._find_problematic_patterns()
        
        # Log analysis results
        logger.info("Analysis Results:")
        logger.info(f"  Total nodes: {analysis['total_nodes']}")
        logger.info(f"  QuantizeLinear nodes: {analysis['quantize_nodes']}")
        logger.info(f"  DequantizeLinear nodes: {analysis['dequantize_nodes']}")
        logger.info(f"  QDQ pairs: {analysis['qdq_pairs']}")
        logger.info(f"  LayerNorm nodes: {analysis['layernorm_nodes']}")
        logger.info(f"  MatMul nodes: {analysis['matmul_nodes']}")
        logger.info(f"  Problematic patterns: {len(analysis['problematic_patterns'])}")
        
        return analysis
    
    def _find_qdq_pairs(self) -> List[Tuple]:
        """Find QuantizeLinear -> DequantizeLinear pairs."""
        qdq_pairs = []
        
        for node in self.graph.nodes:
            if node.op == 'QuantizeLinear':
                # Check if output goes to DequantizeLinear
                for output in node.outputs:
                    for consumer in output.outputs:
                        if consumer.op == 'DequantizeLinear':
                            qdq_pairs.append((node, consumer))
        
        return qdq_pairs
    
    def _find_problematic_patterns(self) -> List[Dict]:
        """Find patterns known to cause issues in TensorRT 8.4."""
        problematic = []
        
        for node in self.graph.nodes:
            # Pattern 1: LayerNorm with QDQ nodes
            if 'LayerNorm' in node.op or 'InstanceNormalization' in node.op:
                has_qdq_input = False
                has_qdq_output = False
                
                for inp in node.inputs:
                    if inp.inputs and inp.inputs[0].op == 'DequantizeLinear':
                        has_qdq_input = True
                
                for out in node.outputs:
                    if out.outputs and any(n.op == 'QuantizeLinear' for n in out.outputs):
                        has_qdq_output = True
                
                if has_qdq_input or has_qdq_output:
                    problematic.append({
                        'type': 'LayerNorm_with_QDQ',
                        'node': node.name,
                        'op': node.op,
                        'severity': 'high'
                    })
            
            # Pattern 2: Complex QKV attention patterns
            if node.op == 'MatMul':
                # Check for attention-like patterns (Q, K, V matmuls)
                if self._is_attention_pattern(node):
                    problematic.append({
                        'type': 'Attention_QDQ_pattern',
                        'node': node.name,
                        'op': node.op,
                        'severity': 'medium'
                    })
            
            # Pattern 3: Redundant QDQ pairs
            if node.op == 'DequantizeLinear':
                for out in node.outputs:
                    if out.outputs and len(out.outputs) == 1:
                        next_node = out.outputs[0]
                        if next_node.op == 'QuantizeLinear':
                            problematic.append({
                                'type': 'Redundant_QDQ_pair',
                                'node': node.name,
                                'op': 'DequantizeLinear->QuantizeLinear',
                                'severity': 'low'
                            })
        
        return problematic
    
    def _is_attention_pattern(self, node) -> bool:
        """Check if a MatMul node is part of an attention pattern."""
        # Simple heuristic: check if node name contains attention-related keywords
        name_lower = node.name.lower()
        return any(keyword in name_lower for keyword in 
                  ['attn', 'attention', 'query', 'key', 'value', 'qkv'])
    
    def optimize_model(self) -> bool:
        """Apply optimizations to fix known issues."""
        logger.info("Applying optimizations...")
        
        optimizations_applied = 0
        
        # Optimization 1: Remove redundant QDQ pairs
        optimizations_applied += self._remove_redundant_qdq_pairs()
        
        # Optimization 2: Fold constants
        logger.info("Folding constants...")
        self.graph.fold_constants()
        optimizations_applied += 1
        
        # Optimization 3: Clean up graph
        logger.info("Cleaning up graph...")
        self.graph.cleanup()
        optimizations_applied += 1
        
        # Optimization 4: Topological sort
        logger.info("Performing topological sort...")
        self.graph.toposort()
        optimizations_applied += 1
        
        logger.info(f"Applied {optimizations_applied} optimizations")
        return optimizations_applied > 0
    
    def _remove_redundant_qdq_pairs(self) -> int:
        """Remove redundant QuantizeLinear->DequantizeLinear pairs."""
        removed = 0
        
        nodes_to_remove = []
        
        for node in self.graph.nodes:
            if node.op == 'DequantizeLinear':
                # Check if this feeds directly into a QuantizeLinear
                for out in node.outputs:
                    if len(out.outputs) == 1:
                        next_node = out.outputs[0]
                        if next_node.op == 'QuantizeLinear':
                            # Check if scales match
                            if self._scales_match(node, next_node):
                                # Bypass this QDQ pair
                                logger.info(f"Removing redundant QDQ pair: {node.name} -> {next_node.name}")
                                
                                # Reconnect: input of DQ -> output of Q
                                input_tensor = node.inputs[0]
                                output_tensor = next_node.outputs[0]
                                
                                # Update all consumers of the Q output
                                for consumer in output_tensor.outputs:
                                    for i, inp in enumerate(consumer.inputs):
                                        if inp == output_tensor:
                                            consumer.inputs[i] = input_tensor
                                
                                nodes_to_remove.extend([node, next_node])
                                removed += 1
        
        # Remove marked nodes
        for node in nodes_to_remove:
            if node in self.graph.nodes:
                self.graph.nodes.remove(node)
        
        if removed > 0:
            logger.info(f"Removed {removed} redundant QDQ pairs")
        
        return removed
    
    def _scales_match(self, dq_node, q_node) -> bool:
        """Check if DequantizeLinear and QuantizeLinear have matching scales."""
        try:
            # Get scale inputs (second input for both Q and DQ)
            if len(dq_node.inputs) < 2 or len(q_node.inputs) < 2:
                return False
            
            dq_scale = dq_node.inputs[1]
            q_scale = q_node.inputs[1]
            
            # If both are constants, compare values
            if isinstance(dq_scale, gs.Constant) and isinstance(q_scale, gs.Constant):
                return np.allclose(dq_scale.values, q_scale.values)
            
            # If they reference the same tensor, they match
            return dq_scale == q_scale
        except:
            return False
    
    def save_model(self, output_path: str) -> bool:
        """Save the optimized model."""
        try:
            logger.info(f"Saving optimized model to {output_path}")
            
            # Export to ONNX
            model = gs.export_onnx(self.graph)
            
            # Run shape inference
            logger.info("Running shape inference...")
            model = onnx.shape_inference.infer_shapes(model)
            
            # Check model
            logger.info("Checking model validity...")
            onnx.checker.check_model(model)
            
            # Save
            onnx.save(model, output_path)
            logger.info(f"Model saved successfully")
            
            return True
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return False
    
    def generate_report(self, analysis: Dict, output_path: str = None):
        """Generate a detailed report of the analysis and fixes."""
        report = []
        report.append("=" * 80)
        report.append("TensorRT QDQ Model Analysis Report")
        report.append("=" * 80)
        report.append("")
        report.append(f"Input Model: {self.model_path}")
        report.append("")
        report.append("Model Statistics:")
        report.append(f"  Total nodes: {analysis['total_nodes']}")
        report.append(f"  QuantizeLinear nodes: {analysis['quantize_nodes']}")
        report.append(f"  DequantizeLinear nodes: {analysis['dequantize_nodes']}")
        report.append(f"  QDQ pairs: {analysis['qdq_pairs']}")
        report.append(f"  LayerNorm nodes: {analysis['layernorm_nodes']}")
        report.append(f"  MatMul nodes: {analysis['matmul_nodes']}")
        report.append("")
        
        if analysis['problematic_patterns']:
            report.append("Problematic Patterns Found:")
            report.append("")
            
            # Group by severity
            high_severity = [p for p in analysis['problematic_patterns'] if p['severity'] == 'high']
            medium_severity = [p for p in analysis['problematic_patterns'] if p['severity'] == 'medium']
            low_severity = [p for p in analysis['problematic_patterns'] if p['severity'] == 'low']
            
            if high_severity:
                report.append("  HIGH SEVERITY:")
                for pattern in high_severity:
                    report.append(f"    - {pattern['type']}: {pattern['node']} ({pattern['op']})")
                report.append("")
            
            if medium_severity:
                report.append("  MEDIUM SEVERITY:")
                for pattern in medium_severity:
                    report.append(f"    - {pattern['type']}: {pattern['node']} ({pattern['op']})")
                report.append("")
            
            if low_severity:
                report.append("  LOW SEVERITY:")
                for pattern in low_severity:
                    report.append(f"    - {pattern['type']}: {pattern['node']} ({pattern['op']})")
                report.append("")
        else:
            report.append("No problematic patterns found.")
            report.append("")
        
        report.append("Recommendations:")
        report.append("")
        
        if analysis['problematic_patterns']:
            report.append("  1. Upgrade to TensorRT 8.5 or later (STRONGLY RECOMMENDED)")
            report.append("  2. Use the optimized model generated by this script")
            report.append("  3. Try different trtexec flags:")
            report.append("     --workspace=4096")
            report.append("     --timingCacheFile=timing.cache")
            report.append("     --tacticSources=-CUDNN")
        else:
            report.append("  1. Model appears clean, but TensorRT 8.4 has known QDQ issues")
            report.append("  2. Upgrade to TensorRT 8.5+ is still recommended")
            report.append("  3. If issues persist, try adjusting builder flags")
        
        report.append("")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        # Print to console
        print("\n" + report_text)
        
        # Save to file if requested
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Fix QDQ ONNX models for TensorRT 8.4 compatibility',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze and fix a model
  python ISSUE_4600_FIX_SCRIPT.py --input model.onnx --output fixed_model.onnx
  
  # Analyze only (no output)
  python ISSUE_4600_FIX_SCRIPT.py --input model.onnx --analyze-only
  
  # Generate detailed report
  python ISSUE_4600_FIX_SCRIPT.py --input model.onnx --output fixed_model.onnx --report report.txt
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                       help='Input ONNX model path')
    parser.add_argument('--output', '-o',
                       help='Output ONNX model path')
    parser.add_argument('--analyze-only', action='store_true',
                       help='Only analyze the model without optimization')
    parser.add_argument('--report', '-r',
                       help='Save analysis report to file')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate arguments
    if not args.analyze_only and not args.output:
        parser.error("--output is required unless --analyze-only is specified")
    
    # Create optimizer
    optimizer = QDQModelOptimizer(args.input)
    
    # Load model
    if not optimizer.load_model():
        logger.error("Failed to load model. Exiting.")
        return 1
    
    # Analyze model
    analysis = optimizer.analyze_model()
    
    # Generate report
    optimizer.generate_report(analysis, args.report)
    
    # Optimize if requested
    if not args.analyze_only:
        if optimizer.optimize_model():
            if optimizer.save_model(args.output):
                logger.info("✓ Model optimization completed successfully")
                logger.info(f"✓ Optimized model saved to: {args.output}")
                logger.info("")
                logger.info("Next steps:")
                logger.info("  1. Test the optimized model with trtexec:")
                logger.info(f"     trtexec --onnx={args.output} --int8 --fp16 --workspace=4096")
                logger.info("  2. If issues persist, upgrade to TensorRT 8.5+")
                return 0
            else:
                logger.error("Failed to save optimized model")
                return 1
        else:
            logger.warning("No optimizations were applied")
            return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
