#!/usr/bin/env python3
"""
SDPA Accuracy Validator

This utility provides comprehensive validation and analysis tools for
diagnosing ONNX and TensorRT output differences in SDPA models.

Features:
- Layer-by-layer output comparison
- Statistical analysis of differences
- Visualization of error distributions
- Automated workaround suggestions
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple, Optional
import numpy as np


class SDPAAccuracyValidator:
    """Validator for SDPA model accuracy between ONNX and TensorRT."""
    
    def __init__(self, model_path: str, verbose: bool = False):
        self.model_path = model_path
        self.verbose = verbose
        self.results = {}
        
    def log(self, message: str, level: str = "INFO"):
        """Log message with level."""
        if self.verbose or level in ["ERROR", "WARNING"]:
            prefix = {
                "INFO": "ℹ",
                "SUCCESS": "✓",
                "WARNING": "⚠",
                "ERROR": "✗"
            }.get(level, "•")
            print(f"{prefix} {message}")
    
    def load_onnx_model(self):
        """Load and inspect ONNX model."""
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError:
            self.log("ONNX package not found. Install with: pip install onnx", "ERROR")
            return None
        
        self.log(f"Loading ONNX model: {self.model_path}")
        model = onnx.load(self.model_path)
        
        # Extract model information
        info = {
            "ir_version": model.ir_version,
            "opset_version": model.opset_import[0].version if model.opset_import else None,
            "producer_name": model.producer_name,
            "producer_version": model.producer_version,
            "graph_name": model.graph.name,
            "num_nodes": len(model.graph.node),
            "inputs": [(i.name, i.type) for i in model.graph.input],
            "outputs": [(o.name, o.type) for o in model.graph.output],
        }
        
        # Find attention-related nodes
        attention_nodes = []
        for node in model.graph.node:
            if any(keyword in node.op_type.lower() for keyword in 
                   ['attention', 'matmul', 'softmax', 'reshape', 'transpose']):
                attention_nodes.append({
                    "name": node.name,
                    "op_type": node.op_type,
                    "inputs": list(node.input),
                    "outputs": list(node.output)
                })
        
        info["attention_nodes"] = attention_nodes
        
        self.log(f"Model loaded: {info['num_nodes']} nodes, "
                f"{len(attention_nodes)} attention-related nodes", "SUCCESS")
        
        return model, info
    
    def analyze_numerical_differences(
        self,
        onnx_output: np.ndarray,
        trt_output: np.ndarray,
        name: str = "output"
    ) -> Dict:
        """Analyze numerical differences between ONNX and TensorRT outputs."""
        
        self.log(f"Analyzing differences for: {name}")
        
        # Compute differences
        abs_diff = np.abs(onnx_output - trt_output)
        rel_diff = abs_diff / (np.abs(onnx_output) + 1e-8)
        
        # Statistical analysis
        analysis = {
            "name": name,
            "shape": onnx_output.shape,
            "dtype": str(onnx_output.dtype),
            "onnx_stats": {
                "mean": float(np.mean(onnx_output)),
                "std": float(np.std(onnx_output)),
                "min": float(np.min(onnx_output)),
                "max": float(np.max(onnx_output)),
                "median": float(np.median(onnx_output)),
            },
            "trt_stats": {
                "mean": float(np.mean(trt_output)),
                "std": float(np.std(trt_output)),
                "min": float(np.min(trt_output)),
                "max": float(np.max(trt_output)),
                "median": float(np.median(trt_output)),
            },
            "absolute_difference": {
                "mean": float(np.mean(abs_diff)),
                "std": float(np.std(abs_diff)),
                "min": float(np.min(abs_diff)),
                "max": float(np.max(abs_diff)),
                "median": float(np.median(abs_diff)),
                "p90": float(np.percentile(abs_diff, 90)),
                "p95": float(np.percentile(abs_diff, 95)),
                "p99": float(np.percentile(abs_diff, 99)),
            },
            "relative_difference": {
                "mean": float(np.mean(rel_diff)),
                "std": float(np.std(rel_diff)),
                "min": float(np.min(rel_diff)),
                "max": float(np.max(rel_diff)),
                "median": float(np.median(rel_diff)),
                "p90": float(np.percentile(rel_diff, 90)),
                "p95": float(np.percentile(rel_diff, 95)),
                "p99": float(np.percentile(rel_diff, 99)),
            }
        }
        
        # Tolerance checks
        tolerances = [
            (1e-5, 1e-5, "strict"),
            (1e-4, 1e-4, "moderate"),
            (1e-3, 1e-3, "relaxed"),
            (1e-2, 1e-2, "very_relaxed"),
        ]
        
        analysis["tolerance_checks"] = {}
        for atol, rtol, level in tolerances:
            passes = np.allclose(onnx_output, trt_output, atol=atol, rtol=rtol)
            analysis["tolerance_checks"][level] = {
                "atol": atol,
                "rtol": rtol,
                "passes": passes
            }
        
        # Print summary
        self.log(f"  Max absolute difference: {analysis['absolute_difference']['max']:.6e}")
        self.log(f"  Mean absolute difference: {analysis['absolute_difference']['mean']:.6e}")
        self.log(f"  Max relative difference: {analysis['relative_difference']['max']:.6e}")
        
        # Determine severity
        max_abs = analysis['absolute_difference']['max']
        max_rel = analysis['relative_difference']['max']
        
        if max_abs < 1e-5 and max_rel < 1e-5:
            severity = "NEGLIGIBLE"
            level = "SUCCESS"
        elif max_abs < 1e-3 and max_rel < 1e-3:
            severity = "MINOR"
            level = "INFO"
        elif max_abs < 1e-1 and max_rel < 1e-1:
            severity = "MODERATE"
            level = "WARNING"
        else:
            severity = "SEVERE"
            level = "ERROR"
        
        analysis["severity"] = severity
        self.log(f"  Severity: {severity}", level)
        
        return analysis
    
    def suggest_workarounds(self, analysis: Dict) -> List[str]:
        """Suggest workarounds based on analysis results."""
        
        suggestions = []
        severity = analysis.get("severity", "UNKNOWN")
        max_abs = analysis["absolute_difference"]["max"]
        max_rel = analysis["relative_difference"]["max"]
        
        if severity in ["SEVERE", "MODERATE"]:
            suggestions.append(
                "1. Mark intermediate tensors as debug outputs:\n"
                "   polygraphy run model.onnx --trt --onnxrt \\\n"
                "     --mark-debug /Reshape_6_output_0 \\\n"
                "     --validate"
            )
            
            suggestions.append(
                "2. Use relaxed tolerances for validation:\n"
                f"   --atol {max(1e-2, max_abs * 0.1):.2e} \\\n"
                f"   --rtol {max(1e-2, max_rel * 0.1):.2e}"
            )
            
            suggestions.append(
                "3. Disable aggressive optimizations:\n"
                "   config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)"
            )
            
            if severity == "SEVERE":
                suggestions.append(
                    "4. Consider using FP32 precision for attention layers:\n"
                    "   Modify model to force FP32 computation for SDPA"
                )
        
        elif severity == "MINOR":
            suggestions.append(
                "1. Adjust validation tolerances:\n"
                f"   --atol 1e-3 --rtol 1e-3"
            )
        
        else:
            suggestions.append(
                "No workarounds needed - differences are within acceptable range"
            )
        
        return suggestions
    
    def generate_report(self, output_path: str = "sdpa_validation_report.json"):
        """Generate comprehensive validation report."""
        
        self.log(f"Generating validation report: {output_path}")
        
        report = {
            "model_path": self.model_path,
            "results": self.results,
            "timestamp": None,  # Would add timestamp in production
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.log(f"Report saved to: {output_path}", "SUCCESS")
        
        # Generate human-readable summary
        summary_path = output_path.replace('.json', '_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("SDPA Accuracy Validation Report\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Model: {self.model_path}\n\n")
            
            if "analysis" in self.results:
                analysis = self.results["analysis"]
                f.write(f"Severity: {analysis.get('severity', 'UNKNOWN')}\n")
                f.write(f"Max Absolute Difference: {analysis['absolute_difference']['max']:.6e}\n")
                f.write(f"Max Relative Difference: {analysis['relative_difference']['max']:.6e}\n\n")
                
                f.write("Tolerance Checks:\n")
                for level, check in analysis["tolerance_checks"].items():
                    status = "PASS" if check["passes"] else "FAIL"
                    f.write(f"  {level}: {status} (atol={check['atol']}, rtol={check['rtol']})\n")
                
                f.write("\nRecommended Workarounds:\n")
                suggestions = self.suggest_workarounds(analysis)
                for suggestion in suggestions:
                    f.write(f"\n{suggestion}\n")
        
        self.log(f"Summary saved to: {summary_path}", "SUCCESS")
    
    def compare_outputs(
        self,
        onnx_output: np.ndarray,
        trt_output: np.ndarray,
        output_name: str = "output"
    ):
        """Compare ONNX and TensorRT outputs."""
        
        self.log(f"\nComparing outputs: {output_name}")
        self.log(f"ONNX output shape: {onnx_output.shape}")
        self.log(f"TensorRT output shape: {trt_output.shape}")
        
        if onnx_output.shape != trt_output.shape:
            self.log("Shape mismatch detected!", "ERROR")
            return
        
        # Perform analysis
        analysis = self.analyze_numerical_differences(
            onnx_output, trt_output, output_name
        )
        
        self.results["analysis"] = analysis
        
        # Suggest workarounds
        self.log("\nRecommended Workarounds:", "INFO")
        suggestions = self.suggest_workarounds(analysis)
        for suggestion in suggestions:
            print(f"\n{suggestion}")


def main():
    parser = argparse.ArgumentParser(
        description='SDPA Accuracy Validator - Diagnose ONNX/TensorRT differences'
    )
    parser.add_argument('model', type=str,
                        help='Path to ONNX model')
    parser.add_argument('--inspect', action='store_true',
                        help='Inspect model structure')
    parser.add_argument('--compare', type=str, nargs=2,
                        metavar=('ONNX_OUTPUT', 'TRT_OUTPUT'),
                        help='Compare ONNX and TensorRT outputs (NPZ files)')
    parser.add_argument('--report', type=str,
                        help='Generate validation report (JSON)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose output')
    
    args = parser.parse_args()
    
    validator = SDPAAccuracyValidator(args.model, args.verbose)
    
    if args.inspect:
        model, info = validator.load_onnx_model()
        if model:
            print("\n" + "="*80)
            print("MODEL INFORMATION")
            print("="*80)
            print(json.dumps(info, indent=2, default=str))
    
    if args.compare:
        onnx_path, trt_path = args.compare
        
        if not os.path.exists(onnx_path):
            print(f"Error: ONNX output file not found: {onnx_path}")
            sys.exit(1)
        
        if not os.path.exists(trt_path):
            print(f"Error: TensorRT output file not found: {trt_path}")
            sys.exit(1)
        
        # Load outputs
        onnx_data = np.load(onnx_path)
        trt_data = np.load(trt_path)
        
        # Compare each output
        for key in onnx_data.files:
            if key in trt_data.files:
                validator.compare_outputs(
                    onnx_data[key],
                    trt_data[key],
                    key
                )
    
    if args.report:
        validator.generate_report(args.report)
    
    if not (args.inspect or args.compare or args.report):
        parser.print_help()


if __name__ == '__main__':
    main()
