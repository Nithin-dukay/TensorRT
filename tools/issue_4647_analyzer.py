#!/usr/bin/env python3
"""
Analysis tool for GitHub Issue #4647: ONNX and TensorRT output differences

This script provides utilities to:
1. Compare ONNX and TensorRT outputs
2. Analyze error patterns
3. Identify problematic layers
4. Generate detailed reports

Usage:
    python3 issue_4647_analyzer.py --onnx-output onnx_out.npy --trt-output trt_out.npy
"""

import argparse
import numpy as np
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class OutputAnalyzer:
    """Analyzer for comparing ONNX and TensorRT outputs."""
    
    def __init__(self, onnx_output: np.ndarray, trt_output: np.ndarray):
        """
        Initialize the analyzer.
        
        Args:
            onnx_output: Output from ONNX Runtime
            trt_output: Output from TensorRT
        """
        self.onnx_output = onnx_output
        self.trt_output = trt_output
        
        if onnx_output.shape != trt_output.shape:
            raise ValueError(f"Shape mismatch: ONNX {onnx_output.shape} vs TRT {trt_output.shape}")
        
        self.shape = onnx_output.shape
        self.abs_diff = np.abs(onnx_output - trt_output)
        self.rel_diff = self._compute_relative_diff()
    
    def _compute_relative_diff(self) -> np.ndarray:
        """Compute relative difference, handling division by zero."""
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_diff = self.abs_diff / np.abs(self.onnx_output)
            rel_diff[~np.isfinite(rel_diff)] = 0
        return rel_diff
    
    def compute_statistics(self) -> Dict:
        """Compute comprehensive statistics about the differences."""
        stats = {
            'shape': self.shape,
            'total_elements': self.onnx_output.size,
            'onnx_stats': self._array_stats(self.onnx_output, 'ONNX'),
            'trt_stats': self._array_stats(self.trt_output, 'TRT'),
            'abs_diff_stats': self._array_stats(self.abs_diff, 'Absolute Difference'),
            'rel_diff_stats': self._array_stats(self.rel_diff, 'Relative Difference'),
            'error_metrics': self._compute_error_metrics(),
            'tolerance_analysis': self._analyze_tolerance(),
        }
        return stats
    
    def _array_stats(self, arr: np.ndarray, name: str) -> Dict:
        """Compute statistics for an array."""
        return {
            'name': name,
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'median': float(np.median(arr)),
            'p90': float(np.percentile(arr, 90)),
            'p95': float(np.percentile(arr, 95)),
            'p99': float(np.percentile(arr, 99)),
        }
    
    def _compute_error_metrics(self) -> Dict:
        """Compute various error metrics."""
        mse = np.mean((self.onnx_output - self.trt_output) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(self.abs_diff)
        
        # Compute MAPE (Mean Absolute Percentage Error)
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = np.mean(np.abs((self.onnx_output - self.trt_output) / self.onnx_output)) * 100
            if not np.isfinite(mape):
                mape = float('inf')
        
        # Compute correlation
        correlation = np.corrcoef(self.onnx_output.flatten(), self.trt_output.flatten())[0, 1]
        
        return {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'correlation': float(correlation),
            'max_abs_error': float(np.max(self.abs_diff)),
            'max_rel_error': float(np.max(self.rel_diff)),
        }
    
    def _analyze_tolerance(self) -> Dict:
        """Analyze what tolerance would be needed to pass validation."""
        tolerances = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
        
        results = {}
        for tol in tolerances:
            abs_pass = np.all(self.abs_diff <= tol)
            rel_pass = np.all(self.rel_diff <= tol)
            both_pass = abs_pass or rel_pass
            
            results[f'tol_{tol}'] = {
                'absolute_pass': bool(abs_pass),
                'relative_pass': bool(rel_pass),
                'either_pass': bool(both_pass),
                'abs_violations': int(np.sum(self.abs_diff > tol)),
                'rel_violations': int(np.sum(self.rel_diff > tol)),
            }
        
        # Find minimum required tolerance
        min_abs_tol = float(np.max(self.abs_diff))
        min_rel_tol = float(np.max(self.rel_diff))
        
        results['minimum_required'] = {
            'absolute': min_abs_tol,
            'relative': min_rel_tol,
        }
        
        return results
    
    def find_problematic_regions(self, threshold: float = 1e-3) -> List[Tuple]:
        """
        Find regions with large errors.
        
        Args:
            threshold: Error threshold for identifying problematic regions
            
        Returns:
            List of (index, abs_error, rel_error) tuples
        """
        problematic = []
        
        # Flatten arrays for easier indexing
        abs_flat = self.abs_diff.flatten()
        rel_flat = self.rel_diff.flatten()
        
        # Find indices where error exceeds threshold
        bad_indices = np.where(abs_flat > threshold)[0]
        
        for idx in bad_indices[:100]:  # Limit to first 100
            multi_idx = np.unravel_index(idx, self.shape)
            problematic.append({
                'index': multi_idx,
                'abs_error': float(abs_flat[idx]),
                'rel_error': float(rel_flat[idx]),
                'onnx_value': float(self.onnx_output.flatten()[idx]),
                'trt_value': float(self.trt_output.flatten()[idx]),
            })
        
        return problematic
    
    def generate_report(self, output_file: Optional[str] = None) -> str:
        """
        Generate a comprehensive analysis report.
        
        Args:
            output_file: Optional file path to save the report
            
        Returns:
            Report as a string
        """
        stats = self.compute_statistics()
        problematic = self.find_problematic_regions()
        
        report_lines = [
            "="*80,
            "ONNX vs TensorRT Output Analysis Report",
            "="*80,
            "",
            "## Shape Information",
            f"Output shape: {stats['shape']}",
            f"Total elements: {stats['total_elements']:,}",
            "",
            "## ONNX Runtime Output Statistics",
            self._format_stats(stats['onnx_stats']),
            "",
            "## TensorRT Output Statistics",
            self._format_stats(stats['trt_stats']),
            "",
            "## Absolute Difference Statistics",
            self._format_stats(stats['abs_diff_stats']),
            "",
            "## Relative Difference Statistics",
            self._format_stats(stats['rel_diff_stats']),
            "",
            "## Error Metrics",
            f"MSE (Mean Squared Error):     {stats['error_metrics']['mse']:.6e}",
            f"RMSE (Root Mean Squared):     {stats['error_metrics']['rmse']:.6e}",
            f"MAE (Mean Absolute Error):    {stats['error_metrics']['mae']:.6e}",
            f"MAPE (Mean Abs % Error):      {stats['error_metrics']['mape']:.2f}%",
            f"Correlation:                  {stats['error_metrics']['correlation']:.6f}",
            f"Max Absolute Error:           {stats['error_metrics']['max_abs_error']:.6e}",
            f"Max Relative Error:           {stats['error_metrics']['max_rel_error']:.6e}",
            "",
            "## Tolerance Analysis",
            f"Minimum required absolute tolerance: {stats['tolerance_analysis']['minimum_required']['absolute']:.6e}",
            f"Minimum required relative tolerance: {stats['tolerance_analysis']['minimum_required']['relative']:.6e}",
            "",
            "Validation at different tolerances:",
        ]
        
        for tol_key, tol_data in stats['tolerance_analysis'].items():
            if tol_key.startswith('tol_'):
                tol_val = tol_key.replace('tol_', '')
                status = "✓ PASS" if tol_data['either_pass'] else "✗ FAIL"
                report_lines.append(
                    f"  {tol_val}: {status} "
                    f"(abs: {tol_data['abs_violations']:,} violations, "
                    f"rel: {tol_data['rel_violations']:,} violations)"
                )
        
        report_lines.extend([
            "",
            "## Problematic Regions (Top 10)",
            "Regions with largest absolute errors:",
            "",
        ])
        
        for i, region in enumerate(problematic[:10], 1):
            report_lines.append(
                f"{i}. Index {region['index']}: "
                f"abs_err={region['abs_error']:.6e}, "
                f"rel_err={region['rel_error']:.6e}, "
                f"onnx={region['onnx_value']:.6f}, "
                f"trt={region['trt_value']:.6f}"
            )
        
        report_lines.extend([
            "",
            "## Recommendations",
            "",
        ])
        
        # Add recommendations based on error magnitude
        max_abs_err = stats['error_metrics']['max_abs_error']
        if max_abs_err > 1.0:
            report_lines.append("⚠ CRITICAL: Very large errors detected (>1.0)")
            report_lines.append("  - This indicates a serious numerical issue")
            report_lines.append("  - Try the --mark-debug workaround")
            report_lines.append("  - Consider using FP16 instead of BF16")
        elif max_abs_err > 1e-2:
            report_lines.append("⚠ WARNING: Significant errors detected (>0.01)")
            report_lines.append("  - Errors may impact model accuracy")
            report_lines.append("  - Apply the --mark-debug workaround")
            report_lines.append("  - Validate end-to-end model performance")
        elif max_abs_err > 1e-4:
            report_lines.append("ℹ INFO: Moderate errors detected (>0.0001)")
            report_lines.append("  - Errors are within acceptable range for many applications")
            report_lines.append("  - Monitor model accuracy in production")
        else:
            report_lines.append("✓ GOOD: Errors are very small (<0.0001)")
            report_lines.append("  - Outputs match well between ONNX and TensorRT")
        
        report_lines.extend([
            "",
            "="*80,
        ])
        
        report = "\n".join(report_lines)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)
            print(f"Report saved to: {output_file}")
        
        return report
    
    def _format_stats(self, stats: Dict) -> str:
        """Format statistics dictionary as a string."""
        lines = [
            f"  Mean:   {stats['mean']:.6e}",
            f"  Std:    {stats['std']:.6e}",
            f"  Min:    {stats['min']:.6e}",
            f"  Max:    {stats['max']:.6e}",
            f"  Median: {stats['median']:.6e}",
            f"  P90:    {stats['p90']:.6e}",
            f"  P95:    {stats['p95']:.6e}",
            f"  P99:    {stats['p99']:.6e}",
        ]
        return "\n".join(lines)
    
    def save_statistics(self, output_file: str):
        """Save statistics as JSON."""
        stats = self.compute_statistics()
        
        # Convert numpy types to Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_types(item) for item in obj]
            return obj
        
        stats = convert_types(stats)
        
        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"Statistics saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze differences between ONNX and TensorRT outputs'
    )
    parser.add_argument('--onnx-output', type=str, required=True,
                        help='Path to ONNX Runtime output (.npy file)')
    parser.add_argument('--trt-output', type=str, required=True,
                        help='Path to TensorRT output (.npy file)')
    parser.add_argument('--report', type=str,
                        help='Path to save analysis report')
    parser.add_argument('--json', type=str,
                        help='Path to save statistics as JSON')
    parser.add_argument('--threshold', type=float, default=1e-3,
                        help='Error threshold for identifying problematic regions')
    
    args = parser.parse_args()
    
    # Load outputs
    print(f"Loading ONNX output from: {args.onnx_output}")
    onnx_output = np.load(args.onnx_output)
    
    print(f"Loading TensorRT output from: {args.trt_output}")
    trt_output = np.load(args.trt_output)
    
    # Create analyzer
    print("\nAnalyzing outputs...")
    analyzer = OutputAnalyzer(onnx_output, trt_output)
    
    # Generate report
    report_file = args.report or 'analysis_report.txt'
    report = analyzer.generate_report(report_file)
    
    # Print report to console
    print("\n" + report)
    
    # Save JSON statistics if requested
    if args.json:
        analyzer.save_statistics(args.json)
    
    # Determine exit code based on error magnitude
    stats = analyzer.compute_statistics()
    max_abs_err = stats['error_metrics']['max_abs_error']
    
    if max_abs_err > 1.0:
        print("\n⚠ CRITICAL: Very large errors detected")
        return 2
    elif max_abs_err > 1e-2:
        print("\n⚠ WARNING: Significant errors detected")
        return 1
    else:
        print("\n✓ Analysis complete")
        return 0


if __name__ == '__main__':
    sys.exit(main())
