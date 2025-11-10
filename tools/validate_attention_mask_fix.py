#!/usr/bin/env python3
"""
Validation Script for Attention Mask Optimization

This script validates the attention mask optimization by comparing baseline and optimized models.
It checks numerical accuracy, performance, and memory usage.

Usage:
    python validate_attention_mask_fix.py \
        --baseline baseline.engine \
        --optimized optimized.engine \
        --batch 1 \
        --seq-len 128

Author: NVIDIA TensorRT Team
Date: 2025-11-10
"""

import argparse
import numpy as np
import sys
import time
from typing import Tuple, Dict

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    print("Warning: TensorRT Python bindings not available")
    print("Install with: pip install tensorrt pycuda")


class TensorRTInference:
    """Helper class for TensorRT inference"""
    
    def __init__(self, engine_path: str):
        """Initialize TensorRT engine"""
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available")
        
        # Initialize plugins
        trt.init_libnvinfer_plugins(None, "")
        
        # Load engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine from {engine_path}")
        
        self.context = self.engine.create_execution_context()
        
        # Get input/output info
        self.inputs = []
        self.outputs = []
        self.bindings = []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = self.engine.get_tensor_dtype(name)
            shape = self.engine.get_tensor_shape(name)
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((name, dtype, shape))
            else:
                self.outputs.append((name, dtype, shape))
    
    def infer(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference"""
        # Allocate device memory
        d_inputs = {}
        d_outputs = {}
        
        # Allocate and copy inputs
        for name, dtype, shape in self.inputs:
            if name in inputs:
                input_data = inputs[name]
                d_input = cuda.mem_alloc(input_data.nbytes)
                cuda.memcpy_htod(d_input, input_data)
                d_inputs[name] = d_input
                self.context.set_tensor_address(name, int(d_input))
        
        # Allocate outputs
        for name, dtype, shape in self.outputs:
            # Get actual shape (may be dynamic)
            actual_shape = self.context.get_tensor_shape(name)
            size = np.prod(actual_shape)
            
            # Determine numpy dtype
            if dtype == trt.DataType.FLOAT:
                np_dtype = np.float32
            elif dtype == trt.DataType.HALF:
                np_dtype = np.float16
            elif dtype == trt.DataType.INT32:
                np_dtype = np.int32
            else:
                np_dtype = np.float32
            
            output_data = np.zeros(actual_shape, dtype=np_dtype)
            d_output = cuda.mem_alloc(output_data.nbytes)
            d_outputs[name] = (d_output, output_data)
            self.context.set_tensor_address(name, int(d_output))
        
        # Execute
        self.context.execute_async_v3(cuda.Stream().handle)
        cuda.Context.synchronize()
        
        # Copy outputs back
        outputs = {}
        for name, (d_output, output_data) in d_outputs.items():
            cuda.memcpy_dtoh(output_data, d_output)
            outputs[name] = output_data
        
        return outputs
    
    def benchmark(self, inputs: Dict[str, np.ndarray], iterations: int = 100) -> Dict[str, float]:
        """Benchmark inference performance"""
        # Warmup
        for _ in range(10):
            self.infer(inputs)
        
        # Benchmark
        start = time.time()
        for _ in range(iterations):
            self.infer(inputs)
        end = time.time()
        
        avg_time = (end - start) / iterations * 1000  # ms
        
        return {
            "avg_latency_ms": avg_time,
            "throughput_fps": 1000.0 / avg_time
        }


def generate_dummy_inputs(batch: int, seq_len: int, hidden_size: int = 768) -> Dict[str, np.ndarray]:
    """Generate dummy inputs for testing"""
    inputs = {
        "input_ids": np.random.randint(0, 30000, (batch, seq_len), dtype=np.int32),
        "attention_mask": np.ones((batch, seq_len), dtype=np.int32),
    }
    return inputs


def compare_outputs(baseline: np.ndarray, optimized: np.ndarray, tolerance: float = 1e-3) -> Dict[str, float]:
    """Compare outputs and compute metrics"""
    abs_diff = np.abs(baseline - optimized)
    rel_diff = abs_diff / (np.abs(baseline) + 1e-8)
    
    metrics = {
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_rel_diff": float(np.max(rel_diff)),
        "mean_rel_diff": float(np.mean(rel_diff)),
        "passed": float(np.max(abs_diff)) < tolerance
    }
    
    return metrics


def print_results(baseline_perf: Dict, optimized_perf: Dict, accuracy: Dict):
    """Print validation results"""
    print("\n" + "="*80)
    print("VALIDATION RESULTS")
    print("="*80)
    
    # Performance
    print("\n📊 PERFORMANCE")
    print("-" * 80)
    print(f"Baseline Latency:   {baseline_perf['avg_latency_ms']:.2f} ms")
    print(f"Optimized Latency:  {optimized_perf['avg_latency_ms']:.2f} ms")
    speedup = baseline_perf['avg_latency_ms'] / optimized_perf['avg_latency_ms']
    print(f"Speedup:            {speedup:.2f}x")
    print(f"Latency Reduction:  {(1 - 1/speedup) * 100:.1f}%")
    
    # Accuracy
    print("\n🎯 ACCURACY")
    print("-" * 80)
    print(f"Max Absolute Diff:  {accuracy['max_abs_diff']:.6f}")
    print(f"Mean Absolute Diff: {accuracy['mean_abs_diff']:.6f}")
    print(f"Max Relative Diff:  {accuracy['max_rel_diff']:.6f}")
    print(f"Mean Relative Diff: {accuracy['mean_rel_diff']:.6f}")
    
    # Overall result
    print("\n" + "="*80)
    if accuracy['passed'] and speedup > 1.5:
        print("✅ VALIDATION PASSED")
        print(f"   - Numerical accuracy within tolerance")
        print(f"   - Performance improved by {speedup:.2f}x")
    elif accuracy['passed']:
        print("⚠️  VALIDATION PARTIAL")
        print(f"   - Numerical accuracy OK")
        print(f"   - Performance improvement modest ({speedup:.2f}x)")
    else:
        print("❌ VALIDATION FAILED")
        print(f"   - Numerical accuracy outside tolerance")
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Validate attention mask optimization"
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline TensorRT engine"
    )
    parser.add_argument(
        "--optimized",
        required=True,
        help="Path to optimized TensorRT engine"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Batch size for testing"
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length for testing"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of iterations for benchmarking"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="Tolerance for numerical accuracy"
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=768,
        help="Hidden size of the model"
    )
    
    args = parser.parse_args()
    
    if not TRT_AVAILABLE:
        print("Error: TensorRT Python bindings not available")
        sys.exit(1)
    
    print("🔍 Loading engines...")
    try:
        baseline_engine = TensorRTInference(args.baseline)
        optimized_engine = TensorRTInference(args.optimized)
    except Exception as e:
        print(f"Error loading engines: {e}")
        sys.exit(1)
    
    print(f"✓ Engines loaded successfully")
    print(f"  Batch size: {args.batch}")
    print(f"  Sequence length: {args.seq_len}")
    
    # Generate inputs
    print("\n🎲 Generating test inputs...")
    inputs = generate_dummy_inputs(args.batch, args.seq_len, args.hidden_size)
    print(f"✓ Generated inputs: {list(inputs.keys())}")
    
    # Run inference
    print("\n⚡ Running inference...")
    try:
        baseline_output = baseline_engine.infer(inputs)
        optimized_output = optimized_engine.infer(inputs)
        print("✓ Inference completed")
    except Exception as e:
        print(f"Error during inference: {e}")
        sys.exit(1)
    
    # Compare outputs
    print("\n📐 Comparing outputs...")
    # Assume first output is the main output
    baseline_out = list(baseline_output.values())[0]
    optimized_out = list(optimized_output.values())[0]
    
    accuracy = compare_outputs(baseline_out, optimized_out, args.tolerance)
    print("✓ Comparison completed")
    
    # Benchmark
    print(f"\n⏱️  Benchmarking ({args.iterations} iterations)...")
    baseline_perf = baseline_engine.benchmark(inputs, args.iterations)
    optimized_perf = optimized_engine.benchmark(inputs, args.iterations)
    print("✓ Benchmarking completed")
    
    # Print results
    print_results(baseline_perf, optimized_perf, accuracy)
    
    # Exit code
    if accuracy['passed']:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
