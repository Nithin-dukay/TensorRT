#!/usr/bin/env python3
"""
Validate SDPA model accuracy between ONNX Runtime and TensorRT.

This script compares the outputs of ONNX Runtime and TensorRT inference
to identify numerical accuracy issues.

Usage:
    python validate_sdpa_accuracy.py --onnx-model sdpa_model.onnx
"""

import argparse
import numpy as np
import sys
from typing import Dict, Tuple, Optional

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime is required. Install with: pip install onnxruntime onnx")
    sys.exit(1)

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    print("Warning: TensorRT or pycuda not available. Will only run ONNX Runtime validation.")
    trt = None


class TensorRTInference:
    """TensorRT inference wrapper."""
    
    def __init__(self, onnx_path: str, precision: str = 'fp32', 
                 debug_tensors: Optional[list] = None):
        """
        Initialize TensorRT engine from ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            precision: Precision mode ('fp32', 'fp16', 'bf16')
            debug_tensors: List of tensor names to mark as debug outputs
        """
        if trt is None:
            raise RuntimeError("TensorRT is not available")
        
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = self._build_engine(onnx_path, precision, debug_tensors)
        self.context = self.engine.create_execution_context()
        
    def _build_engine(self, onnx_path: str, precision: str, 
                     debug_tensors: Optional[list]) -> trt.ICudaEngine:
        """Build TensorRT engine from ONNX model."""
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(f"ONNX Parser Error: {parser.get_error(error)}")
                raise RuntimeError("Failed to parse ONNX model")
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        # Set precision
        if precision == 'fp16':
            config.set_flag(trt.BuilderFlag.FP16)
        elif precision == 'bf16':
            config.set_flag(trt.BuilderFlag.BF16)
        
        # Enable strict types for better accuracy
        config.set_flag(trt.BuilderFlag.STRICT_TYPES)
        
        # Mark debug tensors
        if debug_tensors:
            for tensor_name in debug_tensors:
                for i in range(network.num_layers):
                    layer = network.get_layer(i)
                    for j in range(layer.num_outputs):
                        tensor = layer.get_output(j)
                        if tensor.name == tensor_name:
                            tensor.set_output_type(0, trt.DataType.FLOAT)
                            print(f"Marked {tensor_name} as debug tensor")
        
        # Build engine
        print(f"Building TensorRT engine with {precision} precision...")
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
        
        runtime = trt.Runtime(self.logger)
        return runtime.deserialize_cuda_engine(serialized_engine)
    
    def infer(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference with TensorRT."""
        # Allocate buffers
        bindings = []
        outputs = {}
        
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                # Input tensor
                input_data = inputs[tensor_name]
                self.context.set_input_shape(tensor_name, input_data.shape)
                d_input = cuda.mem_alloc(input_data.nbytes)
                cuda.memcpy_htod(d_input, input_data)
                bindings.append(int(d_input))
            else:
                # Output tensor
                shape = self.context.get_tensor_shape(tensor_name)
                dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
                output_data = np.empty(shape, dtype=dtype)
                d_output = cuda.mem_alloc(output_data.nbytes)
                bindings.append(int(d_output))
                outputs[tensor_name] = (output_data, d_output)
        
        # Execute inference
        self.context.execute_v2(bindings)
        
        # Copy outputs back to host
        results = {}
        for name, (output_data, d_output) in outputs.items():
            cuda.memcpy_dtoh(output_data, d_output)
            results[name] = output_data
        
        return results


def compare_outputs(onnx_output: np.ndarray, trt_output: np.ndarray,
                   atol: float = 1e-5, rtol: float = 1e-5) -> Tuple[bool, Dict]:
    """
    Compare ONNX and TensorRT outputs.
    
    Args:
        onnx_output: Output from ONNX Runtime
        trt_output: Output from TensorRT
        atol: Absolute tolerance
        rtol: Relative tolerance
    
    Returns:
        Tuple of (passed, metrics_dict)
    """
    # Compute differences
    abs_diff = np.abs(onnx_output - trt_output)
    rel_diff = abs_diff / (np.abs(onnx_output) + 1e-8)
    
    # Check if outputs match within tolerance
    passed = np.allclose(onnx_output, trt_output, atol=atol, rtol=rtol)
    
    # Compute metrics
    metrics = {
        'max_abs_diff': np.max(abs_diff),
        'mean_abs_diff': np.mean(abs_diff),
        'max_rel_diff': np.max(rel_diff),
        'mean_rel_diff': np.mean(rel_diff),
        'num_mismatches': np.sum(~np.isclose(onnx_output, trt_output, atol=atol, rtol=rtol)),
        'total_elements': onnx_output.size,
        'onnx_mean': np.mean(onnx_output),
        'onnx_std': np.std(onnx_output),
        'trt_mean': np.mean(trt_output),
        'trt_std': np.std(trt_output),
    }
    
    return passed, metrics


def validate_model(onnx_path: str, input_shapes: Dict[str, Tuple],
                  precision: str = 'fp32', atol: float = 1e-5, 
                  rtol: float = 1e-5, debug_tensors: Optional[list] = None,
                  seed: int = 42) -> bool:
    """
    Validate SDPA model accuracy.
    
    Args:
        onnx_path: Path to ONNX model
        input_shapes: Dictionary mapping input names to shapes
        precision: TensorRT precision mode
        atol: Absolute tolerance
        rtol: Relative tolerance
        debug_tensors: List of tensor names to mark as debug outputs
        seed: Random seed for reproducibility
    
    Returns:
        True if validation passed, False otherwise
    """
    np.random.seed(seed)
    
    # Generate random inputs
    inputs = {}
    for name, shape in input_shapes.items():
        inputs[name] = np.random.randn(*shape).astype(np.float32)
    
    print(f"\n{'='*80}")
    print(f"Validating SDPA Model: {onnx_path}")
    print(f"{'='*80}")
    print(f"Precision: {precision}")
    print(f"Tolerance: atol={atol}, rtol={rtol}")
    print(f"Input shapes: {input_shapes}")
    if debug_tensors:
        print(f"Debug tensors: {debug_tensors}")
    
    # Run ONNX Runtime inference
    print("\n[1/2] Running ONNX Runtime inference...")
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_inputs = {name: inputs[name] for name in inputs}
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_output = ort_outputs[0]
    print(f"  Output shape: {ort_output.shape}")
    print(f"  Output stats: mean={np.mean(ort_output):.6f}, std={np.std(ort_output):.6f}")
    
    # Run TensorRT inference if available
    if trt is not None:
        print("\n[2/2] Running TensorRT inference...")
        try:
            trt_inference = TensorRTInference(onnx_path, precision, debug_tensors)
            trt_outputs = trt_inference.infer(inputs)
            trt_output = trt_outputs['output']
            print(f"  Output shape: {trt_output.shape}")
            print(f"  Output stats: mean={np.mean(trt_output):.6f}, std={np.std(trt_output):.6f}")
            
            # Compare outputs
            print(f"\n{'='*80}")
            print("Accuracy Comparison")
            print(f"{'='*80}")
            passed, metrics = compare_outputs(ort_output, trt_output, atol, rtol)
            
            print(f"Status: {'PASSED ✓' if passed else 'FAILED ✗'}")
            print(f"\nError Metrics:")
            print(f"  Max absolute difference: {metrics['max_abs_diff']:.6e}")
            print(f"  Mean absolute difference: {metrics['mean_abs_diff']:.6e}")
            print(f"  Max relative difference: {metrics['max_rel_diff']:.6e}")
            print(f"  Mean relative difference: {metrics['mean_rel_diff']:.6e}")
            print(f"  Mismatched elements: {metrics['num_mismatches']} / {metrics['total_elements']}")
            print(f"  Mismatch rate: {100.0 * metrics['num_mismatches'] / metrics['total_elements']:.2f}%")
            
            if not passed:
                print(f"\n⚠ Validation FAILED!")
                print(f"  Required tolerance: abs={atol}, rel={rtol}")
                print(f"  Minimum required: abs={metrics['max_abs_diff']:.6e} OR rel={metrics['max_rel_diff']:.6e}")
                print(f"\nRecommendations:")
                print(f"  1. Try using --explicit-ops when exporting the model")
                print(f"  2. Use --debug-tensors to prevent aggressive fusion")
                print(f"  3. Increase tolerance if acceptable for your application")
                print(f"  4. Use FP32 precision for better accuracy")
            
            return passed
            
        except Exception as e:
            print(f"Error running TensorRT inference: {e}")
            return False
    else:
        print("\n[2/2] Skipping TensorRT inference (not available)")
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Validate SDPA model accuracy between ONNX Runtime and TensorRT'
    )
    parser.add_argument(
        '--onnx-model',
        type=str,
        required=True,
        help='Path to ONNX model'
    )
    parser.add_argument(
        '--input-shapes',
        type=str,
        default='query:[8,1,16,1008,72],key:[8,1,16,1008,72],value:[8,1,16,1008,72]',
        help='Input shapes in format name:[shape],name:[shape],...'
    )
    parser.add_argument(
        '--precision',
        type=str,
        choices=['fp32', 'fp16', 'bf16'],
        default='fp32',
        help='TensorRT precision mode'
    )
    parser.add_argument(
        '--tolerance',
        type=str,
        default='abs=1e-5,rel=1e-5',
        help='Tolerance in format abs=value,rel=value'
    )
    parser.add_argument(
        '--debug-tensors',
        type=str,
        help='Comma-separated list of tensor names to mark as debug outputs'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Parse input shapes
    input_shapes = {}
    for item in args.input_shapes.split(','):
        name, shape_str = item.split(':')
        shape = tuple(map(int, shape_str.strip('[]').split(',')))
        input_shapes[name] = shape
    
    # Parse tolerance
    tolerance = {}
    for item in args.tolerance.split(','):
        key, value = item.split('=')
        tolerance[key] = float(value)
    
    # Parse debug tensors
    debug_tensors = None
    if args.debug_tensors:
        debug_tensors = [t.strip() for t in args.debug_tensors.split(',')]
    
    # Validate model
    passed = validate_model(
        onnx_path=args.onnx_model,
        input_shapes=input_shapes,
        precision=args.precision,
        atol=tolerance.get('abs', 1e-5),
        rtol=tolerance.get('rel', 1e-5),
        debug_tensors=debug_tensors,
        seed=args.seed
    )
    
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
