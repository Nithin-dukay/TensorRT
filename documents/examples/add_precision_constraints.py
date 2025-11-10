#!/usr/bin/env python3
"""
Example script for adding precision constraints to TensorRT layers
to avoid FP16 NaN issues (GitHub Issue #4502)

This script demonstrates how to:
1. Load an ONNX model
2. Build a TensorRT network
3. Identify and mark specific layers to run in FP32
4. Build an engine with mixed precision (FP16 + FP32 constraints)
"""

import argparse
import sys
from pathlib import Path

try:
    import tensorrt as trt
    from polygraphy.backend.trt import (
        CreateNetwork,
        NetworkFromOnnxPath,
        engine_from_network,
        EngineFromNetwork,
        TrtRunner,
    )
    from polygraphy.backend.onnxrt import OnnxrtRunner, SessionFromOnnx
    from polygraphy.comparator import Comparator
    from polygraphy import func
    from polygraphy.logger import G_LOGGER
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install: pip install tensorrt polygraphy onnxruntime")
    sys.exit(1)


def identify_problematic_layers(network, layer_names_to_mark_fp32):
    """
    Mark specific layers to run in FP32 precision.
    
    Args:
        network: TensorRT network
        layer_names_to_mark_fp32: List of layer names that should run in FP32
    
    Returns:
        Number of layers marked as FP32
    """
    marked_count = 0
    
    G_LOGGER.info(f"Scanning {network.num_layers} layers...")
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer_name = layer.name
        layer_type = layer.type
        
        # Check if this layer should be marked as FP32
        should_mark_fp32 = False
        
        # Option 1: Explicit layer name match
        if layer_name in layer_names_to_mark_fp32:
            should_mark_fp32 = True
            reason = "explicit name match"
        
        # Option 2: Mark by layer type (common problematic types)
        elif layer_type in [
            trt.LayerType.SOFTMAX,
            trt.LayerType.REDUCE,
            trt.LayerType.UNARY,  # exp, log, etc.
        ]:
            should_mark_fp32 = True
            reason = f"layer type {layer_type}"
        
        # Option 3: Mark layers with specific patterns in name
        elif any(pattern in layer_name.lower() for pattern in [
            'softmax', 'exp', 'log', 'norm', 'reduce'
        ]):
            should_mark_fp32 = True
            reason = "name pattern match"
        
        if should_mark_fp32:
            # Set layer precision to FP32
            layer.precision = trt.float32
            
            # Also set output types to FP32
            for j in range(layer.num_outputs):
                output = layer.get_output(j)
                if output.dtype in [trt.float32, trt.float16]:
                    layer.set_output_type(j, trt.float32)
            
            G_LOGGER.info(
                f"Marked layer {i}: '{layer_name}' (type: {layer_type}) "
                f"to run in FP32 - {reason}"
            )
            marked_count += 1
    
    return marked_count


def build_engine_with_constraints(
    onnx_path,
    engine_path,
    layer_names_to_mark_fp32=None,
    enable_fp16=True,
    workspace_size=1 << 30,  # 1 GB
):
    """
    Build a TensorRT engine with precision constraints.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save the engine
        layer_names_to_mark_fp32: List of layer names to run in FP32
        enable_fp16: Whether to enable FP16 mode
        workspace_size: Maximum workspace size in bytes
    
    Returns:
        Path to the saved engine
    """
    if layer_names_to_mark_fp32 is None:
        layer_names_to_mark_fp32 = []
    
    G_LOGGER.info(f"Building TensorRT engine from {onnx_path}")
    G_LOGGER.info(f"FP16 enabled: {enable_fp16}")
    G_LOGGER.info(f"Layers to mark as FP32: {len(layer_names_to_mark_fp32)}")
    
    # Create a network modifier function
    @func.extend(CreateNetwork())
    def add_precision_constraints(builder, network):
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
        
        if enable_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            G_LOGGER.info("FP16 mode enabled")
        
        # Use strongly typed network for better precision control
        config.set_flag(trt.BuilderFlag.STRONGLY_TYPED)
        
        # Mark layers for FP32
        marked_count = identify_problematic_layers(network, layer_names_to_mark_fp32)
        G_LOGGER.info(f"Marked {marked_count} layer(s) to run in FP32")
        
        return builder, network, config
    
    # Build the engine
    build_engine = EngineFromNetwork(
        NetworkFromOnnxPath(onnx_path),
        add_precision_constraints,
    )
    
    with build_engine() as engine:
        G_LOGGER.info(f"Engine built successfully")
        
        # Save the engine
        with open(engine_path, "wb") as f:
            f.write(engine.serialize())
        
        G_LOGGER.info(f"Engine saved to {engine_path}")
    
    return engine_path


def compare_outputs(onnx_path, engine_path, input_data=None):
    """
    Compare outputs between ONNX Runtime and TensorRT.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to TensorRT engine
        input_data: Optional input data dictionary
    
    Returns:
        Comparison results
    """
    G_LOGGER.info("Comparing ONNX Runtime vs TensorRT outputs...")
    
    # Create runners
    runners = [
        OnnxrtRunner(SessionFromOnnx(onnx_path)),
        TrtRunner(engine_path),
    ]
    
    # Run comparison
    run_results = Comparator.run(runners, data_loader=input_data)
    
    # Compare results
    compare_func = Comparator.simple(
        rtol=1e-2,  # Relaxed tolerance for FP16
        atol=1e-2,
        check_shapes=True,
    )
    
    results = compare_func(run_results)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine with precision constraints to avoid FP16 NaN issues"
    )
    parser.add_argument(
        "model",
        help="Path to ONNX model"
    )
    parser.add_argument(
        "-o", "--output",
        default="constrained_engine.trt",
        help="Output engine path (default: constrained_engine.trt)"
    )
    parser.add_argument(
        "--fp32-layers",
        nargs="+",
        default=[],
        help="Layer names to run in FP32 (space-separated)"
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 mode (use FP32 only)"
    )
    parser.add_argument(
        "--workspace",
        type=int,
        default=1024,
        help="Workspace size in MB (default: 1024)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare outputs with ONNX Runtime after building"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging verbosity
    if args.verbose:
        G_LOGGER.severity = G_LOGGER.VERBOSE
    
    # Validate input
    if not Path(args.model).exists():
        G_LOGGER.error(f"Model file not found: {args.model}")
        return 1
    
    # Build engine with constraints
    try:
        engine_path = build_engine_with_constraints(
            onnx_path=args.model,
            engine_path=args.output,
            layer_names_to_mark_fp32=args.fp32_layers,
            enable_fp16=not args.no_fp16,
            workspace_size=args.workspace * (1 << 20),  # Convert MB to bytes
        )
        
        G_LOGGER.success(f"Engine built successfully: {engine_path}")
        
        # Optionally compare outputs
        if args.compare:
            results = compare_outputs(args.model, engine_path)
            if results:
                G_LOGGER.success("Output comparison passed!")
            else:
                G_LOGGER.error("Output comparison failed!")
                return 1
        
        return 0
        
    except Exception as e:
        G_LOGGER.error(f"Failed to build engine: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
