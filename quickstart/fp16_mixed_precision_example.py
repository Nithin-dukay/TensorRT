#!/usr/bin/env python3
"""
FP16 Mixed Precision Conversion Example for TensorRT 10.12+

This example demonstrates three approaches for converting models to FP16:
1. Strong typing with Polygraphy (recommended for TensorRT 10.12+)
2. Layer-level precision control (for mixed precision scenarios)
3. Legacy BuilderFlag.FP16 (deprecated but functional)

Use Case: Convert a model (e.g., ModernBERT) to FP16 while keeping
embedding and classifier layers in FP32 for better accuracy.

Requirements:
    - TensorRT 10.12+
    - Python 3.8+
    - ONNX model file

Usage:
    python fp16_mixed_precision_example.py --onnx model.onnx --output model.engine --method strong_typing
"""

import argparse
import os
import subprocess
import sys
from typing import List, Optional

import tensorrt as trt
import numpy as np


# TensorRT Logger
TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def method1_strong_typing_polygraphy(
    onnx_path: str,
    engine_path: str,
    fp16: bool = True,
    precision_constraints: str = "prefer",
    workspace_size: str = "4G",
    optimization_level: int = 3,
) -> bool:
    """
    Method 1: Strong Typing with Polygraphy (Recommended for TensorRT 10.12+)
    
    This is the recommended approach for new projects. It uses Polygraphy's
    convert command with the --strongly-typed flag.
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to output TensorRT engine
        fp16: Enable FP16 precision
        precision_constraints: Precision constraint mode ('none', 'prefer', 'obey')
        workspace_size: Workspace memory size (e.g., '4G', '2048M')
        optimization_level: Builder optimization level (0-5)
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*80)
    print("METHOD 1: Strong Typing with Polygraphy (Recommended)")
    print("="*80)
    
    cmd = [
        "polygraphy", "convert", onnx_path,
        "--convert-to", "trt",
        "--output", engine_path,
        "--strongly-typed",  # Enable strong typing (recommended for TensorRT 10.12+)
        f"--workspace", workspace_size,
        f"--builder-optimization-level", str(optimization_level),
        f"--precision-constraints", precision_constraints,
    ]
    
    if fp16:
        cmd.append("--fp16")
    
    print(f"Command: {' '.join(cmd)}")
    print("\nBuilding engine with strong typing...")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"\n✓ Engine built successfully: {engine_path}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error building engine: {e}")
        print(e.stderr)
        return False
    except FileNotFoundError:
        print("\n✗ Error: Polygraphy not found. Install with: pip install polygraphy")
        return False


def method2_layer_precision_control(
    onnx_path: str,
    engine_path: str,
    fp32_layer_keywords: Optional[List[str]] = None,
    workspace_size_gb: int = 4,
) -> bool:
    """
    Method 2: Layer-Level Precision Control (For Mixed Precision)
    
    This approach provides fine-grained control over individual layer precision.
    Ideal for keeping specific layers (embeddings, classifiers) in FP32 while
    running the rest of the model in FP16.
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to output TensorRT engine
        fp32_layer_keywords: List of keywords to identify layers that should stay in FP32
        workspace_size_gb: Workspace memory size in GB
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*80)
    print("METHOD 2: Layer-Level Precision Control (Mixed Precision)")
    print("="*80)
    
    if fp32_layer_keywords is None:
        # Default keywords for layers that should stay in FP32
        fp32_layer_keywords = [
            'embedding',      # Word/token embeddings
            'embeddings',     # Alternative naming
            'position',       # Position embeddings
            'classifier',     # Classification head
            'pooler',         # Pooling layer
            'output',         # Output layers
            'head',           # Model head
            'dense_output',   # Final dense layer
        ]
    
    print(f"Layers containing these keywords will be kept in FP32: {fp32_layer_keywords}")
    
    # Create builder and network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print(f"\nParsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('✗ ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print(f"✓ Successfully parsed ONNX model")
    print(f"  Total layers: {network.num_layers}")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, 
        workspace_size_gb * (1 << 30)  # Convert GB to bytes
    )
    
    # Enable FP16 mode globally
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Enable precision constraints to enforce layer-specific precision
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    
    print("\n" + "-"*80)
    print("Setting layer precision...")
    print("-"*80)
    
    fp32_count = 0
    fp16_count = 0
    
    # Iterate through layers and set precision
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer_name = layer.name
        layer_type = layer.type
        
        # Check if this layer should stay in FP32
        should_be_fp32 = any(
            keyword in layer_name.lower() 
            for keyword in fp32_layer_keywords
        )
        
        if should_be_fp32:
            # Keep this layer in FP32
            layer.precision = trt.DataType.FLOAT
            
            # Also set output type to ensure downstream layers receive FP32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.FLOAT)
            
            print(f"  [FP32] Layer {i:3d}: {layer_type} - {layer_name}")
            fp32_count += 1
        else:
            # Use FP16 for this layer
            layer.precision = trt.DataType.HALF
            fp16_count += 1
    
    print("-"*80)
    print(f"Precision summary: {fp32_count} layers in FP32, {fp16_count} layers in FP16")
    print("-"*80)
    
    # Build engine
    print("\nBuilding TensorRT engine (this may take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print('✗ ERROR: Failed to build the engine.')
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"\n✓ Engine built successfully: {engine_path}")
    print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
    
    return True


def method3_legacy_builderflag(
    onnx_path: str,
    engine_path: str,
    use_strict_types: bool = False,
    workspace_size_gb: int = 4,
) -> bool:
    """
    Method 3: Legacy BuilderFlag.FP16 (Deprecated but Functional)
    
    This approach uses the deprecated BuilderFlag.FP16. It still works in
    TensorRT 10.13 but is not recommended for new projects.
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to output TensorRT engine
        use_strict_types: Enable strict type constraints
        workspace_size_gb: Workspace memory size in GB
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*80)
    print("METHOD 3: Legacy BuilderFlag.FP16 (Deprecated)")
    print("="*80)
    print("⚠ WARNING: BuilderFlag.FP16 is deprecated in TensorRT 10.12+")
    print("⚠ This method is shown for reference only. Use Method 1 or 2 instead.")
    print("="*80)
    
    # Create builder and network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print(f"\nParsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('✗ ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print(f"✓ Successfully parsed ONNX model")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, 
        workspace_size_gb * (1 << 30)
    )
    
    # Enable FP16 mode (deprecated but still works)
    config.set_flag(trt.BuilderFlag.FP16)
    
    if use_strict_types:
        # Optional: Enable strict precision mode
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
        config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
        print("  Strict type constraints enabled")
    
    # Build engine
    print("\nBuilding TensorRT engine (this may take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print('✗ ERROR: Failed to build the engine.')
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"\n✓ Engine built successfully: {engine_path}")
    print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
    
    return True


def inspect_engine(engine_path: str):
    """
    Inspect a TensorRT engine and display information about its layers.
    
    Args:
        engine_path: Path to TensorRT engine file
    """
    print("\n" + "="*80)
    print("Engine Inspection")
    print("="*80)
    
    runtime = trt.Runtime(TRT_LOGGER)
    
    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if engine is None:
        print("✗ Failed to load engine")
        return
    
    print(f"Engine: {engine_path}")
    print(f"  Number of bindings: {engine.num_bindings}")
    print(f"  Number of optimization profiles: {engine.num_optimization_profiles}")
    
    print("\nBindings:")
    for i in range(engine.num_bindings):
        binding_name = engine.get_binding_name(i)
        binding_shape = engine.get_binding_shape(i)
        binding_dtype = engine.get_binding_dtype(i)
        is_input = engine.binding_is_input(i)
        
        print(f"  [{i}] {binding_name}")
        print(f"      Shape: {binding_shape}")
        print(f"      Type: {binding_dtype}")
        print(f"      Direction: {'INPUT' if is_input else 'OUTPUT'}")


def main():
    parser = argparse.ArgumentParser(
        description="FP16 Mixed Precision Conversion Example for TensorRT 10.12+",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Method 1: Strong typing with Polygraphy (recommended)
  python fp16_mixed_precision_example.py --onnx model.onnx --output model.engine --method strong_typing
  
  # Method 2: Layer-level precision control (mixed precision)
  python fp16_mixed_precision_example.py --onnx model.onnx --output model.engine --method layer_control
  
  # Method 3: Legacy BuilderFlag.FP16 (deprecated)
  python fp16_mixed_precision_example.py --onnx model.onnx --output model.engine --method legacy
  
  # Inspect an existing engine
  python fp16_mixed_precision_example.py --inspect model.engine
        """
    )
    
    parser.add_argument(
        '--onnx',
        type=str,
        help='Path to input ONNX model'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Path to output TensorRT engine'
    )
    
    parser.add_argument(
        '--method',
        type=str,
        choices=['strong_typing', 'layer_control', 'legacy', 'all'],
        default='strong_typing',
        help='Conversion method to use (default: strong_typing)'
    )
    
    parser.add_argument(
        '--fp32-keywords',
        type=str,
        nargs='+',
        help='Keywords to identify layers that should stay in FP32 (for layer_control method)'
    )
    
    parser.add_argument(
        '--workspace',
        type=int,
        default=4,
        help='Workspace size in GB (default: 4)'
    )
    
    parser.add_argument(
        '--precision-constraints',
        type=str,
        choices=['none', 'prefer', 'obey'],
        default='prefer',
        help='Precision constraints for strong typing method (default: prefer)'
    )
    
    parser.add_argument(
        '--inspect',
        type=str,
        help='Inspect an existing TensorRT engine'
    )
    
    args = parser.parse_args()
    
    # Handle inspection mode
    if args.inspect:
        inspect_engine(args.inspect)
        return
    
    # Validate required arguments
    if not args.onnx or not args.output:
        parser.error("--onnx and --output are required (unless using --inspect)")
    
    if not os.path.exists(args.onnx):
        print(f"✗ Error: ONNX file not found: {args.onnx}")
        sys.exit(1)
    
    print("="*80)
    print("FP16 Mixed Precision Conversion Example")
    print("="*80)
    print(f"Input ONNX: {args.onnx}")
    print(f"Output Engine: {args.output}")
    print(f"Method: {args.method}")
    print(f"Workspace: {args.workspace} GB")
    
    success = False
    
    # Execute selected method(s)
    if args.method == 'strong_typing' or args.method == 'all':
        success = method1_strong_typing_polygraphy(
            args.onnx,
            args.output if args.method != 'all' else args.output.replace('.engine', '_strong_typing.engine'),
            fp16=True,
            precision_constraints=args.precision_constraints,
            workspace_size=f"{args.workspace}G",
        )
    
    if args.method == 'layer_control' or args.method == 'all':
        success = method2_layer_precision_control(
            args.onnx,
            args.output if args.method != 'all' else args.output.replace('.engine', '_layer_control.engine'),
            fp32_layer_keywords=args.fp32_keywords,
            workspace_size_gb=args.workspace,
        )
    
    if args.method == 'legacy' or args.method == 'all':
        success = method3_legacy_builderflag(
            args.onnx,
            args.output if args.method != 'all' else args.output.replace('.engine', '_legacy.engine'),
            use_strict_types=False,
            workspace_size_gb=args.workspace,
        )
    
    # Summary
    print("\n" + "="*80)
    if success:
        print("✓ Conversion completed successfully!")
        print("\nNext steps:")
        print("  1. Test the engine with your inference code")
        print("  2. Validate accuracy against FP32 baseline")
        print("  3. Measure performance improvement")
        print(f"\nTo inspect the engine, run:")
        print(f"  python {sys.argv[0]} --inspect {args.output}")
    else:
        print("✗ Conversion failed. Please check the error messages above.")
    print("="*80)


if __name__ == '__main__':
    main()
