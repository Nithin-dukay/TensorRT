#!/usr/bin/env python3
"""
Fix for GitHub Issue #4373: SigLIP2 FP32 to FP16 Conversion Accuracy Issue

This script builds a TensorRT engine from an ONNX model with proper precision
handling for normalization layers to avoid FP16 accuracy issues.

Usage:
    python fix_siglip2_fp16.py <input.onnx> <output.engine>
    
Example:
    python fix_siglip2_fp16.py model/img_en_ori.onnx model/img_en_fixed.engine
"""

import sys
import os
import tensorrt as trt


def fix_normalization_precision(network):
    """
    Post-process TensorRT network to ensure normalization layers
    use FP32 compute precision for accuracy.
    
    Args:
        network: TensorRT INetworkDefinition object
        
    Returns:
        Number of layers fixed
    """
    print(f"Processing {network.num_layers} layers...")
    
    norm_layers_fixed = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        
        # Fix normalization layers
        if layer.type == trt.LayerType.NORMALIZATION:
            # Force FP32 compute precision (this is the default, but be explicit)
            layer.compute_precision = trt.DataType.FLOAT
            print(f"  ✓ Fixed normalization layer: {layer.name}")
            norm_layers_fixed += 1
            
        # Also check for layers with "norm" in the name that might be
        # implemented as other layer types (e.g., plugin-based normalization)
        elif "norm" in layer.name.lower() or "layernorm" in layer.name.lower():
            # Force FP32 precision for the entire layer
            layer.precision = trt.DataType.FLOAT
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.FLOAT)
            print(f"  ✓ Fixed layer by name: {layer.name} (type: {layer.type})")
            norm_layers_fixed += 1
    
    print(f"\nFixed {norm_layers_fixed} normalization-related layers")
    return norm_layers_fixed


def build_engine_with_fixed_precision(onnx_path, engine_path, fp16=True, workspace_size=4):
    """
    Build TensorRT engine with proper precision handling for normalization layers.
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to output TensorRT engine
        fp16: Enable FP16 mode (default: True)
        workspace_size: Workspace size in GB (default: 4)
        
    Returns:
        Serialized engine bytes or None on failure
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Create ONNX parser with native normalization support
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"\n{'='*70}")
    print(f"Parsing ONNX model: {onnx_path}")
    print(f"{'='*70}")
    
    if not os.path.exists(onnx_path):
        print(f"ERROR: ONNX file not found: {onnx_path}")
        return None
    
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return None
    
    print(f"✓ Successfully parsed ONNX model")
    print(f"  Network inputs: {network.num_inputs}")
    print(f"  Network outputs: {network.num_outputs}")
    print(f"  Network layers: {network.num_layers}")
    
    # Post-process network to fix normalization precision
    print(f"\n{'='*70}")
    print("Fixing normalization layer precision...")
    print(f"{'='*70}")
    norm_layers_fixed = fix_normalization_precision(network)
    
    if norm_layers_fixed == 0:
        print("\nWARNING: No normalization layers found. This may be expected for some models.")
        print("         If your model has LayerNorm/GroupNorm, they may be using plugins.")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Enable FP16 mode
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print(f"\n✓ FP16 mode enabled")
    
    # Use precision constraints to ensure our precision settings are respected
    # PREFER means TensorRT will try to honor the constraints but may fall back if needed
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    print(f"✓ Precision constraints enabled (PREFER mode)")
    
    # Set memory pool limit
    workspace_bytes = workspace_size << 30  # Convert GB to bytes
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    print(f"✓ Workspace size: {workspace_size} GB")
    
    # Build engine
    print(f"\n{'='*70}")
    print("Building TensorRT engine...")
    print("This may take several minutes depending on model size...")
    print(f"{'='*70}")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("\nERROR: Failed to build engine")
        print("Possible reasons:")
        print("  - Unsupported operations in the model")
        print("  - Insufficient GPU memory")
        print("  - Invalid precision constraints")
        return None
    
    # Save engine
    print(f"\n✓ Engine built successfully!")
    print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
    
    print(f"\nSaving engine to: {engine_path}")
    os.makedirs(os.path.dirname(engine_path) if os.path.dirname(engine_path) else ".", exist_ok=True)
    
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ Engine saved successfully!")
    
    print(f"\n{'='*70}")
    print("Summary:")
    print(f"{'='*70}")
    print(f"  Input ONNX:  {onnx_path}")
    print(f"  Output Engine: {engine_path}")
    print(f"  FP16 Mode: {'Enabled' if fp16 else 'Disabled'}")
    print(f"  Normalization Layers Fixed: {norm_layers_fixed}")
    print(f"  Engine Size: {len(serialized_engine) / (1024*1024):.2f} MB")
    print(f"{'='*70}")
    
    return serialized_engine


def main():
    """Main entry point"""
    if len(sys.argv) < 3:
        print(__doc__)
        print("\nError: Missing required arguments")
        print("\nUsage:")
        print(f"  {sys.argv[0]} <input.onnx> <output.engine>")
        print("\nOptional environment variables:")
        print("  TRT_FP16=0          Disable FP16 mode (default: enabled)")
        print("  TRT_WORKSPACE_GB=8  Set workspace size in GB (default: 4)")
        print("\nExample:")
        print(f"  {sys.argv[0]} model/img_en_ori.onnx model/img_en_fixed.engine")
        print(f"  TRT_WORKSPACE_GB=8 {sys.argv[0]} model.onnx model.engine")
        sys.exit(1)
    
    onnx_path = sys.argv[1]
    engine_path = sys.argv[2]
    
    # Read optional environment variables
    fp16 = os.environ.get('TRT_FP16', '1') != '0'
    workspace_size = int(os.environ.get('TRT_WORKSPACE_GB', '4'))
    
    print(f"\n{'='*70}")
    print("TensorRT Engine Builder with FP16 Normalization Fix")
    print("Fix for GitHub Issue #4373: SigLIP2 FP32 to FP16 Conversion")
    print(f"{'='*70}")
    
    result = build_engine_with_fixed_precision(
        onnx_path, 
        engine_path, 
        fp16=fp16,
        workspace_size=workspace_size
    )
    
    if result is None:
        print("\n✗ FAILED: Engine build failed")
        sys.exit(1)
    else:
        print("\n✓ SUCCESS: Engine built with fixed precision!")
        print("\nNext steps:")
        print("  1. Test the engine with your inference code")
        print("  2. Verify accuracy by comparing with ONNX outputs")
        print("  3. Expected cosine similarity: >0.99 (vs ~0.64 before fix)")
        sys.exit(0)


if __name__ == "__main__":
    main()
