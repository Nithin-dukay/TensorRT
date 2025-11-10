#!/usr/bin/env python3
"""
Fixed ONNX to TensorRT INT8 QAT Engine Builder

This script addresses GitHub Issue #4532: build yolov8 QAT model int8 engine failed

Key fixes:
1. Use build_serialized_network() instead of deprecated build_engine()
2. Properly set dynamic ranges for all network layers
3. Add necessary builder flags for INT8 QAT
4. Handle tensor format compatibility issues
5. Add error handling and validation

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import onnx
import tensorrt as trt
import json
import os
import numpy as np
import argparse
import sys


def onnx2trt(onnx_model,
             trt_path,
             batch_size=1,
             log_level=trt.Logger.ERROR,
             max_workspace_size=1 << 30,
             device_id=0,
             mode='fp32',
             dynamic_range_file=None):
    """
    Convert ONNX model to TensorRT engine with INT8 QAT support.
    
    Args:
        onnx_model: Path to ONNX model or loaded ONNX model
        trt_path: Output path for TensorRT engine
        batch_size: Maximum batch size for the engine
        log_level: TensorRT logger level
        max_workspace_size: Maximum workspace size in bytes
        device_id: CUDA device ID
        mode: Precision mode ('fp32', 'fp16', 'int8')
        dynamic_range_file: Path to JSON file containing dynamic ranges for INT8
    
    Returns:
        TensorRT engine object
    """
    if os.path.exists(trt_path):
        print(f'The "{trt_path}" exists. Remove it and continue.')
        os.remove(trt_path)

    # Create builder and network
    logger = trt.Logger(log_level)
    builder = trt.Builder(logger)
    
    # Use EXPLICIT_BATCH flag for modern TensorRT
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)

    # Create ONNX parser
    parser = trt.OnnxParser(network, logger)

    # Load ONNX model
    if isinstance(onnx_model, str):
        onnx_model = onnx.load(onnx_model)

    # Parse ONNX model
    if not parser.parse(onnx_model.SerializeToString()):
        error_msgs = ''
        for error in range(parser.num_errors):
            error_msgs += f'{parser.get_error(error)}\n'
        raise RuntimeError(f'Failed to parse ONNX model:\n{error_msgs}')

    # Create builder configuration
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size)

    # Configure precision mode
    if mode == 'fp16':
        if not builder.platform_has_fast_fp16:
            print("Warning: FP16 is not supported on this platform")
        config.set_flag(trt.BuilderFlag.FP16)
    
    elif mode == 'int8':
        if not builder.platform_has_fast_int8:
            print("Warning: INT8 is not supported on this platform")
        
        # Set INT8 mode flag
        config.set_flag(trt.BuilderFlag.INT8)
        
        # For QAT models, we don't need calibration but we need dynamic ranges
        if dynamic_range_file:
            if not os.path.exists(dynamic_range_file):
                raise FileNotFoundError(f"Dynamic range file not found: {dynamic_range_file}")
            
            # Load dynamic ranges from JSON file
            with open(dynamic_range_file, 'r') as f:
                dynamic_range_data = json.load(f)
            
            # Extract blob_range from the JSON structure
            # Support both direct format and nested format (tensorrt.blob_range)
            if 'tensorrt' in dynamic_range_data and 'blob_range' in dynamic_range_data['tensorrt']:
                dynamic_range = dynamic_range_data['tensorrt']['blob_range']
            elif 'blob_range' in dynamic_range_data:
                dynamic_range = dynamic_range_data['blob_range']
            else:
                dynamic_range = dynamic_range_data
            
            print(f"Loaded {len(dynamic_range)} dynamic range entries")
            
            # Set dynamic ranges for network inputs
            for input_index in range(network.num_inputs):
                input_tensor = network.get_input(input_index)
                tensor_name = input_tensor.name
                
                if tensor_name in dynamic_range:
                    amax = float(dynamic_range[tensor_name])
                    input_tensor.dynamic_range = (-amax, amax)
                    print(f'Set dynamic range for input "{tensor_name}": [{-amax:.6f}, {amax:.6f}]')
                else:
                    print(f'Warning: No dynamic range found for input "{tensor_name}"')
            
            # Set dynamic ranges for all layers and their outputs
            tensors_with_range = 0
            tensors_without_range = []
            
            for layer_index in range(network.num_layers):
                layer = network.get_layer(layer_index)
                
                # Process all outputs of this layer
                for output_index in range(layer.num_outputs):
                    output_tensor = layer.get_output(output_index)
                    tensor_name = output_tensor.name
                    
                    if tensor_name in dynamic_range:
                        amax = float(dynamic_range[tensor_name])
                        # Ensure amax is positive and non-zero
                        if amax <= 0:
                            print(f'Warning: Invalid amax value {amax} for tensor "{tensor_name}", using default 1.0')
                            amax = 1.0
                        output_tensor.dynamic_range = (-amax, amax)
                        tensors_with_range += 1
                        if layer_index < 5 or layer_index >= network.num_layers - 5:  # Print first and last few
                            print(f'Set dynamic range for layer {layer_index} output "{tensor_name}": [{-amax:.6f}, {amax:.6f}]')
                    else:
                        tensors_without_range.append(tensor_name)
            
            print(f'\nSummary: Set dynamic ranges for {tensors_with_range} tensors')
            if tensors_without_range:
                print(f'Warning: {len(tensors_without_range)} tensors without dynamic range')
                if len(tensors_without_range) <= 10:
                    print(f'Tensors without range: {tensors_without_range}')
                else:
                    print(f'First 10 tensors without range: {tensors_without_range[:10]}')
        else:
            raise ValueError("INT8 mode requires dynamic_range_file for QAT models")
    
    # Additional flags for better INT8 performance and stability
    if mode == 'int8':
        # These flags help with INT8 engine building
        # PREFER_PRECISION_CONSTRAINTS: Prefer precision constraints over performance
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        
        # DIRECT_IO: Avoid reformatting at network boundaries
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
        
        # Optionally disable certain tactics that might cause issues
        # This can help avoid the "Impossible to reformat" error
        tactic_sources = config.get_tactic_sources()
        # You can selectively disable tactics if needed:
        # tactic_sources = tactic_sources & ~(1 << int(trt.TacticSource.CUDNN))
        config.set_tactic_sources(tactic_sources)

    # Build the engine
    print("\nBuilding TensorRT engine... This may take a while.")
    print(f"Mode: {mode}, Workspace: {max_workspace_size / (1024**3):.2f} GB")
    
    try:
        # Use build_serialized_network (modern API) instead of build_engine (deprecated)
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            raise RuntimeError("Failed to build engine. Check the logs above for errors.")
        
        print(f"Engine built successfully!")
        
    except Exception as e:
        print(f"Error during engine building: {e}")
        print("\nTroubleshooting tips:")
        print("1. Ensure all tensors have valid dynamic ranges in the JSON file")
        print("2. Check that the ONNX model is compatible with TensorRT")
        print("3. Try reducing workspace size if running out of memory")
        print("4. Verify CUDA and TensorRT versions are compatible")
        raise
    
    # Save the engine to file
    with open(trt_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Engine saved to: {trt_path}")
    
    # Deserialize and return the engine
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    if engine is None:
        raise RuntimeError("Failed to deserialize engine")
    
    print(f"Engine deserialized successfully")
    print(f"Number of bindings: {engine.num_bindings}")
    
    # Print engine information
    for i in range(engine.num_bindings):
        binding_name = engine.get_binding_name(i)
        binding_shape = engine.get_binding_shape(i)
        binding_dtype = engine.get_binding_dtype(i)
        is_input = engine.binding_is_input(i)
        print(f"  {'Input' if is_input else 'Output'} {i}: {binding_name}, shape={binding_shape}, dtype={binding_dtype}")
    
    return engine


def main():
    parser = argparse.ArgumentParser(
        description='Convert ONNX model to TensorRT engine with INT8 QAT support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build FP32 engine
  python onnx2trt_qat_fixed.py model.onnx output.engine --mode fp32
  
  # Build FP16 engine
  python onnx2trt_qat_fixed.py model.onnx output.engine --mode fp16
  
  # Build INT8 QAT engine
  python onnx2trt_qat_fixed.py model.onnx output.engine --mode int8 --dynamic-range dynamic_range.json
        """
    )
    
    parser.add_argument('onnx_model', type=str,
                        help='Path to ONNX model file')
    parser.add_argument('trt_path', type=str,
                        help='Output path for TensorRT engine')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Maximum batch size (default: 1)')
    parser.add_argument('--mode', type=str, default='fp32',
                        choices=['fp32', 'fp16', 'int8'],
                        help='Precision mode (default: fp32)')
    parser.add_argument('--dynamic-range', type=str, default=None,
                        help='Path to dynamic range JSON file (required for int8 mode)')
    parser.add_argument('--workspace', type=int, default=1024,
                        help='Maximum workspace size in MB (default: 1024)')
    parser.add_argument('--device', type=int, default=0,
                        help='CUDA device ID (default: 0)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode == 'int8' and args.dynamic_range is None:
        parser.error("--dynamic-range is required when --mode is int8")
    
    # Set log level
    log_level = trt.Logger.VERBOSE if args.verbose else trt.Logger.INFO
    
    # Convert workspace from MB to bytes
    workspace_size = args.workspace * (1024 * 1024)
    
    try:
        # Build engine
        engine = onnx2trt(
            onnx_model=args.onnx_model,
            trt_path=args.trt_path,
            batch_size=args.batch_size,
            log_level=log_level,
            max_workspace_size=workspace_size,
            device_id=args.device,
            mode=args.mode,
            dynamic_range_file=args.dynamic_range
        )
        
        print("\n" + "="*60)
        print("SUCCESS: Engine built and saved successfully!")
        print("="*60)
        
    except Exception as e:
        print("\n" + "="*60)
        print(f"ERROR: {e}")
        print("="*60)
        sys.exit(1)


if __name__ == '__main__':
    main()
