#!/usr/bin/env python3
"""
Workaround script for TensorRT Issue #4641: CaskConvolution isConsistent Check Failed

This script provides multiple workaround strategies for users encountering the
"Cask convolution isConsistent check failed" error when building TensorRT engines
with dynamic input shapes.

Usage:
    python ISSUE_4641_WORKAROUND.py --model model.onnx --strategy [1|2|3|4]

Strategies:
    1: Adjust dynamic shape range to avoid problematic dimensions
    2: Disable CaskConvolution tactics
    3: Build multiple static engines
    4: Modify ONNX model to change convolution parameters
"""

import argparse
import sys
from pathlib import Path

try:
    import tensorrt as trt
    import numpy as np
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    print("Warning: TensorRT not available. Some strategies will not work.")

try:
    import onnx
    from onnx import helper, numpy_helper
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX not available. Strategy 4 will not work.")


class TRTLogger(trt.ILogger if TRT_AVAILABLE else object):
    """Custom TensorRT logger"""
    def __init__(self):
        if TRT_AVAILABLE:
            trt.ILogger.__init__(self)
        
    def log(self, severity, msg):
        if severity <= trt.Logger.WARNING:
            print(f"[TRT {severity}] {msg}")


def strategy_1_adjust_dynamic_range(model_path, output_path=None):
    """
    Strategy 1: Adjust dynamic shape range to avoid problematic dimensions
    
    This strategy modifies the dynamic shape range to use dimensions that are
    more likely to satisfy CaskConvolution's alignment requirements.
    
    Key changes:
    - Minimum height: 32 -> 64 (ensures better alignment)
    - Maximum height: 480 -> 448 (divisible by 64)
    - Maintains aspect ratios where possible
    """
    print("\n=== Strategy 1: Adjust Dynamic Shape Range ===")
    print("Modifying dynamic shape range to avoid problematic dimensions...")
    
    if not TRT_AVAILABLE:
        print("ERROR: TensorRT not available")
        return False
    
    # Recommended shape ranges that avoid the issue
    min_shapes = {
        'left_image': (1, 3, 64, 320),   # Changed from 32 to 64
        'right_image': (1, 3, 64, 320)
    }
    opt_shapes = {
        'left_image': (1, 3, 320, 320),
        'right_image': (1, 3, 320, 320)
    }
    max_shapes = {
        'left_image': (1, 3, 448, 640),  # Changed from 480 to 448
        'right_image': (1, 3, 448, 640)
    }
    
    print(f"\nRecommended shape ranges:")
    print(f"  Min: {min_shapes}")
    print(f"  Opt: {opt_shapes}")
    print(f"  Max: {max_shapes}")
    
    # Build engine with adjusted ranges
    try:
        logger = TRTLogger()
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        
        # Parse ONNX model
        with open(model_path, 'rb') as f:
            if not parser.parse(f.read()):
                print("ERROR: Failed to parse ONNX model")
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                return False
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB
        
        # Create optimization profile with adjusted ranges
        profile = builder.create_optimization_profile()
        for input_name in ['left_image', 'right_image']:
            profile.set_shape(input_name, 
                            min_shapes[input_name],
                            opt_shapes[input_name],
                            max_shapes[input_name])
        config.add_optimization_profile(profile)
        
        # Build engine
        print("\nBuilding TensorRT engine with adjusted shape ranges...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            return False
        
        # Save engine
        output_file = output_path or model_path.replace('.onnx', '_strategy1.engine')
        with open(output_file, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"✓ Successfully built engine: {output_file}")
        print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def strategy_2_disable_cask_tactics(model_path, output_path=None):
    """
    Strategy 2: Disable CaskConvolution tactics
    
    This strategy forces TensorRT to use alternative convolution implementations
    by disabling the CASK tactic source.
    """
    print("\n=== Strategy 2: Disable CaskConvolution Tactics ===")
    print("Building engine without CASK tactics...")
    
    if not TRT_AVAILABLE:
        print("ERROR: TensorRT not available")
        return False
    
    try:
        logger = TRTLogger()
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        
        # Parse ONNX model
        with open(model_path, 'rb') as f:
            if not parser.parse(f.read()):
                print("ERROR: Failed to parse ONNX model")
                return False
        
        # Configure builder with disabled CASK tactics
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        
        # Disable CASK tactics - use only CUBLAS, CUBLAS_LT, and CUDNN
        tactic_sources = (
            1 << int(trt.TacticSource.CUBLAS) |
            1 << int(trt.TacticSource.CUBLAS_LT) |
            1 << int(trt.TacticSource.CUDNN)
        )
        config.set_tactic_sources(tactic_sources)
        
        print("Disabled tactic sources: CASK (EDGE_MASK_CONVOLUTIONS, JIT_CONVOLUTIONS)")
        print("Enabled tactic sources: CUBLAS, CUBLAS_LT, CUDNN")
        
        # Create optimization profile with original ranges
        profile = builder.create_optimization_profile()
        min_shapes = {'left_image': (1, 3, 32, 320), 'right_image': (1, 3, 32, 320)}
        opt_shapes = {'left_image': (1, 3, 320, 320), 'right_image': (1, 3, 320, 320)}
        max_shapes = {'left_image': (1, 3, 480, 640), 'right_image': (1, 3, 480, 640)}
        
        for input_name in ['left_image', 'right_image']:
            profile.set_shape(input_name,
                            min_shapes[input_name],
                            opt_shapes[input_name],
                            max_shapes[input_name])
        config.add_optimization_profile(profile)
        
        # Build engine
        print("\nBuilding TensorRT engine without CASK tactics...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            return False
        
        # Save engine
        output_file = output_path or model_path.replace('.onnx', '_strategy2.engine')
        with open(output_file, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"✓ Successfully built engine: {output_file}")
        print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
        print("\nNote: Performance may differ from CASK-optimized engines")
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def strategy_3_multiple_static_engines(model_path, output_dir=None):
    """
    Strategy 3: Build multiple static engines for different size ranges
    
    This strategy creates separate engines optimized for different input size ranges,
    avoiding the dynamic shape issue entirely.
    """
    print("\n=== Strategy 3: Build Multiple Static Engines ===")
    print("Creating separate engines for different input size ranges...")
    
    if not TRT_AVAILABLE:
        print("ERROR: TensorRT not available")
        return False
    
    # Define size ranges
    size_ranges = [
        ('small', (1, 3, 64, 320)),
        ('medium', (1, 3, 256, 320)),
        ('large', (1, 3, 448, 640))
    ]
    
    output_dir = Path(output_dir or Path(model_path).parent)
    output_dir.mkdir(exist_ok=True)
    
    success_count = 0
    
    for range_name, shape in size_ranges:
        print(f"\n--- Building {range_name} engine for shape {shape} ---")
        
        try:
            logger = TRTLogger()
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            
            # Parse ONNX model
            with open(model_path, 'rb') as f:
                if not parser.parse(f.read()):
                    print(f"ERROR: Failed to parse ONNX model for {range_name}")
                    continue
            
            # Configure builder
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
            
            # Create optimization profile with fixed shape
            profile = builder.create_optimization_profile()
            for input_name in ['left_image', 'right_image']:
                profile.set_shape(input_name, shape, shape, shape)
            config.add_optimization_profile(profile)
            
            # Build engine
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                print(f"ERROR: Failed to build {range_name} engine")
                continue
            
            # Save engine
            output_file = output_dir / f"engine_{range_name}.trt"
            with open(output_file, 'wb') as f:
                f.write(serialized_engine)
            
            print(f"✓ Successfully built {range_name} engine: {output_file}")
            print(f"  Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
            success_count += 1
            
        except Exception as e:
            print(f"ERROR building {range_name} engine: {e}")
    
    if success_count == len(size_ranges):
        print(f"\n✓ Successfully built all {success_count} engines")
        print("\nUsage: Select appropriate engine at runtime based on input size:")
        print("  - Small (64-128): Use engine_small.trt")
        print("  - Medium (128-320): Use engine_medium.trt")
        print("  - Large (320-640): Use engine_large.trt")
        return True
    else:
        print(f"\n⚠ Built {success_count}/{len(size_ranges)} engines")
        return False


def strategy_4_modify_onnx_model(model_path, output_path=None):
    """
    Strategy 4: Modify ONNX model to change problematic convolution parameters
    
    This strategy modifies the ONNX model to change the convolution layer parameters
    that trigger the CaskConvolution issue.
    """
    print("\n=== Strategy 4: Modify ONNX Model ===")
    print("Modifying convolution parameters in ONNX model...")
    
    if not ONNX_AVAILABLE:
        print("ERROR: ONNX not available")
        return False
    
    try:
        # Load ONNX model
        model = onnx.load(model_path)
        
        # Find problematic convolution nodes
        modified_count = 0
        for node in model.graph.node:
            if node.op_type == 'Conv':
                # Check if this is a problematic convolution (stride=4, kernel=4, padding=0)
                kernel_shape = None
                strides = None
                pads = None
                
                for attr in node.attribute:
                    if attr.name == 'kernel_shape':
                        kernel_shape = list(attr.ints)
                    elif attr.name == 'strides':
                        strides = list(attr.ints)
                    elif attr.name == 'pads':
                        pads = list(attr.ints)
                
                # Check if this matches the problematic pattern
                if (kernel_shape == [4, 4] and strides == [4, 4] and 
                    (pads is None or pads == [0, 0, 0, 0])):
                    
                    print(f"\nFound problematic convolution: {node.name}")
                    print(f"  Original: kernel={kernel_shape}, stride={strides}, padding={pads}")
                    
                    # Modify to add padding
                    for attr in node.attribute:
                        if attr.name == 'pads':
                            attr.ints[:] = [1, 1, 1, 1]  # Add padding=1
                            break
                    else:
                        # Add pads attribute if it doesn't exist
                        node.attribute.append(
                            helper.make_attribute('pads', [1, 1, 1, 1])
                        )
                    
                    print(f"  Modified: kernel={kernel_shape}, stride={strides}, padding=[1,1,1,1]")
                    modified_count += 1
        
        if modified_count == 0:
            print("\nNo problematic convolution layers found")
            print("The model may not match the expected pattern")
            return False
        
        # Save modified model
        output_file = output_path or model_path.replace('.onnx', '_modified.onnx')
        onnx.save(model, output_file)
        
        print(f"\n✓ Successfully modified {modified_count} convolution layer(s)")
        print(f"  Saved to: {output_file}")
        print("\nNote: This changes the model architecture. You may need to:")
        print("  1. Retrain or fine-tune the model")
        print("  2. Verify accuracy on your validation set")
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Workaround for TensorRT Issue #4641: CaskConvolution isConsistent Check Failed',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  1: Adjust dynamic shape range to avoid problematic dimensions
  2: Disable CaskConvolution tactics (use CUBLAS/CUDNN only)
  3: Build multiple static engines for different size ranges
  4: Modify ONNX model to change convolution parameters

Examples:
  # Try strategy 1 (recommended first)
  python ISSUE_4641_WORKAROUND.py --model model.onnx --strategy 1
  
  # Try strategy 2 if strategy 1 fails
  python ISSUE_4641_WORKAROUND.py --model model.onnx --strategy 2
  
  # Build multiple static engines
  python ISSUE_4641_WORKAROUND.py --model model.onnx --strategy 3 --output-dir ./engines
  
  # Modify the ONNX model (requires retraining)
  python ISSUE_4641_WORKAROUND.py --model model.onnx --strategy 4 --output model_fixed.onnx
        """
    )
    
    parser.add_argument('--model', required=True, help='Path to ONNX model')
    parser.add_argument('--strategy', type=int, choices=[1, 2, 3, 4], required=True,
                       help='Workaround strategy to use (1-4)')
    parser.add_argument('--output', help='Output path for engine or modified model')
    parser.add_argument('--output-dir', help='Output directory for multiple engines (strategy 3)')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"ERROR: Model file not found: {args.model}")
        return 1
    
    print(f"TensorRT Issue #4641 Workaround Tool")
    print(f"Model: {args.model}")
    print(f"Strategy: {args.strategy}")
    
    # Execute selected strategy
    strategies = {
        1: strategy_1_adjust_dynamic_range,
        2: strategy_2_disable_cask_tactics,
        3: strategy_3_multiple_static_engines,
        4: strategy_4_modify_onnx_model
    }
    
    if args.strategy == 3:
        success = strategies[args.strategy](args.model, args.output_dir)
    else:
        success = strategies[args.strategy](args.model, args.output)
    
    if success:
        print("\n✓ Workaround completed successfully!")
        return 0
    else:
        print("\n✗ Workaround failed. Try a different strategy.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
