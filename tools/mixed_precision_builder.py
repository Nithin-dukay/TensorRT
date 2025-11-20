#!/usr/bin/env python3
"""
Mixed Precision Engine Builder for TensorRT

This utility helps build TensorRT engines with fine-grained mixed precision control,
addressing the limitations of trtexec when trying to build FP32-default engines with
selective FP16 layers.

Usage:
    python mixed_precision_builder.py --onnx model.onnx --output model.trt --config config.yaml

Author: NVIDIA TensorRT Team
License: Apache 2.0
"""

import argparse
import json
import sys
import yaml
from pathlib import Path
from typing import List, Dict, Set, Optional

try:
    import tensorrt as trt
    import numpy as np
except ImportError as e:
    print(f"Error: {e}")
    print("Please install required packages: pip install tensorrt numpy pyyaml")
    sys.exit(1)


class MixedPrecisionBuilder:
    """Builder for TensorRT engines with mixed precision support."""
    
    def __init__(self, onnx_path: str, verbose: bool = False):
        self.onnx_path = onnx_path
        self.verbose = verbose
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
        
    def build_engine(
        self,
        output_path: str,
        fp16_layers: Optional[Set[str]] = None,
        fp32_layers: Optional[Set[str]] = None,
        default_precision: str = "fp32",
        workspace_size: int = 4,  # GB
        enable_tf32: bool = False,
        precision_constraints: str = "obey",
        min_shapes: Optional[Dict[str, List[int]]] = None,
        opt_shapes: Optional[Dict[str, List[int]]] = None,
        max_shapes: Optional[Dict[str, List[int]]] = None,
    ) -> bool:
        """
        Build a mixed precision TensorRT engine.
        
        Args:
            output_path: Path to save the engine
            fp16_layers: Set of layer names to run in FP16
            fp32_layers: Set of layer names to run in FP32
            default_precision: Default precision for layers ("fp32" or "fp16")
            workspace_size: Workspace size in GB
            enable_tf32: Whether to enable TF32
            precision_constraints: "obey", "prefer", or "none"
            min_shapes: Minimum shapes for dynamic inputs
            opt_shapes: Optimal shapes for dynamic inputs
            max_shapes: Maximum shapes for dynamic inputs
            
        Returns:
            True if successful, False otherwise
        """
        fp16_layers = fp16_layers or set()
        fp32_layers = fp32_layers or set()
        
        print(f"Building mixed precision engine from {self.onnx_path}")
        print(f"Default precision: {default_precision.upper()}")
        print(f"FP16 layers: {len(fp16_layers)}")
        print(f"FP32 layers: {len(fp32_layers)}")
        
        # Create builder
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        print(f"Parsing ONNX model...")
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                print("Failed to parse ONNX model:")
                for error in range(parser.num_errors):
                    print(f"  Error {error}: {parser.get_error(error)}")
                return False
        
        print(f"Successfully parsed ONNX model with {network.num_layers} layers")
        
        # Create builder config
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, 
            workspace_size * (1 << 30)
        )
        
        # Set precision flags
        if default_precision == "fp16" or len(fp16_layers) > 0:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Enabled FP16 support")
        
        if not enable_tf32:
            config.clear_flag(trt.BuilderFlag.TF32)
            print("Disabled TF32")
        
        # Set precision constraints
        if precision_constraints == "obey":
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            print("Using OBEY precision constraints")
        elif precision_constraints == "prefer":
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            print("Using PREFER precision constraints")
        
        # Handle dynamic shapes
        if min_shapes or opt_shapes or max_shapes:
            profile = builder.create_optimization_profile()
            
            for i in range(network.num_inputs):
                input_tensor = network.get_input(i)
                input_name = input_tensor.name
                
                if input_name in (min_shapes or {}):
                    min_shape = min_shapes[input_name]
                    opt_shape = opt_shapes.get(input_name, min_shape)
                    max_shape = max_shapes.get(input_name, opt_shape)
                    
                    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
                    print(f"Set dynamic shape for {input_name}: "
                          f"min={min_shape}, opt={opt_shape}, max={max_shape}")
            
            config.add_optimization_profile(profile)
        
        # Set layer precisions
        default_dtype = trt.DataType.HALF if default_precision == "fp16" else trt.DataType.FLOAT
        
        print(f"\nSetting layer precisions...")
        fp16_count = 0
        fp32_count = 0
        skipped_count = 0
        
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            layer_name = layer.name
            
            # Determine target precision
            if layer_name in fp16_layers:
                target_dtype = trt.DataType.HALF
                fp16_count += 1
            elif layer_name in fp32_layers:
                target_dtype = trt.DataType.FLOAT
                fp32_count += 1
            else:
                target_dtype = default_dtype
                if default_precision == "fp16":
                    fp16_count += 1
                else:
                    fp32_count += 1
            
            # Skip shape tensors and non-activation types
            if layer.num_inputs > 0 and layer.get_input(0).is_shape_tensor:
                if self.verbose:
                    print(f"  Skipping {layer_name} (shape tensor)")
                skipped_count += 1
                continue
            
            # Set layer precision
            layer.precision = target_dtype
            
            # Set output types
            for j in range(layer.num_outputs):
                output = layer.get_output(j)
                if not output.is_shape_tensor:
                    layer.set_output_type(j, target_dtype)
            
            if self.verbose:
                dtype_str = "FP16" if target_dtype == trt.DataType.HALF else "FP32"
                print(f"  {layer_name}: {dtype_str}")
        
        print(f"\nPrecision summary:")
        print(f"  FP32 layers: {fp32_count}")
        print(f"  FP16 layers: {fp16_count}")
        print(f"  Skipped layers: {skipped_count}")
        
        # Build engine
        print(f"\nBuilding engine (this may take a while)...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("Failed to build engine")
            return False
        
        # Save engine
        print(f"Saving engine to {output_path}")
        with open(output_path, 'wb') as f:
            f.write(serialized_engine)
        
        engine_size_mb = len(serialized_engine) / (1024 * 1024)
        print(f"Successfully built engine ({engine_size_mb:.2f} MB)")
        
        return True
    
    def list_layers(self) -> List[Dict[str, str]]:
        """List all layers in the ONNX model."""
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                return []
        
        layers = []
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            layers.append({
                "index": i,
                "name": layer.name,
                "type": str(layer.type),
                "num_inputs": layer.num_inputs,
                "num_outputs": layer.num_outputs,
            })
        
        return layers


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engines with mixed precision control",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all layers in the model
  python mixed_precision_builder.py --onnx model.onnx --list-layers
  
  # Build FP32 engine with selective FP16 layers
  python mixed_precision_builder.py --onnx model.onnx --output model.trt \\
    --default-precision fp32 --fp16-layers layer1,layer2,layer3
  
  # Build from config file
  python mixed_precision_builder.py --onnx model.onnx --output model.trt \\
    --config config.yaml
  
Config file format (YAML):
  default_precision: fp32
  fp16_layers:
    - /reconstruction/main/main.2/main.2.0/conv1/Conv
    - /reconstruction/main/main.2/main.2.1/conv1/Conv
  workspace_size: 4
  enable_tf32: false
  precision_constraints: obey
        """
    )
    
    parser.add_argument("--onnx", required=True, help="Path to ONNX model")
    parser.add_argument("--output", help="Path to output engine file")
    parser.add_argument("--config", help="Path to YAML config file")
    parser.add_argument("--list-layers", action="store_true", 
                       help="List all layers and exit")
    parser.add_argument("--default-precision", choices=["fp32", "fp16"], 
                       default="fp32", help="Default precision for layers")
    parser.add_argument("--fp16-layers", help="Comma-separated list of FP16 layer names")
    parser.add_argument("--fp32-layers", help="Comma-separated list of FP32 layer names")
    parser.add_argument("--workspace-size", type=int, default=4, 
                       help="Workspace size in GB")
    parser.add_argument("--enable-tf32", action="store_true", 
                       help="Enable TF32 precision")
    parser.add_argument("--precision-constraints", 
                       choices=["obey", "prefer", "none"], default="obey",
                       help="Precision constraint mode")
    parser.add_argument("--verbose", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.onnx).exists():
        print(f"Error: ONNX file not found: {args.onnx}")
        return 1
    
    builder = MixedPrecisionBuilder(args.onnx, verbose=args.verbose)
    
    # List layers mode
    if args.list_layers:
        print(f"Layers in {args.onnx}:\n")
        layers = builder.list_layers()
        
        if not layers:
            print("Failed to parse ONNX model")
            return 1
        
        print(f"{'Index':<6} {'Type':<20} {'Name'}")
        print("-" * 80)
        for layer in layers:
            print(f"{layer['index']:<6} {layer['type']:<20} {layer['name']}")
        
        print(f"\nTotal layers: {len(layers)}")
        
        # Save to JSON
        json_path = Path(args.onnx).with_suffix('.layers.json')
        with open(json_path, 'w') as f:
            json.dump(layers, f, indent=2)
        print(f"\nLayer information saved to {json_path}")
        
        return 0
    
    # Build engine mode
    if not args.output:
        print("Error: --output is required when building an engine")
        return 1
    
    # Load config or use command line args
    if args.config:
        config = load_config(args.config)
        fp16_layers = set(config.get("fp16_layers", []))
        fp32_layers = set(config.get("fp32_layers", []))
        default_precision = config.get("default_precision", "fp32")
        workspace_size = config.get("workspace_size", 4)
        enable_tf32 = config.get("enable_tf32", False)
        precision_constraints = config.get("precision_constraints", "obey")
    else:
        fp16_layers = set(args.fp16_layers.split(",")) if args.fp16_layers else set()
        fp32_layers = set(args.fp32_layers.split(",")) if args.fp32_layers else set()
        default_precision = args.default_precision
        workspace_size = args.workspace_size
        enable_tf32 = args.enable_tf32
        precision_constraints = args.precision_constraints
    
    # Build engine
    success = builder.build_engine(
        output_path=args.output,
        fp16_layers=fp16_layers,
        fp32_layers=fp32_layers,
        default_precision=default_precision,
        workspace_size=workspace_size,
        enable_tf32=enable_tf32,
        precision_constraints=precision_constraints,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
