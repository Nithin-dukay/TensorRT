#!/usr/bin/env python3
"""
Mixed Precision TensorRT Engine Builder

This script builds a TensorRT engine with mixed precision constraints:
- Default precision for all layers: FP32
- Selective layers can be set to FP16

Usage:
    python mixed_precision_builder.py --onnx model.onnx --output model_mixed.trt --fp16-layers "layer1,layer2"

This addresses the limitation in trtexec where --fp16 with --layerPrecisions="*:fp32"
doesn't produce identical results to pure FP32 engines.
"""

import argparse
import sys
import os
import tensorrt as trt
import numpy as np
from typing import List, Dict, Optional


class MixedPrecisionBuilder:
    def __init__(self, logger: trt.ILogger):
        self.logger = logger
        self.builder = trt.Builder(logger)
        self.network = None
        self.parser = None

    def load_onnx(self, onnx_path: str) -> bool:
        """Load ONNX model into TensorRT network"""
        self.network = self.builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

        self.parser = trt.OnnxParser(self.network, self.logger)

        with open(onnx_path, 'rb') as model:
            if not self.parser.parse(model.read()):
                print("Failed to parse ONNX model")
                for error in range(self.parser.num_errors):
                    print(self.parser.get_error(error))
                return False

        print(f"Successfully loaded ONNX model with {self.network.num_layers} layers")
        return True

    def set_mixed_precision(self, fp16_layers: List[str]) -> None:
        """Set precision constraints for mixed precision"""
        config = self.builder.create_builder_config()

        # Enable precision constraints to obey layer precisions
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

        # Set default precision to FP32 for all layers
        for layer_idx in range(self.network.num_layers):
            layer = self.network.get_layer(layer_idx)
            layer.precision = trt.DataType.FLOAT
            # Set output types to FP32
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)

        # Override specific layers to FP16
        for layer_name in fp16_layers:
            layer = self._find_layer_by_name(layer_name)
            if layer:
                print(f"Setting layer '{layer_name}' to FP16")
                layer.precision = trt.DataType.HALF
                # Set output types to FP16
                for output_idx in range(layer.num_outputs):
                    layer.set_output_type(output_idx, trt.DataType.HALF)
            else:
                print(f"Warning: Layer '{layer_name}' not found")

        self.config = config

    def _find_layer_by_name(self, name: str) -> Optional[trt.ILayer]:
        """Find a layer by name"""
        for layer_idx in range(self.network.num_layers):
            layer = self.network.get_layer(layer_idx)
            if layer.name == name:
                return layer
        return None

    def build_engine(self, output_path: str, workspace_size: int = 4096) -> bool:
        """Build and save the TensorRT engine"""
        self.config.max_workspace_size = workspace_size * (1024 * 1024)  # Convert MB to bytes

        # Build the engine
        engine = self.builder.build_engine(self.network, self.config)

        if engine is None:
            print("Failed to build engine")
            return False

        # Serialize and save
        with open(output_path, 'wb') as f:
            f.write(engine.serialize())

        print(f"Successfully built and saved engine to {output_path}")
        print(f"Engine has {engine.num_bindings} bindings")

        # Print layer information
        self._print_engine_info(engine)

        return True

    def _print_engine_info(self, engine: trt.ICudaEngine) -> None:
        """Print information about the built engine"""
        print("\nEngine Layer Information:")
        inspector = engine.create_engine_inspector()

        for layer_idx in range(engine.num_layers):
            layer_info = inspector.get_layer_information(layer_idx, trt.LayerInformationFormat.JSON)
            print(f"Layer {layer_idx}: {layer_info}")


def main():
    parser = argparse.ArgumentParser(description="Build mixed precision TensorRT engine")
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--output', required=True, help='Output engine path')
    parser.add_argument('--fp16-layers', default='', help='Comma-separated list of layer names to set to FP16')
    parser.add_argument('--workspace-size', type=int, default=4096, help='Max workspace size in MB')

    args = parser.parse_args()

    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)

    # Check TensorRT version
    print(f"TensorRT version: {trt.__version__}")

    # Initialize builder
    builder = MixedPrecisionBuilder(logger)

    # Load ONNX model
    if not builder.load_onnx(args.onnx):
        sys.exit(1)

    # Parse FP16 layers
    fp16_layers = [layer.strip() for layer in args.fp16_layers.split(',') if layer.strip()]

    # Set mixed precision
    builder.set_mixed_precision(fp16_layers)

    # Build engine
    if not builder.build_engine(args.output, args.workspace_size):
        sys.exit(1)

    print("\nMixed precision engine built successfully!")
    print(f"Default precision: FP32")
    print(f"FP16 layers: {fp16_layers if fp16_layers else 'None'}")


if __name__ == '__main__':
    main()