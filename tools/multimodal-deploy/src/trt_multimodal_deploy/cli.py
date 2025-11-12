#!/usr/bin/env python3
"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

TensorRT Multi-Modal Deployment CLI
"""

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Optional

from .onnx_converter import ONNXConverter
from .trt_builder import TensorRTBuilder
from .triton_deployer import TritonDeployer
from .config_manager import ConfigManager
from .utils import setup_logging, validate_environment


def main():
    """Main entry point for the TensorRT Multi-Modal Deployment CLI."""
    parser = argparse.ArgumentParser(
        description="TensorRT Multi-Modal Model Deployment Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy a model from HuggingFace with Triton Server
  trt-multimodal-deploy \\
    --model black-forest-labs/FLUX.1-dev \\
    --revision 357b94aee9d50ec88e5e6dd9550fd7f957cb1baa \\
    --enable-triton \\
    --auto-profiles

  # Convert model to ONNX only
  trt-multimodal-deploy \\
    --model openai/whisper-large-v3 \\
    --output-dir ./models \\
    --stage onnx

  # Build TensorRT engine from existing ONNX
  trt-multimodal-deploy \\
    --onnx-path ./model.onnx \\
    --output-dir ./engines \\
    --fp16 \\
    --stage trt

  # Full pipeline with custom config
  trt-multimodal-deploy \\
    --model Qwen/Qwen2-VL-7B-Instruct \\
    --config ./configs/qwen_vl.yaml \\
    --enable-triton \\
    --triton-port 8000
        """
    )
    
    # Model source arguments
    model_group = parser.add_argument_group('Model Source')
    model_group.add_argument(
        '--model',
        type=str,
        help='HuggingFace model ID or local path to model'
    )
    model_group.add_argument(
        '--revision',
        type=str,
        default=None,
        help='Specific model revision/commit hash'
    )
    model_group.add_argument(
        '--onnx-path',
        type=str,
        help='Path to existing ONNX model (skip model export)'
    )
    
    # Configuration arguments
    config_group = parser.add_argument_group('Configuration')
    config_group.add_argument(
        '--config',
        type=str,
        help='Path to YAML configuration file'
    )
    config_group.add_argument(
        '--output-dir',
        type=str,
        default='./output',
        help='Output directory for generated files (default: ./output)'
    )
    config_group.add_argument(
        '--model-name',
        type=str,
        help='Custom model name for deployment (default: derived from model ID)'
    )
    
    # Pipeline stage control
    stage_group = parser.add_argument_group('Pipeline Control')
    stage_group.add_argument(
        '--stage',
        type=str,
        choices=['onnx', 'trt', 'triton', 'all'],
        default='all',
        help='Pipeline stage to execute (default: all)'
    )
    stage_group.add_argument(
        '--auto-profiles',
        action='store_true',
        help='Automatically detect and configure dynamic shape profiles'
    )
    
    # TensorRT optimization arguments
    trt_group = parser.add_argument_group('TensorRT Optimization')
    trt_group.add_argument(
        '--fp16',
        action='store_true',
        help='Enable FP16 precision mode'
    )
    trt_group.add_argument(
        '--int8',
        action='store_true',
        help='Enable INT8 precision mode (requires calibration data)'
    )
    trt_group.add_argument(
        '--calibration-data',
        type=str,
        help='Path to calibration data for INT8 quantization'
    )
    trt_group.add_argument(
        '--workspace-size',
        type=int,
        default=4096,
        help='Maximum workspace size in MB (default: 4096)'
    )
    trt_group.add_argument(
        '--min-batch',
        type=int,
        default=1,
        help='Minimum batch size for dynamic shapes (default: 1)'
    )
    trt_group.add_argument(
        '--opt-batch',
        type=int,
        default=1,
        help='Optimal batch size for dynamic shapes (default: 1)'
    )
    trt_group.add_argument(
        '--max-batch',
        type=int,
        default=8,
        help='Maximum batch size for dynamic shapes (default: 8)'
    )
    
    # Triton Server arguments
    triton_group = parser.add_argument_group('Triton Server')
    triton_group.add_argument(
        '--enable-triton',
        action='store_true',
        help='Enable Triton Server deployment'
    )
    triton_group.add_argument(
        '--triton-port',
        type=int,
        default=8000,
        help='Triton Server HTTP port (default: 8000)'
    )
    triton_group.add_argument(
        '--triton-grpc-port',
        type=int,
        default=8001,
        help='Triton Server gRPC port (default: 8001)'
    )
    triton_group.add_argument(
        '--triton-metrics-port',
        type=int,
        default=8002,
        help='Triton Server metrics port (default: 8002)'
    )
    triton_group.add_argument(
        '--triton-model-repo',
        type=str,
        help='Custom Triton model repository path'
    )
    
    # Validation and testing
    validation_group = parser.add_argument_group('Validation')
    validation_group.add_argument(
        '--validate',
        action='store_true',
        help='Run validation tests after deployment'
    )
    validation_group.add_argument(
        '--test-data',
        type=str,
        help='Path to test data for validation'
    )
    
    # Logging and debugging
    debug_group = parser.add_argument_group('Debugging')
    debug_group.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    debug_group.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode with detailed logs'
    )
    debug_group.add_argument(
        '--log-file',
        type=str,
        help='Path to log file'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.debug else (logging.INFO if args.verbose else logging.WARNING)
    setup_logging(log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    logger.info("TensorRT Multi-Modal Deployment Tool v1.0.0")
    logger.info("=" * 60)
    
    # Validate environment
    try:
        validate_environment()
    except Exception as e:
        logger.error(f"Environment validation failed: {e}")
        logger.error("Please ensure CUDA, TensorRT, and required dependencies are installed.")
        return 1
    
    # Validate arguments
    if not args.model and not args.onnx_path:
        logger.error("Either --model or --onnx-path must be specified")
        parser.print_help()
        return 1
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir.absolute()}")
    
    try:
        # Load configuration
        config_manager = ConfigManager(args.config)
        config = config_manager.get_config()
        
        # Override config with CLI arguments
        if args.model:
            config['model']['name'] = args.model
        if args.revision:
            config['model']['revision'] = args.revision
        if args.model_name:
            config['model']['custom_name'] = args.model_name
        
        # Stage 1: ONNX Conversion
        onnx_path = args.onnx_path
        if args.stage in ['onnx', 'all'] and not onnx_path:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 1: Converting model to ONNX")
            logger.info("=" * 60)
            
            converter = ONNXConverter(config)
            onnx_path = converter.convert(
                model_name=args.model,
                output_dir=output_dir / "onnx",
                revision=args.revision,
                auto_profiles=args.auto_profiles
            )
            logger.info(f"✓ ONNX model saved to: {onnx_path}")
        
        # Stage 2: TensorRT Engine Building
        engine_path = None
        if args.stage in ['trt', 'all'] and onnx_path:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 2: Building TensorRT engine")
            logger.info("=" * 60)
            
            builder = TensorRTBuilder(config)
            engine_path = builder.build(
                onnx_path=onnx_path,
                output_dir=output_dir / "engines",
                fp16=args.fp16,
                int8=args.int8,
                calibration_data=args.calibration_data,
                workspace_size=args.workspace_size * 1024 * 1024,  # Convert MB to bytes
                min_batch=args.min_batch,
                opt_batch=args.opt_batch,
                max_batch=args.max_batch
            )
            logger.info(f"✓ TensorRT engine saved to: {engine_path}")
        
        # Stage 3: Triton Server Deployment
        if args.stage in ['triton', 'all'] and args.enable_triton and engine_path:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 3: Deploying to Triton Server")
            logger.info("=" * 60)
            
            deployer = TritonDeployer(config)
            model_repo = args.triton_model_repo or (output_dir / "triton_model_repo")
            
            deployer.deploy(
                engine_path=engine_path,
                model_repo=model_repo,
                model_name=args.model_name or config.get('model', {}).get('custom_name'),
                http_port=args.triton_port,
                grpc_port=args.triton_grpc_port,
                metrics_port=args.triton_metrics_port
            )
            logger.info(f"✓ Triton model repository created at: {model_repo}")
            logger.info(f"  HTTP endpoint: http://localhost:{args.triton_port}")
            logger.info(f"  gRPC endpoint: localhost:{args.triton_grpc_port}")
        
        # Validation
        if args.validate and args.test_data:
            logger.info("\n" + "=" * 60)
            logger.info("Running validation tests")
            logger.info("=" * 60)
            # TODO: Implement validation logic
            logger.warning("Validation not yet implemented")
        
        logger.info("\n" + "=" * 60)
        logger.info("✓ Deployment completed successfully!")
        logger.info("=" * 60)
        
        return 0
        
    except Exception as e:
        logger.error(f"\n✗ Deployment failed: {e}", exc_info=args.debug)
        return 1


if __name__ == '__main__':
    sys.exit(main())
