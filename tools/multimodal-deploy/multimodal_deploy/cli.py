#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Command-line interface for TensorRT Multi-Modal Model Deployment
"""

import argparse
import sys
import os
import logging
from pathlib import Path

from . import __version__
from .converter import ModelConverter
from .triton_deployer import TritonDeployer
from .config_manager import ConfigManager
from .utils import setup_logging, validate_environment

logger = logging.getLogger(__name__)


def create_parser():
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog='trt-multimodal-deploy',
        description='One-click containerized workflow for multi-modal model deployment (ONNX→TRT + Triton Server)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy a model from HuggingFace with auto-configuration
  trt-multimodal-deploy --model black-forest-labs/FLUX.1-dev --enable-triton --auto-profiles

  # Deploy with custom configuration
  trt-multimodal-deploy --model openai/whisper-large-v3 --config my_config.yaml --output-dir ./models

  # Convert only (no Triton deployment)
  trt-multimodal-deploy --model Qwen/Qwen2-VL-7B-Instruct --convert-only --fp16

  # Deploy with INT8 quantization
  trt-multimodal-deploy --model liuhaotian/llava-v1.6-vicuna-7b --int8 --calibration-data ./calib_data

  # Use pre-built configuration template
  trt-multimodal-deploy --model-type flux --model black-forest-labs/FLUX.1-dev --enable-triton

For more information, visit: https://github.com/NVIDIA/TensorRT
        """
    )

    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    
    # Model specification
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument(
        '--model',
        type=str,
        required=True,
        help='Model identifier (HuggingFace model ID, local path, or model name)'
    )
    model_group.add_argument(
        '--model-type',
        type=str,
        choices=['flux', 'qwen-vl', 'llava', 'whisper', 'wan', 'custom'],
        help='Pre-configured model type (uses built-in templates)'
    )
    model_group.add_argument(
        '--revision',
        type=str,
        help='Model revision/commit hash (for HuggingFace models)'
    )
    model_group.add_argument(
        '--config',
        type=str,
        help='Path to custom configuration YAML file'
    )

    # Conversion options
    convert_group = parser.add_argument_group('Conversion Options')
    convert_group.add_argument(
        '--auto-profiles',
        action='store_true',
        help='Automatically detect and configure dynamic shape profiles'
    )
    convert_group.add_argument(
        '--fp16',
        action='store_true',
        help='Enable FP16 precision mode'
    )
    convert_group.add_argument(
        '--int8',
        action='store_true',
        help='Enable INT8 quantization'
    )
    convert_group.add_argument(
        '--calibration-data',
        type=str,
        help='Path to calibration data for INT8 quantization'
    )
    convert_group.add_argument(
        '--workspace-size',
        type=int,
        default=4096,
        help='Maximum workspace size in MB (default: 4096)'
    )
    convert_group.add_argument(
        '--convert-only',
        action='store_true',
        help='Only convert to TensorRT engine without deploying to Triton'
    )

    # Triton deployment options
    triton_group = parser.add_argument_group('Triton Server Options')
    triton_group.add_argument(
        '--enable-triton',
        action='store_true',
        help='Enable Triton Server deployment'
    )
    triton_group.add_argument(
        '--triton-model-repo',
        type=str,
        default='./triton_model_repository',
        help='Path to Triton model repository (default: ./triton_model_repository)'
    )
    triton_group.add_argument(
        '--triton-version',
        type=str,
        default='1',
        help='Model version in Triton repository (default: 1)'
    )
    triton_group.add_argument(
        '--max-batch-size',
        type=int,
        default=8,
        help='Maximum batch size for Triton (default: 8)'
    )
    triton_group.add_argument(
        '--instance-count',
        type=int,
        default=1,
        help='Number of model instances (default: 1)'
    )

    # Output options
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument(
        '--output-dir',
        type=str,
        default='./output',
        help='Output directory for converted models (default: ./output)'
    )
    output_group.add_argument(
        '--onnx-path',
        type=str,
        help='Path to save/load ONNX model (optional, auto-generated if not specified)'
    )
    output_group.add_argument(
        '--engine-path',
        type=str,
        help='Path to save/load TensorRT engine (optional, auto-generated if not specified)'
    )

    # Advanced options
    advanced_group = parser.add_argument_group('Advanced Options')
    advanced_group.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    advanced_group.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )
    advanced_group.add_argument(
        '--validate',
        action='store_true',
        help='Validate converted model against original'
    )
    advanced_group.add_argument(
        '--skip-env-check',
        action='store_true',
        help='Skip environment validation checks'
    )

    return parser


def main():
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.debug else (logging.INFO if args.verbose else logging.WARNING)
    setup_logging(log_level)

    logger.info(f"TensorRT Multi-Modal Deploy v{__version__}")
    logger.info(f"Model: {args.model}")

    try:
        # Validate environment
        if not args.skip_env_check:
            logger.info("Validating environment...")
            validate_environment()

        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {output_dir}")

        # Load configuration
        config_manager = ConfigManager()
        if args.config:
            config = config_manager.load_config(args.config)
        elif args.model_type:
            config = config_manager.get_template(args.model_type)
        else:
            config = config_manager.create_default_config()

        # Update config with CLI arguments
        config = config_manager.merge_cli_args(config, args)

        # Initialize converter
        logger.info("Initializing model converter...")
        converter = ModelConverter(config)

        # Step 1: Download/load model
        logger.info(f"Loading model: {args.model}")
        model_path = converter.load_model(args.model, args.revision)

        # Step 2: Convert to ONNX
        onnx_path = args.onnx_path or str(output_dir / f"{Path(args.model).name}.onnx")
        logger.info(f"Converting to ONNX: {onnx_path}")
        onnx_path = converter.convert_to_onnx(model_path, onnx_path, args.auto_profiles)

        # Step 3: Convert to TensorRT
        engine_path = args.engine_path or str(output_dir / f"{Path(args.model).name}.engine")
        logger.info(f"Building TensorRT engine: {engine_path}")
        engine_path = converter.convert_to_tensorrt(
            onnx_path,
            engine_path,
            fp16=args.fp16,
            int8=args.int8,
            calibration_data=args.calibration_data,
            workspace_size=args.workspace_size
        )

        # Step 4: Validate (optional)
        if args.validate:
            logger.info("Validating converted model...")
            converter.validate_model(model_path, engine_path)

        # Step 5: Deploy to Triton (optional)
        if args.enable_triton and not args.convert_only:
            logger.info("Deploying to Triton Server...")
            triton_deployer = TritonDeployer(config)
            triton_deployer.deploy(
                engine_path,
                args.triton_model_repo,
                model_name=Path(args.model).name,
                version=args.triton_version,
                max_batch_size=args.max_batch_size,
                instance_count=args.instance_count
            )
            logger.info(f"Model deployed to Triton repository: {args.triton_model_repo}")

        logger.info("✓ Deployment completed successfully!")
        logger.info(f"  ONNX model: {onnx_path}")
        logger.info(f"  TensorRT engine: {engine_path}")
        if args.enable_triton and not args.convert_only:
            logger.info(f"  Triton model repository: {args.triton_model_repo}")

        return 0

    except Exception as e:
        logger.error(f"Error during deployment: {e}", exc_info=args.debug)
        return 1


if __name__ == '__main__':
    sys.exit(main())
