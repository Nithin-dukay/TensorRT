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
TensorRT Multi-Modal Model Deployment Tool

One-click containerized workflow for multi-modal model deployment:
Model → ONNX → TensorRT → Triton Server

Supports models like FLUX, Qwen, LLaVA, Whisper, and other multi-modal architectures.
"""

import argparse
import sys
import os
import logging
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deploy_orchestrator import DeploymentOrchestrator
from model_profiles import ModelProfileManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="TensorRT Multi-Modal Model Deployment Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy a model with automatic profile detection
  %(prog)s --model black-forest-labs/FLUX.1-dev --auto-deploy

  # Deploy with custom configuration
  %(prog)s --model Qwen/Qwen2-VL-7B-Instruct --config my_config.yaml --enable-triton

  # Deploy with quantization
  %(prog)s --model openai/whisper-large-v3 --precision fp16 --enable-triton

  # Use Docker for deployment
  %(prog)s --model liuhaotian/llava-v1.5-7b --docker --enable-triton

  # Custom model with manual profiles
  %(prog)s --model custom/my-model --input-shapes "input:1,3,224,224" --output-names "output"
        """
    )
    
    # Model specification
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument(
        '--model',
        type=str,
        required=True,
        help='Model identifier (HuggingFace repo or local path)'
    )
    model_group.add_argument(
        '--revision',
        type=str,
        default=None,
        help='Model revision/commit hash (for HuggingFace models)'
    )
    model_group.add_argument(
        '--model-type',
        type=str,
        choices=['auto', 'vision', 'language', 'audio', 'multimodal'],
        default='auto',
        help='Model type (auto-detected if not specified)'
    )
    
    # Conversion options
    conversion_group = parser.add_argument_group('Conversion Options')
    conversion_group.add_argument(
        '--precision',
        type=str,
        choices=['fp32', 'fp16', 'int8'],
        default='fp16',
        help='Precision for TensorRT engine (default: fp16)'
    )
    conversion_group.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size for optimization (default: 1)'
    )
    conversion_group.add_argument(
        '--max-batch-size',
        type=int,
        default=None,
        help='Maximum batch size for dynamic batching'
    )
    conversion_group.add_argument(
        '--input-shapes',
        type=str,
        default=None,
        help='Input shapes in format "name:shape,name:shape" (e.g., "input:1,3,224,224")'
    )
    conversion_group.add_argument(
        '--output-names',
        type=str,
        default=None,
        help='Output tensor names (comma-separated)'
    )
    conversion_group.add_argument(
        '--auto-profiles',
        action='store_true',
        help='Automatically detect and configure dynamic shape profiles'
    )
    conversion_group.add_argument(
        '--workspace-size',
        type=int,
        default=4096,
        help='TensorRT workspace size in MB (default: 4096)'
    )
    
    # Triton options
    triton_group = parser.add_argument_group('Triton Server Options')
    triton_group.add_argument(
        '--enable-triton',
        action='store_true',
        help='Enable Triton Inference Server deployment'
    )
    triton_group.add_argument(
        '--triton-model-name',
        type=str,
        default=None,
        help='Model name in Triton repository (default: derived from model)'
    )
    triton_group.add_argument(
        '--triton-version',
        type=str,
        default='1',
        help='Model version in Triton repository (default: 1)'
    )
    triton_group.add_argument(
        '--max-queue-delay',
        type=int,
        default=100,
        help='Maximum queue delay in microseconds for dynamic batching (default: 100)'
    )
    
    # Deployment options
    deploy_group = parser.add_argument_group('Deployment Options')
    deploy_group.add_argument(
        '--auto-deploy',
        action='store_true',
        help='Automatically deploy after conversion'
    )
    deploy_group.add_argument(
        '--docker',
        action='store_true',
        help='Use Docker for deployment'
    )
    deploy_group.add_argument(
        '--docker-image',
        type=str,
        default='nvcr.io/nvidia/tritonserver:24.07-py3',
        help='Docker image for Triton Server'
    )
    deploy_group.add_argument(
        '--gpus',
        type=str,
        default='all',
        help='GPU devices to use (default: all)'
    )
    
    # Output options
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument(
        '--output-dir',
        type=str,
        default='./output',
        help='Output directory for generated files (default: ./output)'
    )
    output_group.add_argument(
        '--model-repository',
        type=str,
        default=None,
        help='Triton model repository path (default: output_dir/model_repository)'
    )
    output_group.add_argument(
        '--config',
        type=str,
        default=None,
        help='Configuration file (YAML) for advanced settings'
    )
    output_group.add_argument(
        '--save-onnx',
        action='store_true',
        help='Save intermediate ONNX model'
    )
    
    # Validation options
    validation_group = parser.add_argument_group('Validation Options')
    validation_group.add_argument(
        '--validate',
        action='store_true',
        help='Validate the deployment after conversion'
    )
    validation_group.add_argument(
        '--benchmark',
        action='store_true',
        help='Run performance benchmarks'
    )
    
    # Logging options
    logging_group = parser.add_argument_group('Logging Options')
    logging_group.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    logging_group.add_argument(
        '--log-file',
        type=str,
        default=None,
        help='Log file path'
    )
    
    return parser.parse_args()


def setup_logging(args):
    """Configure logging based on arguments."""
    level = logging.DEBUG if args.verbose else logging.INFO
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True
    )


def main():
    """Main entry point for the deployment tool."""
    args = parse_args()
    setup_logging(args)
    
    logger.info("=" * 80)
    logger.info("TensorRT Multi-Modal Model Deployment Tool")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Precision: {args.precision}")
    logger.info(f"Output Directory: {args.output_dir}")
    
    try:
        # Initialize the deployment orchestrator
        orchestrator = DeploymentOrchestrator(
            model_id=args.model,
            output_dir=args.output_dir,
            config_file=args.config,
            verbose=args.verbose
        )
        
        # Set deployment options
        orchestrator.set_options(
            revision=args.revision,
            model_type=args.model_type,
            precision=args.precision,
            batch_size=args.batch_size,
            max_batch_size=args.max_batch_size,
            input_shapes=args.input_shapes,
            output_names=args.output_names,
            auto_profiles=args.auto_profiles,
            workspace_size=args.workspace_size,
            enable_triton=args.enable_triton,
            triton_model_name=args.triton_model_name,
            triton_version=args.triton_version,
            max_queue_delay=args.max_queue_delay,
            model_repository=args.model_repository,
            save_onnx=args.save_onnx,
            docker=args.docker,
            docker_image=args.docker_image,
            gpus=args.gpus
        )
        
        # Execute the deployment workflow
        logger.info("\n" + "=" * 80)
        logger.info("Starting Deployment Workflow")
        logger.info("=" * 80)
        
        result = orchestrator.deploy(
            auto_deploy=args.auto_deploy,
            validate=args.validate,
            benchmark=args.benchmark
        )
        
        if result['success']:
            logger.info("\n" + "=" * 80)
            logger.info("✓ Deployment Completed Successfully!")
            logger.info("=" * 80)
            logger.info(f"TensorRT Engine: {result.get('engine_path', 'N/A')}")
            if args.enable_triton:
                logger.info(f"Triton Model Repository: {result.get('model_repository', 'N/A')}")
                logger.info(f"Model Name: {result.get('model_name', 'N/A')}")
            
            if args.auto_deploy and args.enable_triton:
                logger.info("\nTriton Server is running!")
                logger.info("HTTP endpoint: http://localhost:8000")
                logger.info("gRPC endpoint: localhost:8001")
                logger.info("Metrics endpoint: http://localhost:8002")
            
            logger.info("\nNext Steps:")
            if not args.auto_deploy:
                logger.info("  1. Review the generated files in the output directory")
                logger.info("  2. Start Triton Server with the model repository")
                logger.info("  3. Test the deployment with a client")
            else:
                logger.info("  1. Test the deployment with a Triton client")
                logger.info("  2. Monitor performance and adjust configurations as needed")
            
            return 0
        else:
            logger.error("\n" + "=" * 80)
            logger.error("✗ Deployment Failed")
            logger.error("=" * 80)
            logger.error(f"Error: {result.get('error', 'Unknown error')}")
            return 1
            
    except KeyboardInterrupt:
        logger.warning("\nDeployment interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"\nUnexpected error: {str(e)}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
