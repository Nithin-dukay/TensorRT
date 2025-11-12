#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Command-line interface for multi-modal model deployment."""

import os
import sys
import argparse
import logging
from typing import Optional, Dict, Any
from pathlib import Path

from .utils import (
    setup_logging,
    load_config,
    save_config,
    validate_environment,
    create_directory_structure,
    merge_configs,
    validate_config,
)
from .model_downloader import ModelDownloader
from .model_converter import ModelConverter
from .triton_config import TritonConfigGenerator


class ModelDeployer:
    """Main deployment orchestrator."""
    
    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        output_dir: str,
        logger: logging.Logger
    ):
        """
        Initialize model deployer.
        
        Args:
            model_name: Name of the model
            config: Configuration dictionary
            output_dir: Output directory
            logger: Logger instance
        """
        self.model_name = model_name
        self.config = config
        self.output_dir = output_dir
        self.logger = logger
        
        # Create directory structure
        self.dirs = create_directory_structure(output_dir, model_name)
        
        # Initialize components
        self.downloader = ModelDownloader(logger=logger)
        self.converter = None
        self.triton_generator = None
    
    def deploy(
        self,
        model_path: Optional[str] = None,
        enable_triton: bool = False,
        validate: bool = True,
    ) -> bool:
        """
        Execute full deployment pipeline.
        
        Args:
            model_path: Path to model (if already downloaded)
            enable_triton: Enable Triton Server setup
            validate: Run validation after deployment
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Step 1: Download or validate model
            if model_path is None:
                self.logger.info("Step 1: Downloading model...")
                model_path = self._download_model()
            else:
                self.logger.info(f"Step 1: Using local model: {model_path}")
                if not self.downloader.validate_model_path(model_path):
                    raise RuntimeError("Invalid model path")
            
            # Initialize converter
            self.converter = ModelConverter(
                model_path=model_path,
                output_dir=self.output_dir,
                config=self.config,
                logger=self.logger
            )
            
            # Step 2: Export to ONNX
            self.logger.info("Step 2: Exporting to ONNX...")
            onnx_path = self.converter.export_to_onnx()
            
            # Step 3: Optimize ONNX (optional)
            self.logger.info("Step 3: Optimizing ONNX...")
            onnx_path = self.converter.optimize_onnx(onnx_path)
            
            # Step 4: Build TensorRT engine
            self.logger.info("Step 4: Building TensorRT engine...")
            engine_path = self.converter.build_tensorrt_engine(onnx_path)
            
            # Step 5: Setup Triton (if enabled)
            if enable_triton:
                self.logger.info("Step 5: Setting up Triton Server...")
                self._setup_triton(engine_path)
            
            # Step 6: Validation
            if validate:
                self.logger.info("Step 6: Validating deployment...")
                self._validate_deployment(enable_triton)
            
            self.logger.info("=" * 60)
            self.logger.info("Deployment completed successfully!")
            self.logger.info(f"Output directory: {self.output_dir}")
            if enable_triton:
                self.logger.info(f"Triton model repository: {self.dirs['triton']}")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Deployment failed: {e}", exc_info=True)
            return False
    
    def _download_model(self) -> str:
        """Download model from HuggingFace."""
        model_id = self.config.get('model', {}).get('huggingface_id')
        revision = self.config.get('model', {}).get('revision')
        
        if not model_id:
            raise RuntimeError("Model HuggingFace ID not specified in config")
        
        return self.downloader.download_from_huggingface(
            model_id=model_id,
            revision=revision
        )
    
    def _setup_triton(self, engine_path: str) -> None:
        """Setup Triton Server configuration."""
        self.triton_generator = TritonConfigGenerator(
            model_name=self.model_name,
            output_dir=self.output_dir,
            config=self.config,
            logger=self.logger
        )
        
        # Create model repository
        self.triton_generator.create_model_repository(engine_path)
        
        # Generate client example
        self.triton_generator.generate_client_example()
    
    def _validate_deployment(self, triton_enabled: bool) -> None:
        """Validate deployment."""
        # Check ONNX file
        if self.converter.onnx_path and os.path.exists(self.converter.onnx_path):
            self.logger.info(f"✓ ONNX model: {self.converter.onnx_path}")
        else:
            self.logger.warning("✗ ONNX model not found")
        
        # Check TensorRT engine
        if self.converter.tensorrt_path and os.path.exists(self.converter.tensorrt_path):
            self.logger.info(f"✓ TensorRT engine: {self.converter.tensorrt_path}")
        else:
            self.logger.warning("✗ TensorRT engine not found")
        
        # Check Triton repository
        if triton_enabled and self.triton_generator:
            if self.triton_generator.validate_repository():
                self.logger.info("✓ Triton model repository validated")
            else:
                self.logger.warning("✗ Triton model repository validation failed")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='TensorRT Multi-Modal Model Deployment Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Deploy FLUX model with Triton
  %(prog)s --model flux --config configs/flux.yaml --enable-triton
  
  # Deploy from HuggingFace
  %(prog)s --model black-forest-labs/FLUX.1-dev --enable-triton --precision fp16
  
  # Deploy local model
  %(prog)s --model-path ./my_model --config my_config.yaml --output-dir ./output
        '''
    )
    
    # Model specification
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        '--model',
        type=str,
        help='Model name or HuggingFace model ID'
    )
    model_group.add_argument(
        '--model-path',
        type=str,
        help='Path to local model directory'
    )
    
    # Configuration
    parser.add_argument(
        '--config',
        type=str,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./models',
        help='Output directory for models (default: ./models)'
    )
    
    # Conversion options
    parser.add_argument(
        '--precision',
        type=str,
        choices=['fp32', 'fp16', 'int8'],
        default='fp16',
        help='Model precision (default: fp16)'
    )
    parser.add_argument(
        '--quantization',
        type=str,
        choices=['none', 'fp16', 'int8'],
        default='none',
        help='Quantization mode (default: none)'
    )
    parser.add_argument(
        '--auto-profiles',
        action='store_true',
        help='Automatically detect and configure dynamic shapes'
    )
    
    # Triton options
    parser.add_argument(
        '--enable-triton',
        action='store_true',
        help='Enable Triton Server deployment'
    )
    
    # Validation and debugging
    parser.add_argument(
        '--validate',
        action='store_true',
        default=True,
        help='Run validation after conversion (default: True)'
    )
    parser.add_argument(
        '--no-validate',
        action='store_false',
        dest='validate',
        help='Skip validation'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    # Docker options
    parser.add_argument(
        '--docker-build',
        action='store_true',
        help='Build Docker image'
    )
    parser.add_argument(
        '--docker-run',
        action='store_true',
        help='Run in Docker container'
    )
    
    # Environment check
    parser.add_argument(
        '--check-env',
        action='store_true',
        help='Check environment and exit'
    )
    
    return parser.parse_args()


def load_or_create_config(args) -> Dict[str, Any]:
    """Load configuration from file or create from arguments."""
    config = {}
    
    # Load from file if specified
    if args.config:
        config = load_config(args.config)
    
    # Create default config structure
    if not config:
        config = {
            'model': {
                'name': args.model or 'custom_model',
                'type': 'custom',
            },
            'conversion': {
                'opset_version': 17,
            },
            'tensorrt': {
                'precision': args.precision,
                'max_workspace_size': 8589934592,  # 8GB
                'profiles': [],
            },
            'triton': {
                'max_batch_size': 0,
                'instance_group': [
                    {'count': 1, 'kind': 'KIND_GPU'}
                ],
            },
        }
    
    # Override with command-line arguments
    if args.precision:
        config.setdefault('tensorrt', {})['precision'] = args.precision
    
    # Add HuggingFace ID if model looks like one
    if args.model and '/' in args.model:
        config.setdefault('model', {})['huggingface_id'] = args.model
    
    return config


def check_environment(logger: logging.Logger) -> bool:
    """Check and report environment status."""
    logger.info("Checking environment...")
    
    env_status = validate_environment()
    
    logger.info("Environment Status:")
    logger.info(f"  CUDA Available: {'✓' if env_status['cuda_available'] else '✗'}")
    logger.info(f"  TensorRT Available: {'✓' if env_status['tensorrt_available'] else '✗'}")
    logger.info(f"  Docker Available: {'✓' if env_status['docker_available'] else '✗'}")
    logger.info(f"  NVIDIA Docker Available: {'✓' if env_status['nvidia_docker_available'] else '✗'}")
    
    # Check if minimum requirements are met
    if not env_status['cuda_available']:
        logger.warning("CUDA is not available. GPU acceleration will not work.")
        return False
    
    if not env_status['tensorrt_available']:
        logger.warning("TensorRT is not available. Please install TensorRT.")
        return False
    
    return True


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    
    logger.info("=" * 60)
    logger.info("TensorRT Multi-Modal Model Deployment Tool")
    logger.info("=" * 60)
    
    # Check environment if requested
    if args.check_env:
        check_environment(logger)
        return 0
    
    # Validate environment
    if not check_environment(logger):
        logger.error("Environment validation failed. Use --check-env for details.")
        return 1
    
    try:
        # Load configuration
        config = load_or_create_config(args)
        
        # Validate configuration
        errors = validate_config(config)
        if errors:
            logger.error("Configuration validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            return 1
        
        # Get model name
        model_name = config.get('model', {}).get('name', 'model')
        
        # Create deployer
        deployer = ModelDeployer(
            model_name=model_name,
            config=config,
            output_dir=args.output_dir,
            logger=logger
        )
        
        # Run deployment
        success = deployer.deploy(
            model_path=args.model_path,
            enable_triton=args.enable_triton,
            validate=args.validate,
        )
        
        return 0 if success else 1
        
    except KeyboardInterrupt:
        logger.info("\nDeployment interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=args.verbose)
        return 1


if __name__ == '__main__':
    sys.exit(main())
