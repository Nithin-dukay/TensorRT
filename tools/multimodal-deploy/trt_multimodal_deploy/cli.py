#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
CLI Module for TensorRT Multi-Modal Deployment Tool

Provides command-line interface for one-click model deployment.
"""

import os
import sys
import logging
import click
import yaml
from pathlib import Path
from colorama import init, Fore, Style

from .model_converter import ModelConverter
from .trt_builder import TensorRTBuilder
from .triton_config import TritonConfigGenerator
from .validator import ModelValidator

# Initialize colorama
init(autoreset=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print tool banner."""
    banner = f"""
{Fore.CYAN}╔═══════════════════════════════════════════════════════════════╗
║  TensorRT Multi-Modal Deployment Tool                        ║
║  One-Click Containerized Workflow (ONNX→TRT→Triton)         ║
║  Version 1.0.0                                                ║
╚═══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    print(banner)


@click.group()
@click.version_option(version='1.0.0')
def cli():
    """TensorRT Multi-Modal Deployment Tool - One-click model deployment pipeline."""
    print_banner()


@cli.command()
@click.option('--model', required=True, help='Model name or path (e.g., bert-base-uncased)')
@click.option('--framework', default='huggingface', type=click.Choice(['pytorch', 'huggingface', 'onnx']),
              help='Source framework')
@click.option('--revision', default=None, help='Model revision/commit hash (for HuggingFace models)')
@click.option('--output-dir', default='./models', help='Output directory for converted models')
@click.option('--opset-version', default=17, type=int, help='ONNX opset version')
@click.option('--config', type=click.Path(exists=True), help='YAML config file with conversion settings')
def convert(model, framework, revision, output_dir, opset_version, config):
    """Convert model to ONNX format."""
    logger.info(f"{Fore.GREEN}Starting model conversion...{Style.RESET_ALL}")
    
    try:
        # Load config if provided
        config_data = {}
        if config:
            with open(config, 'r') as f:
                config_data = yaml.safe_load(f)
        
        # Initialize converter
        converter = ModelConverter(output_dir=output_dir)
        
        # Convert model
        onnx_path, metadata = converter.convert_to_onnx(
            model_name=model,
            framework=framework,
            opset_version=opset_version,
            revision=revision,
            **config_data
        )
        
        logger.info(f"{Fore.GREEN}✓ Conversion successful!{Style.RESET_ALL}")
        logger.info(f"ONNX model saved to: {onnx_path}")
        logger.info(f"Metadata: {metadata}")
        
        # Validate
        validator = ModelValidator()
        is_valid, issues = validator.validate_onnx_model(onnx_path)
        
        if is_valid:
            logger.info(f"{Fore.GREEN}✓ ONNX model validation passed{Style.RESET_ALL}")
        else:
            logger.warning(f"{Fore.YELLOW}⚠ Validation issues found:{Style.RESET_ALL}")
            for issue in issues:
                logger.warning(f"  - {issue}")
        
    except Exception as e:
        logger.error(f"{Fore.RED}✗ Conversion failed: {e}{Style.RESET_ALL}")
        sys.exit(1)


@cli.command()
@click.option('--onnx', required=True, type=click.Path(exists=True), help='Path to ONNX model')
@click.option('--output', required=True, help='Output engine name')
@click.option('--precision', default='fp16', type=click.Choice(['fp32', 'fp16', 'int8']),
              help='Precision mode')
@click.option('--workspace', default=4096, type=int, help='Workspace size in MB')
@click.option('--batch-sizes', default='1,4,8', help='Batch sizes for optimization (min,opt,max)')
@click.option('--use-cuda-graph/--no-cuda-graph', default=True, help='Enable CUDA graph optimization')
@click.option('--output-dir', default='./engines', help='Output directory for engines')
@click.option('--config', type=click.Path(exists=True), help='YAML config file with build settings')
def build(onnx, output, precision, workspace, batch_sizes, use_cuda_graph, output_dir, config):
    """Build TensorRT engine from ONNX model."""
    logger.info(f"{Fore.GREEN}Starting TensorRT engine build...{Style.RESET_ALL}")
    
    try:
        # Load config if provided
        config_data = {}
        if config:
            with open(config, 'r') as f:
                config_data = yaml.safe_load(f)
        
        # Parse batch sizes
        batch_size_list = [int(x) for x in batch_sizes.split(',')]
        if len(batch_size_list) != 3:
            raise ValueError("batch-sizes must be in format: min,opt,max")
        
        # Initialize builder
        builder = TensorRTBuilder(output_dir=output_dir)
        
        # Build engine with batch size optimization
        engine_path = builder.optimize_for_batch_size(
            onnx_path=onnx,
            engine_name=output,
            batch_sizes=batch_size_list,
            precision=precision,
            workspace_size=workspace,
            use_cuda_graph=use_cuda_graph,
            **config_data
        )
        
        logger.info(f"{Fore.GREEN}✓ Engine build successful!{Style.RESET_ALL}")
        logger.info(f"TensorRT engine saved to: {engine_path}")
        
        # Validate
        validator = ModelValidator()
        is_valid, issues = validator.validate_tensorrt_engine(engine_path)
        
        if is_valid:
            logger.info(f"{Fore.GREEN}✓ TensorRT engine validation passed{Style.RESET_ALL}")
        else:
            logger.warning(f"{Fore.YELLOW}⚠ Validation issues found:{Style.RESET_ALL}")
            for issue in issues:
                logger.warning(f"  - {issue}")
        
    except Exception as e:
        logger.error(f"{Fore.RED}✗ Engine build failed: {e}{Style.RESET_ALL}")
        sys.exit(1)


@cli.command()
@click.option('--engine', required=True, type=click.Path(exists=True), help='Path to TensorRT engine')
@click.option('--model-name', required=True, help='Model name in Triton')
@click.option('--repository', default='./model_repository', help='Triton model repository path')
@click.option('--max-batch-size', default=8, type=int, help='Maximum batch size')
@click.option('--dynamic-batching/--no-dynamic-batching', default=True, help='Enable dynamic batching')
@click.option('--config', type=click.Path(exists=True), help='YAML config file with Triton settings')
def setup_triton(engine, model_name, repository, max_batch_size, dynamic_batching, config):
    """Setup Triton Inference Server model repository."""
    logger.info(f"{Fore.GREEN}Setting up Triton model repository...{Style.RESET_ALL}")
    
    try:
        # Load config if provided
        config_data = {}
        if config:
            with open(config, 'r') as f:
                config_data = yaml.safe_load(f)
        
        # Extract metadata from engine
        import onnx
        # For now, use basic metadata - in production, extract from engine
        model_metadata = {
            'inputs': {'input': {'shape': [-1, 3, 224, 224], 'dtype': 1}},
            'outputs': {'output': {'shape': [-1, 1000], 'dtype': 1}}
        }
        
        # Initialize config generator
        config_gen = TritonConfigGenerator(model_repository=repository)
        
        # Create model repository
        model_dir = config_gen.create_model_repository(
            model_name=model_name,
            engine_path=engine,
            model_metadata=model_metadata,
            max_batch_size=max_batch_size,
            dynamic_batching=dynamic_batching,
            **config_data
        )
        
        logger.info(f"{Fore.GREEN}✓ Triton setup successful!{Style.RESET_ALL}")
        logger.info(f"Model repository created at: {model_dir}")
        logger.info(f"\nTo start Triton server, run:")
        logger.info(f"  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\")
        logger.info(f"    -v {os.path.abspath(repository)}:/models \\")
        logger.info(f"    nvcr.io/nvidia/tritonserver:24.07-py3 \\")
        logger.info(f"    tritonserver --model-repository=/models")
        
    except Exception as e:
        logger.error(f"{Fore.RED}✗ Triton setup failed: {e}{Style.RESET_ALL}")
        sys.exit(1)


@cli.command()
@click.option('--model', required=True, help='Model name or path')
@click.option('--framework', default='huggingface', type=click.Choice(['pytorch', 'huggingface', 'onnx']),
              help='Source framework')
@click.option('--revision', default=None, help='Model revision (for HuggingFace)')
@click.option('--model-name', help='Model name in Triton (defaults to model name)')
@click.option('--precision', default='fp16', type=click.Choice(['fp32', 'fp16', 'int8']),
              help='Precision mode')
@click.option('--batch-sizes', default='1,4,8', help='Batch sizes (min,opt,max)')
@click.option('--output-dir', default='./deployment', help='Output directory')
@click.option('--enable-triton/--no-triton', default=True, help='Setup Triton repository')
@click.option('--config', type=click.Path(exists=True), help='YAML config file')
@click.option('--auto-profiles', is_flag=True, help='Auto-detect and configure dynamic shapes')
def deploy(model, framework, revision, model_name, precision, batch_sizes, 
           output_dir, enable_triton, config, auto_profiles):
    """
    One-click deployment: Convert → Build → Setup Triton.
    
    This is the main command that orchestrates the entire deployment pipeline.
    """
    logger.info(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    logger.info(f"{Fore.CYAN}Starting One-Click Deployment Pipeline{Style.RESET_ALL}")
    logger.info(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    
    try:
        # Setup directories
        output_path = Path(output_dir)
        models_dir = output_path / 'models'
        engines_dir = output_path / 'engines'
        repo_dir = output_path / 'model_repository'
        
        models_dir.mkdir(parents=True, exist_ok=True)
        engines_dir.mkdir(parents=True, exist_ok=True)
        
        # Load config if provided
        config_data = {}
        if config:
            with open(config, 'r') as f:
                config_data = yaml.safe_load(f)
        
        # Set model name
        if not model_name:
            model_name = model.replace('/', '_').replace('-', '_')
        
        # Step 1: Convert to ONNX
        logger.info(f"\n{Fore.YELLOW}[1/3] Converting model to ONNX...{Style.RESET_ALL}")
        converter = ModelConverter(output_dir=str(models_dir))
        onnx_path, metadata = converter.convert_to_onnx(
            model_name=model,
            framework=framework,
            revision=revision,
            **config_data.get('conversion', {})
        )
        logger.info(f"{Fore.GREEN}✓ ONNX conversion complete: {onnx_path}{Style.RESET_ALL}")
        
        # Step 2: Build TensorRT engine
        logger.info(f"\n{Fore.YELLOW}[2/3] Building TensorRT engine...{Style.RESET_ALL}")
        builder = TensorRTBuilder(output_dir=str(engines_dir))
        
        batch_size_list = [int(x) for x in batch_sizes.split(',')]
        engine_path = builder.optimize_for_batch_size(
            onnx_path=onnx_path,
            engine_name=model_name,
            batch_sizes=batch_size_list,
            precision=precision,
            **config_data.get('build', {})
        )
        logger.info(f"{Fore.GREEN}✓ TensorRT engine built: {engine_path}{Style.RESET_ALL}")
        
        # Step 3: Setup Triton (if enabled)
        if enable_triton:
            logger.info(f"\n{Fore.YELLOW}[3/3] Setting up Triton Inference Server...{Style.RESET_ALL}")
            config_gen = TritonConfigGenerator(model_repository=str(repo_dir))
            
            model_dir = config_gen.create_model_repository(
                model_name=model_name,
                engine_path=engine_path,
                model_metadata=metadata,
                **config_data.get('triton', {})
            )
            logger.info(f"{Fore.GREEN}✓ Triton repository created: {model_dir}{Style.RESET_ALL}")
        
        # Success summary
        logger.info(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        logger.info(f"{Fore.GREEN}✓ Deployment Pipeline Complete!{Style.RESET_ALL}")
        logger.info(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        logger.info(f"\nDeployment artifacts:")
        logger.info(f"  • ONNX model:     {onnx_path}")
        logger.info(f"  • TensorRT engine: {engine_path}")
        if enable_triton:
            logger.info(f"  • Triton repository: {repo_dir}")
            logger.info(f"\n{Fore.CYAN}Next steps:{Style.RESET_ALL}")
            logger.info(f"1. Start Triton server:")
            logger.info(f"   docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\")
            logger.info(f"     -v {os.path.abspath(repo_dir)}:/models \\")
            logger.info(f"     nvcr.io/nvidia/tritonserver:24.07-py3 \\")
            logger.info(f"     tritonserver --model-repository=/models")
            logger.info(f"\n2. Test inference:")
            logger.info(f"   trt-multimodal-deploy validate --triton-url localhost:8001 --model-name {model_name}")
        
    except Exception as e:
        logger.error(f"\n{Fore.RED}✗ Deployment failed: {e}{Style.RESET_ALL}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.option('--onnx', type=click.Path(exists=True), help='Path to ONNX model')
@click.option('--engine', type=click.Path(exists=True), help='Path to TensorRT engine')
@click.option('--config', type=click.Path(exists=True), help='Path to Triton config')
@click.option('--triton-url', default='localhost:8001', help='Triton server URL')
@click.option('--model-name', help='Model name in Triton')
def validate(onnx, engine, config, triton_url, model_name):
    """Validate models and deployment configuration."""
    logger.info(f"{Fore.GREEN}Running validation checks...{Style.RESET_ALL}")
    
    try:
        validator = ModelValidator()
        
        results = validator.run_health_check(
            onnx_path=onnx,
            engine_path=engine,
            config_path=config,
            triton_url=triton_url if model_name else None,
            model_name=model_name
        )
        
        # Print results
        logger.info(f"\n{Fore.CYAN}Validation Results:{Style.RESET_ALL}")
        logger.info(f"Timestamp: {results['timestamp']}")
        logger.info(f"Overall Status: {results['overall_status']}")
        
        for check_name, check_result in results['checks'].items():
            status = check_result.get('valid', check_result.get('success', False))
            status_str = f"{Fore.GREEN}✓ PASSED{Style.RESET_ALL}" if status else f"{Fore.RED}✗ FAILED{Style.RESET_ALL}"
            logger.info(f"\n{check_name}: {status_str}")
            
            if 'issues' in check_result and check_result['issues']:
                for issue in check_result['issues']:
                    logger.warning(f"  - {issue}")
            
            if 'results' in check_result:
                logger.info(f"  Results: {check_result['results']}")
        
        if results['overall_status'] == 'PASSED':
            logger.info(f"\n{Fore.GREEN}✓ All validation checks passed!{Style.RESET_ALL}")
        else:
            logger.warning(f"\n{Fore.YELLOW}⚠ Some validation checks failed{Style.RESET_ALL}")
            sys.exit(1)
        
    except Exception as e:
        logger.error(f"{Fore.RED}✗ Validation failed: {e}{Style.RESET_ALL}")
        sys.exit(1)


def main():
    """Main entry point."""
    try:
        cli()
    except KeyboardInterrupt:
        logger.info(f"\n{Fore.YELLOW}Operation cancelled by user{Style.RESET_ALL}")
        sys.exit(130)
    except Exception as e:
        logger.error(f"{Fore.RED}Unexpected error: {e}{Style.RESET_ALL}")
        sys.exit(1)


if __name__ == '__main__':
    main()
