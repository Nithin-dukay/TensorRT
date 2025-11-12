#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import sys
from pathlib import Path
from typing import Optional
from .utils import Logger, validate_environment, load_config, get_cuda_version, get_tensorrt_version
from .model_loader import ModelLoader
from .onnx_exporter import ONNXExporter
from .trt_builder import TRTBuilder
from .triton_config import TritonConfigGenerator


def print_banner():
    """Print tool banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║   TensorRT Multi-Modal Model Deployment Tool v1.0.0          ║
║   ONNX → TensorRT → Triton Server Pipeline                   ║
║   Copyright (c) 2025 NVIDIA CORPORATION                       ║
╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_environment(logger: Logger) -> bool:
    """Check and display environment information."""
    logger.info("Checking environment...")
    
    # Validate environment
    is_valid, errors = validate_environment()
    
    if not is_valid:
        logger.error("Environment validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        return False
    
    # Display environment info
    cuda_version = get_cuda_version()
    trt_version = get_tensorrt_version()
    
    logger.info(f"CUDA Version: {cuda_version}")
    logger.info(f"TensorRT Version: {trt_version}")
    logger.success("Environment validation passed")
    
    return True


def deploy_model(args, logger: Logger):
    """Main deployment workflow."""
    
    # Check environment
    if not check_environment(logger):
        sys.exit(1)
    
    # Initialize components
    model_loader = ModelLoader(cache_dir=args.cache_dir, logger=logger)
    onnx_exporter = ONNXExporter(logger=logger)
    trt_builder = TRTBuilder(logger=logger)
    triton_generator = TritonConfigGenerator(logger=logger)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    onnx_dir = output_dir / "onnx"
    engine_dir = output_dir / "engines"
    triton_dir = output_dir / "triton_repo"
    
    onnx_dir.mkdir(exist_ok=True)
    engine_dir.mkdir(exist_ok=True)
    triton_dir.mkdir(exist_ok=True)
    
    try:
        # Step 1: Load model
        logger.info("=" * 60)
        logger.info("STEP 1: Loading Model")
        logger.info("=" * 60)
        
        if args.model:
            model, processor, config = model_loader.load_from_huggingface(
                model_name=args.model,
                revision=args.revision,
                token=args.hf_token,
                trust_remote_code=args.trust_remote_code
            )
        elif args.model_path:
            model, processor, config = model_loader.load_from_local(
                model_path=args.model_path
            )
        else:
            logger.error("Either --model or --model-path must be specified")
            sys.exit(1)
        
        model_name = args.model_name or config.get('model_name', 'model').split('/')[-1]
        
        # Step 2: Export to ONNX
        logger.info("=" * 60)
        logger.info("STEP 2: Exporting to ONNX")
        logger.info("=" * 60)
        
        if args.onnx_path:
            onnx_path = args.onnx_path
            logger.info(f"Using existing ONNX model: {onnx_path}")
        else:
            logger.warning("Automatic ONNX export requires model-specific implementation")
            logger.warning("Please provide ONNX model using --onnx-path")
            logger.info("For manual export, refer to the documentation")
            sys.exit(1)
        
        # Verify ONNX model
        if not onnx_exporter.verify_onnx_model(onnx_path):
            logger.error("ONNX model verification failed")
            sys.exit(1)
        
        # Check operator support
        supported_ops, unsupported_ops = onnx_exporter.check_operator_support(onnx_path)
        if unsupported_ops:
            logger.warning(f"Found {len(unsupported_ops)} potentially unsupported operators")
            if not args.force:
                logger.error("Use --force to continue anyway")
                sys.exit(1)
        
        # Step 3: Build TensorRT engine
        logger.info("=" * 60)
        logger.info("STEP 3: Building TensorRT Engine")
        logger.info("=" * 60)
        
        engine_path = engine_dir / f"{model_name}.plan"
        
        # Create optimization profiles if auto-profiles is enabled
        optimization_profiles = None
        if args.auto_profiles:
            logger.info("Auto-generating optimization profiles...")
            # This would need model-specific logic
            logger.warning("Auto-profile generation requires model-specific configuration")
        
        engine_path = trt_builder.build_engine(
            onnx_path=onnx_path,
            engine_path=str(engine_path),
            precision=args.precision,
            max_workspace_size=args.workspace_size * (1 << 30),  # Convert GB to bytes
            optimization_profiles=optimization_profiles
        )
        
        # Validate engine
        if not trt_builder.validate_engine(engine_path):
            logger.error("Engine validation failed")
            sys.exit(1)
        
        # Get engine info
        engine_info = trt_builder.get_engine_info(engine_path)
        
        # Step 4: Create Triton configuration
        if args.enable_triton:
            logger.info("=" * 60)
            logger.info("STEP 4: Creating Triton Server Configuration")
            logger.info("=" * 60)
            
            triton_generator.create_model_repository(
                repo_path=str(triton_dir),
                model_name=model_name,
                engine_path=engine_path,
                engine_info=engine_info,
                max_batch_size=args.max_batch_size,
                instance_count=args.instance_count,
                dynamic_batching=args.dynamic_batching
            )
            
            # Validate repository
            if not triton_generator.validate_repository(str(triton_dir)):
                logger.error("Triton repository validation failed")
                sys.exit(1)
            
            logger.success(f"Triton model repository created at: {triton_dir}")
            logger.info("\nTo start Triton Server:")
            logger.info(f"  tritonserver --model-repository={triton_dir}")
        
        # Step 5: Benchmark (optional)
        if args.benchmark:
            logger.info("=" * 60)
            logger.info("STEP 5: Benchmarking Engine")
            logger.info("=" * 60)
            
            results = trt_builder.benchmark_engine(
                engine_path=engine_path,
                num_iterations=args.benchmark_iterations
            )
            
            if results:
                logger.info("\nBenchmark Results:")
                logger.info(f"  Mean Latency: {results['mean_latency_ms']:.2f} ms")
                logger.info(f"  Std Latency:  {results['std_latency_ms']:.2f} ms")
                logger.info(f"  Min Latency:  {results['min_latency_ms']:.2f} ms")
                logger.info(f"  Max Latency:  {results['max_latency_ms']:.2f} ms")
                logger.info(f"  Throughput:   {results['throughput_fps']:.2f} FPS")
        
        # Summary
        logger.info("=" * 60)
        logger.success("DEPLOYMENT COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Model Name:     {model_name}")
        logger.info(f"ONNX Model:     {onnx_path}")
        logger.info(f"TRT Engine:     {engine_path}")
        if args.enable_triton:
            logger.info(f"Triton Repo:    {triton_dir}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="TensorRT Multi-Modal Model Deployment Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy from HuggingFace with existing ONNX
  trt-multimodal-deploy --model black-forest-labs/FLUX.1-dev \\
                        --onnx-path model.onnx \\
                        --enable-triton

  # Deploy from local model
  trt-multimodal-deploy --model-path ./my_model \\
                        --onnx-path model.onnx \\
                        --precision fp16 \\
                        --benchmark

  # Use configuration file
  trt-multimodal-deploy --config configs/flux.yaml
        """
    )
    
    # Model source
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--model", type=str, help="HuggingFace model identifier")
    source_group.add_argument("--model-path", type=str, help="Path to local model directory")
    source_group.add_argument("--config", type=str, help="Path to configuration YAML file")
    
    # Model options
    parser.add_argument("--model-name", type=str, help="Custom model name for deployment")
    parser.add_argument("--revision", type=str, help="Model revision/commit hash")
    parser.add_argument("--hf-token", type=str, help="HuggingFace API token")
    parser.add_argument("--trust-remote-code", action="store_true", 
                       help="Trust remote code execution")
    
    # ONNX options
    parser.add_argument("--onnx-path", type=str, help="Path to existing ONNX model")
    parser.add_argument("--opset-version", type=int, default=17, 
                       help="ONNX opset version (default: 17)")
    
    # TensorRT options
    parser.add_argument("--precision", type=str, choices=["fp32", "fp16", "int8"], 
                       default="fp16", help="TensorRT precision mode (default: fp16)")
    parser.add_argument("--workspace-size", type=int, default=4, 
                       help="Max workspace size in GB (default: 4)")
    parser.add_argument("--auto-profiles", action="store_true", 
                       help="Auto-generate optimization profiles")
    
    # Triton options
    parser.add_argument("--enable-triton", action="store_true", 
                       help="Generate Triton Server configuration")
    parser.add_argument("--max-batch-size", type=int, default=16, 
                       help="Maximum batch size (default: 16)")
    parser.add_argument("--instance-count", type=int, default=1, 
                       help="Number of model instances (default: 1)")
    parser.add_argument("--dynamic-batching", action="store_true", default=True,
                       help="Enable dynamic batching (default: True)")
    
    # Output options
    parser.add_argument("--output-dir", type=str, default="./deployment_output",
                       help="Output directory (default: ./deployment_output)")
    parser.add_argument("--cache-dir", type=str, 
                       help="Cache directory for downloaded models")
    
    # Benchmark options
    parser.add_argument("--benchmark", action="store_true", 
                       help="Benchmark the engine after building")
    parser.add_argument("--benchmark-iterations", type=int, default=100,
                       help="Number of benchmark iterations (default: 100)")
    
    # Other options
    parser.add_argument("--force", action="store_true", 
                       help="Force deployment even with warnings")
    parser.add_argument("--verbose", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Initialize logger
    logger = Logger(level="DEBUG" if args.verbose else "INFO")
    
    # Load config file if provided
    if args.config:
        logger.info(f"Loading configuration from {args.config}")
        config = load_config(args.config)
        
        # Override args with config values
        for key, value in config.items():
            if not getattr(args, key, None):
                setattr(args, key, value)
    
    # Validate arguments
    if not args.model and not args.model_path and not args.config:
        logger.error("One of --model, --model-path, or --config must be specified")
        parser.print_help()
        sys.exit(1)
    
    # Run deployment
    deploy_model(args, logger)


if __name__ == "__main__":
    main()
