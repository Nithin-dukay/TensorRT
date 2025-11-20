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

"""
TensorRT Multi-Modal Model Deployment Tool

One-click containerized workflow for deploying multi-modal models
using ONNX → TensorRT → Triton Server pipeline.
"""

import os
import sys
import logging
import argparse
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

import click
from colorama import init, Fore, Style
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_loader import ModelLoader
from onnx_converter import ONNXConverter
from trt_builder import TRTBuilder
from triton_config_generator import TritonConfigGenerator
from validator import Validator

# Initialize colorama
init(autoreset=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiModalDeployer:
    """Main deployment orchestrator"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize deployer
        
        Args:
            config: Deployment configuration
        """
        self.config = config
        self.work_dir = Path(config.get("work_dir", "./workspace"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.model_loader = ModelLoader(cache_dir=str(self.work_dir / "models"))
        self.onnx_converter = ONNXConverter(output_dir=str(self.work_dir / "onnx"))
        self.trt_builder = TRTBuilder(output_dir=str(self.work_dir / "engines"))
        self.triton_generator = TritonConfigGenerator(
            model_repository=str(self.work_dir / "model_repository")
        )
        self.validator = Validator()
        
    def deploy(self) -> bool:
        """
        Execute full deployment pipeline
        
        Returns:
            True if deployment succeeds
        """
        try:
            click.echo(f"\n{Fore.CYAN}{'='*60}")
            click.echo(f"{Fore.CYAN}TensorRT Multi-Modal Model Deployment")
            click.echo(f"{Fore.CYAN}{'='*60}\n")
            
            # Step 1: Check system requirements
            click.echo(f"{Fore.YELLOW}[1/6] Checking system requirements...")
            sys_info = self.validator.check_system_requirements()
            if sys_info["warnings"]:
                for warning in sys_info["warnings"]:
                    click.echo(f"{Fore.YELLOW}  ⚠ {warning}")
            if sys_info["cuda_available"]:
                click.echo(f"{Fore.GREEN}  ✓ CUDA available: {sys_info.get('cuda_version', 'unknown')}")
            if sys_info["tensorrt_available"]:
                click.echo(f"{Fore.GREEN}  ✓ TensorRT available: {sys_info.get('tensorrt_version', 'unknown')}")
            
            # Step 2: Load model
            click.echo(f"\n{Fore.YELLOW}[2/6] Loading model...")
            model, model_config = self._load_model()
            click.echo(f"{Fore.GREEN}  ✓ Model loaded successfully")
            
            # Step 3: Convert to ONNX
            click.echo(f"\n{Fore.YELLOW}[3/6] Converting to ONNX...")
            onnx_path = self._convert_to_onnx(model, model_config)
            click.echo(f"{Fore.GREEN}  ✓ ONNX model created: {onnx_path}")
            
            # Validate ONNX compatibility
            compat_results = self.validator.validate_onnx_compatibility(onnx_path)
            if not compat_results["compatible"]:
                click.echo(f"{Fore.RED}  ✗ ONNX model has compatibility issues")
                for error in compat_results["errors"]:
                    click.echo(f"{Fore.RED}    - {error}")
                return False
            
            # Step 4: Build TensorRT engine
            click.echo(f"\n{Fore.YELLOW}[4/6] Building TensorRT engine...")
            engine_path = self._build_trt_engine(onnx_path)
            click.echo(f"{Fore.GREEN}  ✓ TensorRT engine created: {engine_path}")
            
            # Step 5: Setup Triton
            if self.config.get("enable_triton", False):
                click.echo(f"\n{Fore.YELLOW}[5/6] Setting up Triton Inference Server...")
                model_dir = self._setup_triton(engine_path)
                click.echo(f"{Fore.GREEN}  ✓ Triton model repository created: {model_dir}")
                
                # Step 6: Validate deployment
                if self.config.get("validate", True):
                    click.echo(f"\n{Fore.YELLOW}[6/6] Validating deployment...")
                    if self.config.get("triton_url"):
                        validation_results = self.validator.validate_triton_deployment(
                            model_name=self.config["model_name"],
                            triton_url=self.config["triton_url"]
                        )
                        if validation_results["model_ready"]:
                            click.echo(f"{Fore.GREEN}  ✓ Deployment validated successfully")
                        else:
                            click.echo(f"{Fore.YELLOW}  ⚠ Triton server not accessible for validation")
                    else:
                        click.echo(f"{Fore.YELLOW}  ⚠ Skipping validation (Triton server not running)")
            else:
                click.echo(f"\n{Fore.YELLOW}[5/6] Skipping Triton setup (not enabled)")
                click.echo(f"\n{Fore.YELLOW}[6/6] Skipping validation")
            
            # Success
            click.echo(f"\n{Fore.GREEN}{'='*60}")
            click.echo(f"{Fore.GREEN}✓ Deployment completed successfully!")
            click.echo(f"{Fore.GREEN}{'='*60}\n")
            
            self._print_summary()
            
            return True
            
        except Exception as e:
            click.echo(f"\n{Fore.RED}✗ Deployment failed: {e}")
            logger.exception("Deployment failed")
            return False
    
    def _load_model(self):
        """Load model from source"""
        if self.config.get("model_path"):
            # Load from local path
            return self.model_loader.load_from_local(self.config["model_path"])
        elif self.config.get("model"):
            # Load from HuggingFace
            return self.model_loader.load_from_huggingface(
                model_name=self.config["model"],
                revision=self.config.get("revision"),
                token=self.config.get("hf_token")
            )
        else:
            raise ValueError("Either --model or --model-path must be specified")
    
    def _convert_to_onnx(self, model, model_config):
        """Convert model to ONNX"""
        # Get input/output configuration
        input_shapes = self.config.get("input_shapes", {})
        input_names = self.config.get("input_names", ["input"])
        output_names = self.config.get("output_names", ["output"])
        
        # Auto-detect if not provided
        if not input_shapes:
            model_info = self.model_loader.detect_model_info(model)
            if model_info["is_vision"]:
                input_shapes = {"pixel_values": (1, 3, 224, 224)}
            elif model_info["is_language"]:
                input_shapes = {"input_ids": (1, 128), "attention_mask": (1, 128)}
            else:
                input_shapes = {"input": (1, 3, 224, 224)}
        
        return self.onnx_converter.convert_to_onnx(
            model=model,
            model_name=self.config["model_name"],
            input_shapes=input_shapes,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=self.config.get("dynamic_axes"),
            opset_version=self.config.get("opset_version", 17)
        )
    
    def _build_trt_engine(self, onnx_path: str) -> str:
        """Build TensorRT engine"""
        return self.trt_builder.build_engine_with_trtexec(
            onnx_path=onnx_path,
            engine_name=self.config["model_name"],
            min_shapes=self.config.get("min_shapes"),
            opt_shapes=self.config.get("opt_shapes"),
            max_shapes=self.config.get("max_shapes"),
            fp16=self.config.get("fp16", False),
            int8=self.config.get("int8", False),
            workspace_size=self.config.get("workspace_size", 4096),
            use_cuda_graph=self.config.get("use_cuda_graph", True),
            verbose=self.config.get("verbose", False)
        )
    
    def _setup_triton(self, engine_path: str) -> str:
        """Setup Triton model repository"""
        # Get input/output specs
        inputs = self.config.get("triton_inputs", [
            {"name": "input", "dtype": "float32", "dims": [3, 224, 224]}
        ])
        outputs = self.config.get("triton_outputs", [
            {"name": "output", "dtype": "float32", "dims": [1000]}
        ])
        
        model_dir = self.triton_generator.create_model_repository(
            model_name=self.config["model_name"],
            engine_path=engine_path,
            inputs=inputs,
            outputs=outputs,
            max_batch_size=self.config.get("max_batch_size", 0),
            instance_group=self.config.get("instance_group"),
            dynamic_batching=self.config.get("dynamic_batching"),
            optimization=self.config.get("optimization")
        )
        
        # Generate client example
        client_path = self.work_dir / f"{self.config['model_name']}_client.py"
        self.triton_generator.generate_client_example(
            model_name=self.config["model_name"],
            inputs=inputs,
            outputs=outputs,
            output_path=str(client_path)
        )
        
        return model_dir
    
    def _print_summary(self):
        """Print deployment summary"""
        model_name = self.config['model_name']
        click.echo(f"{Fore.CYAN}Deployment Summary:")
        click.echo(f"  Model: {model_name}")
        click.echo(f"  Workspace: {self.work_dir}")
        click.echo(f"  ONNX: {self.work_dir / 'onnx' / f'{model_name}.onnx'}")
        click.echo(f"  Engine: {self.work_dir / 'engines' / f'{model_name}.plan'}")
        
        if self.config.get("enable_triton"):
            click.echo(f"  Model Repository: {self.work_dir / 'model_repository'}")
            click.echo(f"\n{Fore.CYAN}To start Triton Server:")
            click.echo(f"  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\")
            click.echo(f"    -v {self.work_dir / 'model_repository'}:/models \\")
            click.echo(f"    nvcr.io/nvidia/tritonserver:24.07-py3 \\")
            click.echo(f"    tritonserver --model-repository=/models")


@click.command()
@click.option('--model', help='HuggingFace model name (e.g., black-forest-labs/FLUX.1-dev)')
@click.option('--model-path', help='Local path to model')
@click.option('--model-name', required=True, help='Name for the deployed model')
@click.option('--revision', help='Model revision/commit hash')
@click.option('--config', 'config_file', help='Path to YAML configuration file')
@click.option('--enable-triton', is_flag=True, help='Enable Triton Inference Server setup')
@click.option('--fp16', is_flag=True, help='Enable FP16 precision')
@click.option('--int8', is_flag=True, help='Enable INT8 precision')
@click.option('--work-dir', default='./workspace', help='Working directory for outputs')
@click.option('--triton-url', help='Triton server URL for validation')
@click.option('--verbose', is_flag=True, help='Enable verbose logging')
def main(model, model_path, model_name, revision, config_file, enable_triton, 
         fp16, int8, work_dir, triton_url, verbose):
    """
    TensorRT Multi-Modal Model Deployment Tool
    
    Deploy multi-modal models using ONNX → TensorRT → Triton Server pipeline.
    
    Examples:
    
      # Deploy a HuggingFace model with Triton
      trt-multimodal-deploy --model microsoft/resnet-50 --model-name resnet50 --enable-triton --fp16
      
      # Deploy from local model
      trt-multimodal-deploy --model-path ./my_model --model-name my_model --enable-triton
      
      # Use configuration file
      trt-multimodal-deploy --config flux_config.yaml
    """
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    config = {}
    if config_file:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
    
    # Override with CLI arguments
    if model:
        config['model'] = model
    if model_path:
        config['model_path'] = model_path
    if model_name:
        config['model_name'] = model_name
    if revision:
        config['revision'] = revision
    if enable_triton:
        config['enable_triton'] = True
    if fp16:
        config['fp16'] = True
    if int8:
        config['int8'] = True
    if work_dir:
        config['work_dir'] = work_dir
    if triton_url:
        config['triton_url'] = triton_url
    if verbose:
        config['verbose'] = True
    
    # Validate configuration
    if not config.get('model') and not config.get('model_path'):
        click.echo(f"{Fore.RED}Error: Either --model or --model-path must be specified")
        sys.exit(1)
    
    if not config.get('model_name'):
        click.echo(f"{Fore.RED}Error: --model-name is required")
        sys.exit(1)
    
    # Run deployment
    deployer = MultiModalDeployer(config)
    success = deployer.deploy()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
