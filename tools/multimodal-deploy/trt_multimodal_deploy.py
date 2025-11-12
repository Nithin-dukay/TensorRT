#!/usr/bin/env python3
"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

TensorRT Multi-Modal Model Deployment Tool

One-click containerized workflow for deploying multi-modal models
(FLUX, Qwen-VL, LLaVA, Whisper, etc.) via ONNX→TensorRT→Triton Server pipeline.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from colorama import Fore, Style, init
from tabulate import tabulate

# Initialize colorama for cross-platform colored output
init(autoreset=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format=f'{Fore.CYAN}[%(asctime)s]{Style.RESET_ALL} %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class MultiModalDeployer:
    """Main deployment orchestrator for multi-modal models."""
    
    def __init__(self, args):
        self.args = args
        self.work_dir = Path(args.work_dir).resolve()
        self.model_name = args.model.replace('/', '_')
        self.model_dir = self.work_dir / self.model_name
        self.onnx_path = self.model_dir / f"{self.model_name}.onnx"
        self.engine_path = self.model_dir / f"{self.model_name}.plan"
        self.triton_repo = self.work_dir / "triton_model_repository"
        
        # Create directories
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
    def run(self):
        """Execute the full deployment pipeline."""
        try:
            logger.info(f"{Fore.GREEN}Starting Multi-Modal Model Deployment Pipeline{Style.RESET_ALL}")
            logger.info(f"Model: {Fore.YELLOW}{self.args.model}{Style.RESET_ALL}")
            logger.info(f"Working Directory: {Fore.YELLOW}{self.work_dir}{Style.RESET_ALL}")
            
            # Step 1: Download model
            if not self.args.skip_download:
                self._download_model()
            
            # Step 2: Export to ONNX
            if not self.args.skip_onnx and not self.onnx_path.exists():
                self._export_to_onnx()
            elif self.onnx_path.exists():
                logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} ONNX model already exists: {self.onnx_path}")
            
            # Step 3: Convert to TensorRT
            if not self.args.skip_trt and not self.engine_path.exists():
                self._convert_to_tensorrt()
            elif self.engine_path.exists():
                logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} TensorRT engine already exists: {self.engine_path}")
            
            # Step 4: Setup Triton
            if self.args.enable_triton:
                self._setup_triton()
            
            # Step 5: Validate
            if self.args.validate:
                self._validate_deployment()
            
            logger.info(f"\n{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
            logger.info(f"{Fore.GREEN}✓ Deployment completed successfully!{Style.RESET_ALL}")
            logger.info(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}\n")
            
            self._print_summary()
            
        except Exception as e:
            logger.error(f"{Fore.RED}✗ Deployment failed: {str(e)}{Style.RESET_ALL}")
            if self.args.verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    
    def _download_model(self):
        """Download model from HuggingFace."""
        logger.info(f"\n{Fore.CYAN}[Step 1/5] Downloading model from HuggingFace...{Style.RESET_ALL}")
        
        try:
            from huggingface_hub import snapshot_download
            
            cache_dir = self.model_dir / "hf_cache"
            
            logger.info(f"Downloading {self.args.model}...")
            if self.args.revision:
                logger.info(f"Revision: {self.args.revision}")
            
            snapshot_download(
                repo_id=self.args.model,
                revision=self.args.revision,
                cache_dir=str(cache_dir),
                local_dir=str(self.model_dir / "model_files"),
                local_dir_use_symlinks=False
            )
            
            logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} Model downloaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to download model: {str(e)}")
            raise
    
    def _export_to_onnx(self):
        """Export model to ONNX format."""
        logger.info(f"\n{Fore.CYAN}[Step 2/5] Exporting model to ONNX...{Style.RESET_ALL}")
        
        # Load model profile if available
        profile_path = Path(__file__).parent / "model_profiles" / f"{self._get_model_type()}.yaml"
        
        if profile_path.exists():
            logger.info(f"Using model profile: {profile_path.name}")
            with open(profile_path) as f:
                profile = yaml.safe_load(f)
            
            # Use converter module
            converter_module = profile.get('converter_module')
            if converter_module:
                self._run_converter(converter_module, profile)
            else:
                self._generic_onnx_export(profile)
        else:
            logger.warning(f"No profile found for model type. Using generic export.")
            self._generic_onnx_export({})
        
        if self.onnx_path.exists():
            logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} ONNX export completed: {self.onnx_path}")
        else:
            raise RuntimeError("ONNX export failed - file not created")
    
    def _run_converter(self, converter_module: str, profile: Dict):
        """Run model-specific converter."""
        converter_path = Path(__file__).parent / "converters" / f"{converter_module}.py"
        
        if not converter_path.exists():
            logger.warning(f"Converter {converter_module} not found, using generic export")
            self._generic_onnx_export(profile)
            return
        
        cmd = [
            sys.executable,
            str(converter_path),
            "--model", self.args.model,
            "--output", str(self.onnx_path),
            "--model-dir", str(self.model_dir / "model_files")
        ]
        
        if self.args.revision:
            cmd.extend(["--revision", self.args.revision])
        
        logger.info(f"Running converter: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"Converter failed:\n{result.stderr}")
            raise RuntimeError("ONNX conversion failed")
        
        logger.info(result.stdout)
    
    def _generic_onnx_export(self, profile: Dict):
        """Generic ONNX export for standard models."""
        logger.info("Performing generic ONNX export...")
        
        try:
            import torch
            from transformers import AutoModel, AutoConfig
            
            model_path = self.model_dir / "model_files"
            config = AutoConfig.from_pretrained(str(model_path))
            model = AutoModel.from_pretrained(str(model_path))
            model.eval()
            
            # Create dummy inputs based on config
            batch_size = 1
            seq_length = profile.get('default_seq_length', 128)
            
            dummy_input = torch.randint(0, config.vocab_size, (batch_size, seq_length))
            
            # Export to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                str(self.onnx_path),
                input_names=['input_ids'],
                output_names=['output'],
                dynamic_axes={
                    'input_ids': {0: 'batch', 1: 'sequence'},
                    'output': {0: 'batch', 1: 'sequence'}
                },
                opset_version=17,
                do_constant_folding=True
            )
            
            logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} Generic ONNX export completed")
            
        except Exception as e:
            logger.error(f"Generic ONNX export failed: {str(e)}")
            raise
    
    def _convert_to_tensorrt(self):
        """Convert ONNX model to TensorRT engine."""
        logger.info(f"\n{Fore.CYAN}[Step 3/5] Converting to TensorRT engine...{Style.RESET_ALL}")
        
        # Build trtexec command
        cmd = [
            "trtexec",
            f"--onnx={self.onnx_path}",
            f"--saveEngine={self.engine_path}",
        ]
        
        # Add optimization flags
        if self.args.fp16:
            cmd.append("--fp16")
            logger.info("Enabling FP16 precision")
        
        if self.args.int8:
            cmd.append("--int8")
            logger.info("Enabling INT8 precision")
            if self.args.calib_cache:
                cmd.append(f"--calib={self.args.calib_cache}")
        
        if self.args.workspace:
            cmd.append(f"--workspace={self.args.workspace}")
        
        # Add dynamic shapes if specified
        if self.args.min_shapes:
            cmd.append(f"--minShapes={self.args.min_shapes}")
        if self.args.opt_shapes:
            cmd.append(f"--optShapes={self.args.opt_shapes}")
        if self.args.max_shapes:
            cmd.append(f"--maxShapes={self.args.max_shapes}")
        
        # Use CUDA graph for optimization
        cmd.append("--useCudaGraph")
        
        # Verbose output
        if self.args.verbose:
            cmd.append("--verbose")
        
        logger.info(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            
            if result.returncode != 0:
                logger.error(f"TensorRT conversion failed:\n{result.stderr}")
                raise RuntimeError("TensorRT conversion failed")
            
            if self.args.verbose:
                logger.info(result.stdout)
            
            logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} TensorRT engine created: {self.engine_path}")
            
            # Inspect engine
            self._inspect_engine()
            
        except subprocess.TimeoutExpired:
            logger.error("TensorRT conversion timed out (1 hour limit)")
            raise
        except FileNotFoundError:
            logger.error("trtexec not found. Please ensure TensorRT is installed.")
            raise
    
    def _inspect_engine(self):
        """Inspect TensorRT engine using polygraphy."""
        logger.info("Inspecting TensorRT engine...")
        
        try:
            cmd = ["polygraphy", "inspect", "model", str(self.engine_path)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                logger.info(f"\n{Fore.YELLOW}Engine Information:{Style.RESET_ALL}")
                print(result.stdout)
            else:
                logger.warning("Could not inspect engine with polygraphy")
                
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("Polygraphy not available for engine inspection")
    
    def _setup_triton(self):
        """Setup Triton Inference Server model repository."""
        logger.info(f"\n{Fore.CYAN}[Step 4/5] Setting up Triton model repository...{Style.RESET_ALL}")
        
        from triton_config_generator import TritonConfigGenerator
        
        # Create Triton model repository structure
        model_repo_path = self.triton_repo / self.model_name
        model_version_path = model_repo_path / "1"
        model_version_path.mkdir(parents=True, exist_ok=True)
        
        # Copy engine to Triton repository
        import shutil
        triton_engine_path = model_version_path / "model.plan"
        shutil.copy2(self.engine_path, triton_engine_path)
        logger.info(f"Copied engine to: {triton_engine_path}")
        
        # Generate config.pbtxt
        config_generator = TritonConfigGenerator(
            model_name=self.model_name,
            engine_path=self.engine_path,
            platform="tensorrt_plan"
        )
        
        config_content = config_generator.generate_config(
            max_batch_size=self.args.max_batch_size,
            instance_count=self.args.instance_count
        )
        
        config_path = model_repo_path / "config.pbtxt"
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} Triton config created: {config_path}")
        logger.info(f"{Fore.GREEN}✓{Style.RESET_ALL} Triton model repository ready: {self.triton_repo}")
    
    def _validate_deployment(self):
        """Validate the deployment."""
        logger.info(f"\n{Fore.CYAN}[Step 5/5] Validating deployment...{Style.RESET_ALL}")
        
        validations = []
        
        # Check ONNX file
        if self.onnx_path.exists():
            size_mb = self.onnx_path.stat().st_size / (1024 * 1024)
            validations.append(["ONNX Model", f"{Fore.GREEN}✓{Style.RESET_ALL}", f"{size_mb:.2f} MB"])
        else:
            validations.append(["ONNX Model", f"{Fore.RED}✗{Style.RESET_ALL}", "Not found"])
        
        # Check TensorRT engine
        if self.engine_path.exists():
            size_mb = self.engine_path.stat().st_size / (1024 * 1024)
            validations.append(["TensorRT Engine", f"{Fore.GREEN}✓{Style.RESET_ALL}", f"{size_mb:.2f} MB"])
        else:
            validations.append(["TensorRT Engine", f"{Fore.RED}✗{Style.RESET_ALL}", "Not found"])
        
        # Check Triton setup
        if self.args.enable_triton:
            triton_model_path = self.triton_repo / self.model_name
            if triton_model_path.exists():
                validations.append(["Triton Repository", f"{Fore.GREEN}✓{Style.RESET_ALL}", str(triton_model_path)])
            else:
                validations.append(["Triton Repository", f"{Fore.RED}✗{Style.RESET_ALL}", "Not found"])
        
        print(f"\n{Fore.YELLOW}Validation Results:{Style.RESET_ALL}")
        print(tabulate(validations, headers=["Component", "Status", "Details"], tablefmt="grid"))
    
    def _print_summary(self):
        """Print deployment summary."""
        summary = [
            ["Model", self.args.model],
            ["ONNX Path", str(self.onnx_path)],
            ["TensorRT Engine", str(self.engine_path)],
        ]
        
        if self.args.enable_triton:
            summary.append(["Triton Repository", str(self.triton_repo)])
        
        if self.args.fp16:
            summary.append(["Precision", "FP16"])
        elif self.args.int8:
            summary.append(["Precision", "INT8"])
        else:
            summary.append(["Precision", "FP32"])
        
        print(f"\n{Fore.YELLOW}Deployment Summary:{Style.RESET_ALL}")
        print(tabulate(summary, tablefmt="grid"))
        
        if self.args.enable_triton:
            print(f"\n{Fore.CYAN}To start Triton Server:{Style.RESET_ALL}")
            print(f"  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\")
            print(f"    -v {self.triton_repo}:/models \\")
            print(f"    nvcr.io/nvidia/tritonserver:24.07-py3 \\")
            print(f"    tritonserver --model-repository=/models")
    
    def _get_model_type(self) -> str:
        """Determine model type from model name."""
        model_lower = self.args.model.lower()
        
        if 'flux' in model_lower:
            return 'flux'
        elif 'qwen' in model_lower and ('vl' in model_lower or 'vision' in model_lower):
            return 'qwen_vl'
        elif 'llava' in model_lower:
            return 'llava'
        elif 'whisper' in model_lower:
            return 'whisper'
        elif 'stable-diffusion' in model_lower or 'sd' in model_lower:
            return 'stable_diffusion'
        else:
            return 'generic'


def main():
    parser = argparse.ArgumentParser(
        description='TensorRT Multi-Modal Model Deployment Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy FLUX model with FP16
  %(prog)s --model black-forest-labs/FLUX.1-dev --fp16 --enable-triton
  
  # Deploy Whisper with specific revision
  %(prog)s --model openai/whisper-large-v3 --revision main --enable-triton
  
  # Deploy with custom shapes
  %(prog)s --model Qwen/Qwen-VL --min-shapes "input:1x3x224x224" \\
    --opt-shapes "input:4x3x224x224" --max-shapes "input:8x3x224x224"
        """
    )
    
    # Model arguments
    parser.add_argument('--model', required=True, help='HuggingFace model ID (e.g., black-forest-labs/FLUX.1-dev)')
    parser.add_argument('--revision', help='Model revision/branch (default: main)')
    parser.add_argument('--work-dir', default='./deployment_workspace', help='Working directory for deployment')
    
    # Pipeline control
    parser.add_argument('--skip-download', action='store_true', help='Skip model download')
    parser.add_argument('--skip-onnx', action='store_true', help='Skip ONNX export')
    parser.add_argument('--skip-trt', action='store_true', help='Skip TensorRT conversion')
    
    # TensorRT options
    parser.add_argument('--fp16', action='store_true', help='Enable FP16 precision')
    parser.add_argument('--int8', action='store_true', help='Enable INT8 precision')
    parser.add_argument('--calib-cache', help='Path to INT8 calibration cache')
    parser.add_argument('--workspace', default='4096', help='Max workspace size in MB (default: 4096)')
    
    # Dynamic shapes
    parser.add_argument('--min-shapes', help='Minimum input shapes (e.g., "input:1x3x224x224")')
    parser.add_argument('--opt-shapes', help='Optimal input shapes')
    parser.add_argument('--max-shapes', help='Maximum input shapes')
    parser.add_argument('--auto-profiles', action='store_true', help='Auto-detect and use optimal shape profiles')
    
    # Triton options
    parser.add_argument('--enable-triton', action='store_true', help='Setup Triton Inference Server')
    parser.add_argument('--max-batch-size', type=int, default=8, help='Max batch size for Triton (default: 8)')
    parser.add_argument('--instance-count', type=int, default=1, help='Number of model instances (default: 1)')
    
    # Validation
    parser.add_argument('--validate', action='store_true', help='Validate deployment after completion')
    
    # Misc
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    parser.add_argument('--config', help='Path to YAML config file')
    
    args = parser.parse_args()
    
    # Load config file if provided
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
            # Override args with config values
            for key, value in config.items():
                if not getattr(args, key, None):
                    setattr(args, key, value)
    
    # Create deployer and run
    deployer = MultiModalDeployer(args)
    deployer.run()


if __name__ == '__main__':
    main()
