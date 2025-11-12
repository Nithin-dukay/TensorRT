#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Deployment Orchestrator

Orchestrates the end-to-end deployment workflow:
Model → ONNX → TensorRT → Triton Server
"""

import logging
import os
import subprocess
import yaml
from pathlib import Path
from typing import Dict, Optional, Any

from model_profiles import ModelProfileManager
from onnx_exporter import ONNXExporter
from trt_converter import TensorRTConverter
from triton_config_generator import TritonConfigGenerator

logger = logging.getLogger(__name__)


class DeploymentOrchestrator:
    """Orchestrates the complete deployment workflow."""
    
    def __init__(
        self,
        model_id: str,
        output_dir: str,
        config_file: Optional[str] = None,
        verbose: bool = False
    ):
        """
        Initialize the deployment orchestrator.
        
        Args:
            model_id: Model identifier (HuggingFace repo or local path)
            output_dir: Output directory for all generated files
            config_file: Optional YAML configuration file
            verbose: Enable verbose logging
        """
        self.model_id = model_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        
        # Load configuration
        self.config = self._load_config(config_file) if config_file else {}
        
        # Initialize components
        self.profile_manager = ModelProfileManager()
        self.onnx_exporter = ONNXExporter(str(self.output_dir / "onnx"), verbose)
        self.trt_converter = TensorRTConverter(str(self.output_dir / "trt"), verbose)
        
        # Deployment options (set via set_options)
        self.options = {}
    
    def _load_config(self, config_file: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Failed to load config file: {e}")
            return {}
    
    def set_options(self, **kwargs):
        """Set deployment options."""
        self.options.update(kwargs)
    
    def deploy(
        self,
        auto_deploy: bool = False,
        validate: bool = True,
        benchmark: bool = False
    ) -> Dict[str, Any]:
        """
        Execute the complete deployment workflow.
        
        Args:
            auto_deploy: Automatically start Triton Server after deployment
            validate: Validate the deployment
            benchmark: Run performance benchmarks
        
        Returns:
            Dictionary with deployment results
        """
        result = {
            'success': False,
            'model_id': self.model_id,
            'output_dir': str(self.output_dir)
        }
        
        try:
            # Step 1: Detect model profile
            logger.info("\n" + "="*80)
            logger.info("Step 1: Detecting Model Profile")
            logger.info("="*80)
            
            profile_name = self.options.get('model_type')
            if profile_name == 'auto':
                profile_name = None
            
            model_config = self.profile_manager.get_model_config(
                self.model_id,
                profile_name
            )
            
            # Merge with user options
            model_config = self._merge_config(model_config)
            
            logger.info(f"Model type: {model_config.get('model_type', 'unknown')}")
            logger.info(f"Framework: {model_config.get('framework', 'unknown')}")
            
            # Step 2: Export to ONNX (if needed)
            logger.info("\n" + "="*80)
            logger.info("Step 2: Exporting Model to ONNX")
            logger.info("="*80)
            
            onnx_path = self._export_to_onnx(model_config)
            result['onnx_path'] = onnx_path
            
            if self.options.get('save_onnx'):
                logger.info(f"ONNX model saved at: {onnx_path}")
            
            # Step 3: Convert to TensorRT
            logger.info("\n" + "="*80)
            logger.info("Step 3: Converting to TensorRT Engine")
            logger.info("="*80)
            
            engine_path = self._convert_to_trt(onnx_path, model_config)
            result['engine_path'] = engine_path
            
            # Step 4: Setup Triton (if enabled)
            if self.options.get('enable_triton'):
                logger.info("\n" + "="*80)
                logger.info("Step 4: Setting up Triton Inference Server")
                logger.info("="*80)
                
                triton_info = self._setup_triton(engine_path, model_config)
                result.update(triton_info)
            
            # Step 5: Validation
            if validate:
                logger.info("\n" + "="*80)
                logger.info("Step 5: Validating Deployment")
                logger.info("="*80)
                
                validation_result = self._validate_deployment(result)
                result['validation'] = validation_result
            
            # Step 6: Benchmarking
            if benchmark:
                logger.info("\n" + "="*80)
                logger.info("Step 6: Running Performance Benchmarks")
                logger.info("="*80)
                
                benchmark_result = self._run_benchmark(engine_path)
                result['benchmark'] = benchmark_result
            
            # Step 7: Auto-deploy
            if auto_deploy and self.options.get('enable_triton'):
                logger.info("\n" + "="*80)
                logger.info("Step 7: Starting Triton Server")
                logger.info("="*80)
                
                self._start_triton_server(result.get('model_repository'))
            
            result['success'] = True
            return result
        
        except Exception as e:
            logger.error(f"Deployment failed: {e}", exc_info=self.verbose)
            result['error'] = str(e)
            return result
    
    def _merge_config(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        """Merge model config with user options."""
        config = model_config.copy()
        
        # Update optimization settings
        if 'optimization' in config:
            opt = config['optimization']
            opt['precision'] = self.options.get('precision', opt.get('precision', 'fp16'))
            opt['workspace_size'] = self.options.get('workspace_size', opt.get('workspace_size', 4096))
            opt['max_batch_size'] = self.options.get('max_batch_size', opt.get('max_batch_size', 8))
        
        # Update input/output specs if provided
        if self.options.get('input_shapes'):
            # Parse input shapes from string format
            config['inputs'] = self._parse_input_shapes(self.options['input_shapes'])
        
        if self.options.get('output_names'):
            # Parse output names from string format
            config['outputs'] = self._parse_output_names(self.options['output_names'])
        
        return config
    
    def _parse_input_shapes(self, input_shapes_str: str) -> list:
        """Parse input shapes from string format."""
        inputs = []
        for spec in input_shapes_str.split(','):
            if ':' in spec:
                name, shape_str = spec.split(':', 1)
                shape = [int(d) for d in shape_str.split(',')]
                inputs.append({
                    'name': name.strip(),
                    'shape': shape,
                    'dtype': 'float32'
                })
        return inputs
    
    def _parse_output_names(self, output_names_str: str) -> list:
        """Parse output names from string format."""
        outputs = []
        for name in output_names_str.split(','):
            outputs.append({
                'name': name.strip(),
                'shape': [-1],  # Dynamic
                'dtype': 'float32'
            })
        return outputs
    
    def _export_to_onnx(self, model_config: Dict[str, Any]) -> str:
        """Export model to ONNX format."""
        # Check if ONNX file already exists
        onnx_path = self.output_dir / "onnx" / "model.onnx"
        
        if onnx_path.exists():
            logger.info(f"Using existing ONNX model: {onnx_path}")
            return str(onnx_path)
        
        # Export from HuggingFace
        revision = self.options.get('revision')
        onnx_path = self.onnx_exporter.export_from_huggingface(
            self.model_id,
            model_config,
            revision
        )
        
        # Validate ONNX
        if self.onnx_exporter.validate_onnx(onnx_path):
            logger.info("✓ ONNX model validated successfully")
        else:
            logger.warning("⚠ ONNX validation failed, but continuing...")
        
        return onnx_path
    
    def _convert_to_trt(self, onnx_path: str, model_config: Dict[str, Any]) -> str:
        """Convert ONNX model to TensorRT engine."""
        opt_config = model_config.get('optimization', {})
        
        engine_path = self.output_dir / "trt" / "model.plan"
        
        # Prepare conversion parameters
        precision = opt_config.get('precision', 'fp16')
        workspace_size = opt_config.get('workspace_size', 4096)
        batch_size = self.options.get('batch_size', 1)
        max_batch_size = opt_config.get('max_batch_size')
        
        # Convert
        engine_path = self.trt_converter.convert_onnx_to_trt(
            onnx_path=onnx_path,
            engine_path=str(engine_path),
            precision=precision,
            workspace_size=workspace_size,
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            use_cuda_graph=True
        )
        
        # Inspect engine
        self.trt_converter.inspect_engine(engine_path)
        
        return engine_path
    
    def _setup_triton(self, engine_path: str, model_config: Dict[str, Any]) -> Dict[str, Any]:
        """Setup Triton Inference Server model repository."""
        model_repository = self.options.get('model_repository')
        if model_repository is None:
            model_repository = self.output_dir / "model_repository"
        
        model_name = self.options.get('triton_model_name')
        if model_name is None:
            # Derive model name from model_id
            model_name = self.model_id.split('/')[-1].replace('.', '_')
        
        version = self.options.get('triton_version', '1')
        
        # Create Triton config generator
        triton_gen = TritonConfigGenerator(str(model_repository), self.verbose)
        
        # Prepare Triton model config
        triton_config = {
            'inputs': model_config.get('inputs', []),
            'outputs': model_config.get('outputs', []),
            'max_batch_size': model_config.get('optimization', {}).get('max_batch_size', 0),
            'dynamic_batching': True,
            'max_queue_delay': self.options.get('max_queue_delay', 100),
            'instance_group': [{'count': 1, 'kind': 'KIND_GPU'}]
        }
        
        # Create model repository
        model_dir = triton_gen.create_model_repository(
            model_name,
            engine_path,
            triton_config,
            version
        )
        
        # Validate repository
        if triton_gen.validate_repository():
            logger.info("✓ Triton model repository validated")
        
        return {
            'model_repository': str(model_repository),
            'model_name': model_name,
            'model_version': version
        }
    
    def _validate_deployment(self, result: Dict[str, Any]) -> Dict[str, bool]:
        """Validate the deployment."""
        validation = {
            'onnx_exists': False,
            'engine_exists': False,
            'triton_config_valid': False
        }
        
        # Check ONNX
        if 'onnx_path' in result:
            validation['onnx_exists'] = Path(result['onnx_path']).exists()
        
        # Check TensorRT engine
        if 'engine_path' in result:
            validation['engine_exists'] = Path(result['engine_path']).exists()
        
        # Check Triton config
        if 'model_repository' in result:
            model_repo = Path(result['model_repository'])
            model_name = result.get('model_name', '')
            config_path = model_repo / model_name / "config.pbtxt"
            validation['triton_config_valid'] = config_path.exists()
        
        # Log validation results
        for key, value in validation.items():
            status = "✓" if value else "✗"
            logger.info(f"{status} {key}: {value}")
        
        return validation
    
    def _run_benchmark(self, engine_path: str) -> Dict[str, float]:
        """Run performance benchmarks."""
        return self.trt_converter.benchmark_engine(engine_path)
    
    def _start_triton_server(self, model_repository: str):
        """Start Triton Inference Server."""
        if self.options.get('docker'):
            self._start_triton_docker(model_repository)
        else:
            self._start_triton_native(model_repository)
    
    def _start_triton_docker(self, model_repository: str):
        """Start Triton Server using Docker."""
        docker_image = self.options.get('docker_image', 'nvcr.io/nvidia/tritonserver:24.07-py3')
        gpus = self.options.get('gpus', 'all')
        
        cmd = [
            "docker", "run", "--rm",
            f"--gpus={gpus}",
            "-p", "8000:8000",
            "-p", "8001:8001",
            "-p", "8002:8002",
            "-v", f"{model_repository}:/models",
            docker_image,
            "tritonserver",
            "--model-repository=/models"
        ]
        
        logger.info(f"Starting Triton Server with Docker...")
        logger.info(f"Command: {' '.join(cmd)}")
        
        try:
            subprocess.Popen(cmd)
            logger.info("✓ Triton Server started in background")
            logger.info("  HTTP: http://localhost:8000")
            logger.info("  gRPC: localhost:8001")
            logger.info("  Metrics: http://localhost:8002")
        except Exception as e:
            logger.error(f"Failed to start Triton Server: {e}")
    
    def _start_triton_native(self, model_repository: str):
        """Start Triton Server natively."""
        cmd = [
            "tritonserver",
            f"--model-repository={model_repository}"
        ]
        
        logger.info(f"Starting Triton Server...")
        logger.info(f"Command: {' '.join(cmd)}")
        
        try:
            subprocess.Popen(cmd)
            logger.info("✓ Triton Server started in background")
        except Exception as e:
            logger.error(f"Failed to start Triton Server: {e}")
