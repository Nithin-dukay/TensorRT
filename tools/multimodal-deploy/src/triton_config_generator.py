#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Triton Config Generator

Generates Triton Inference Server model repository and configuration files.
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, Optional, Any, List

logger = logging.getLogger(__name__)


class TritonConfigGenerator:
    """Generates Triton Inference Server configurations."""
    
    # Data type mappings
    DTYPE_MAP = {
        'float32': 'TYPE_FP32',
        'float16': 'TYPE_FP16',
        'int64': 'TYPE_INT64',
        'int32': 'TYPE_INT32',
        'int8': 'TYPE_INT8',
        'bool': 'TYPE_BOOL',
        'string': 'TYPE_STRING'
    }
    
    def __init__(self, model_repository: str, verbose: bool = False):
        """
        Initialize the Triton config generator.
        
        Args:
            model_repository: Path to Triton model repository
            verbose: Enable verbose logging
        """
        self.model_repository = Path(model_repository)
        self.model_repository.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
    
    def create_model_repository(
        self,
        model_name: str,
        engine_path: str,
        model_config: Dict[str, Any],
        version: str = '1'
    ) -> str:
        """
        Create Triton model repository structure.
        
        Args:
            model_name: Name of the model in Triton
            engine_path: Path to TensorRT engine
            model_config: Model configuration dictionary
            version: Model version
        
        Returns:
            Path to the model directory
        """
        logger.info(f"Creating Triton model repository for '{model_name}'...")
        
        # Create model directory structure
        model_dir = self.model_repository / model_name
        version_dir = model_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy TensorRT engine to version directory
        engine_dest = version_dir / "model.plan"
        shutil.copy2(engine_path, engine_dest)
        logger.info(f"Copied engine to {engine_dest}")
        
        # Generate config.pbtxt
        config_path = model_dir / "config.pbtxt"
        self._generate_config_file(config_path, model_name, model_config)
        logger.info(f"Generated config at {config_path}")
        
        logger.info(f"✓ Model repository created at {model_dir}")
        return str(model_dir)
    
    def _generate_config_file(
        self,
        config_path: Path,
        model_name: str,
        model_config: Dict[str, Any]
    ):
        """Generate Triton config.pbtxt file."""
        
        # Extract configuration
        inputs = model_config.get('inputs', [])
        outputs = model_config.get('outputs', [])
        max_batch_size = model_config.get('max_batch_size', 0)
        dynamic_batching = model_config.get('dynamic_batching', True)
        max_queue_delay = model_config.get('max_queue_delay', 100)
        instance_group = model_config.get('instance_group', [{'count': 1, 'kind': 'KIND_GPU'}])
        
        # Start building config
        config_lines = [
            f'name: "{model_name}"',
            'platform: "tensorrt_plan"',
            f'max_batch_size: {max_batch_size}',
            ''
        ]
        
        # Add input specifications
        for inp in inputs:
            config_lines.extend(self._format_input_spec(inp))
            config_lines.append('')
        
        # Add output specifications
        for out in outputs:
            config_lines.extend(self._format_output_spec(out))
            config_lines.append('')
        
        # Add instance group
        config_lines.append('instance_group [')
        for group in instance_group:
            config_lines.append('  {')
            config_lines.append(f'    count: {group.get("count", 1)}')
            config_lines.append(f'    kind: {group.get("kind", "KIND_GPU")}')
            if 'gpus' in group:
                gpus_str = ', '.join(map(str, group['gpus']))
                config_lines.append(f'    gpus: [{gpus_str}]')
            config_lines.append('  }')
        config_lines.append(']')
        config_lines.append('')
        
        # Add dynamic batching if enabled
        if dynamic_batching and max_batch_size > 0:
            config_lines.extend([
                'dynamic_batching {',
                f'  max_queue_delay_microseconds: {max_queue_delay}',
                '}'
            ])
        
        # Write config file
        with open(config_path, 'w') as f:
            f.write('\n'.join(config_lines))
        
        logger.debug(f"Generated config:\n{chr(10).join(config_lines)}")
    
    def _format_input_spec(self, input_spec: Dict[str, Any]) -> List[str]:
        """Format input specification for config.pbtxt."""
        name = input_spec.get('name', 'input')
        dtype = input_spec.get('dtype', 'float32')
        shape = input_spec.get('shape', [])
        
        # Convert dtype to Triton format
        triton_dtype = self.DTYPE_MAP.get(dtype, 'TYPE_FP32')
        
        # Format shape (exclude batch dimension if max_batch_size > 0)
        dims_str = ', '.join(map(str, shape[1:] if len(shape) > 1 else shape))
        
        lines = [
            'input [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {triton_dtype}',
            f'    dims: [{dims_str}]'
        ]
        
        # Add reshape if needed
        if input_spec.get('reshape'):
            reshape = input_spec['reshape']
            reshape_str = ', '.join(map(str, reshape))
            lines.append(f'    reshape: {{ shape: [{reshape_str}] }}')
        
        lines.extend([
            '  }',
            ']'
        ])
        
        return lines
    
    def _format_output_spec(self, output_spec: Dict[str, Any]) -> List[str]:
        """Format output specification for config.pbtxt."""
        name = output_spec.get('name', 'output')
        dtype = output_spec.get('dtype', 'float32')
        shape = output_spec.get('shape', [])
        
        # Convert dtype to Triton format
        triton_dtype = self.DTYPE_MAP.get(dtype, 'TYPE_FP32')
        
        # Format shape (exclude batch dimension if max_batch_size > 0)
        dims_str = ', '.join(map(str, shape[1:] if len(shape) > 1 else shape))
        
        lines = [
            'output [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {triton_dtype}',
            f'    dims: [{dims_str}]'
        ]
        
        # Add reshape if needed
        if output_spec.get('reshape'):
            reshape = output_spec['reshape']
            reshape_str = ', '.join(map(str, reshape))
            lines.append(f'    reshape: {{ shape: [{reshape_str}] }}')
        
        lines.extend([
            '  }',
            ']'
        ])
        
        return lines
    
    def generate_ensemble_config(
        self,
        ensemble_name: str,
        models: List[Dict[str, Any]]
    ) -> str:
        """
        Generate ensemble model configuration for multi-model pipelines.
        
        Args:
            ensemble_name: Name of the ensemble
            models: List of model configurations in the ensemble
        
        Returns:
            Path to the ensemble model directory
        """
        logger.info(f"Creating ensemble configuration for '{ensemble_name}'...")
        
        ensemble_dir = self.model_repository / ensemble_name
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        
        config_path = ensemble_dir / "config.pbtxt"
        
        # Build ensemble config
        config_lines = [
            f'name: "{ensemble_name}"',
            'platform: "ensemble"',
            'max_batch_size: 1',
            '',
            'input ['
        ]
        
        # Add ensemble inputs (from first model)
        if models:
            first_model = models[0]
            for inp in first_model.get('inputs', []):
                config_lines.extend([
                    '  {',
                    f'    name: "{inp["name"]}"',
                    f'    data_type: {self.DTYPE_MAP.get(inp.get("dtype", "float32"), "TYPE_FP32")}',
                    f'    dims: [{", ".join(map(str, inp["shape"]))}]',
                    '  }'
                ])
        
        config_lines.extend([
            ']',
            '',
            'output ['
        ])
        
        # Add ensemble outputs (from last model)
        if models:
            last_model = models[-1]
            for out in last_model.get('outputs', []):
                config_lines.extend([
                    '  {',
                    f'    name: "{out["name"]}"',
                    f'    data_type: {self.DTYPE_MAP.get(out.get("dtype", "float32"), "TYPE_FP32")}',
                    f'    dims: [{", ".join(map(str, out["shape"]))}]',
                    '  }'
                ])
        
        config_lines.extend([
            ']',
            '',
            'ensemble_scheduling {',
            '  step ['
        ])
        
        # Add ensemble steps
        for i, model in enumerate(models):
            model_name = model.get('name', f'model_{i}')
            config_lines.extend([
                '    {',
                f'      model_name: "{model_name}"',
                f'      model_version: -1',
                '      input_map {',
            ])
            
            for inp in model.get('inputs', []):
                config_lines.append(f'        key: "{inp["name"]}"')
                config_lines.append(f'        value: "{inp["name"]}"')
            
            config_lines.extend([
                '      }',
                '      output_map {',
            ])
            
            for out in model.get('outputs', []):
                config_lines.append(f'        key: "{out["name"]}"')
                config_lines.append(f'        value: "{out["name"]}"')
            
            config_lines.extend([
                '      }',
                '    }'
            ])
        
        config_lines.extend([
            '  ]',
            '}'
        ])
        
        # Write config
        with open(config_path, 'w') as f:
            f.write('\n'.join(config_lines))
        
        logger.info(f"✓ Ensemble config created at {config_path}")
        return str(ensemble_dir)
    
    def validate_repository(self) -> bool:
        """
        Validate the model repository structure.
        
        Returns:
            True if valid, False otherwise
        """
        logger.info(f"Validating model repository: {self.model_repository}")
        
        if not self.model_repository.exists():
            logger.error("Model repository does not exist")
            return False
        
        # Check for model directories
        model_dirs = [d for d in self.model_repository.iterdir() if d.is_dir()]
        
        if not model_dirs:
            logger.error("No models found in repository")
            return False
        
        valid = True
        for model_dir in model_dirs:
            model_name = model_dir.name
            
            # Check for config.pbtxt
            config_file = model_dir / "config.pbtxt"
            if not config_file.exists():
                logger.error(f"Missing config.pbtxt for model '{model_name}'")
                valid = False
                continue
            
            # Check for version directories
            version_dirs = [d for d in model_dir.iterdir() 
                          if d.is_dir() and d.name.isdigit()]
            
            if not version_dirs:
                logger.error(f"No version directories found for model '{model_name}'")
                valid = False
                continue
            
            # Check for model files in version directories
            for version_dir in version_dirs:
                model_files = list(version_dir.glob("model.*"))
                if not model_files:
                    logger.error(f"No model file found in {version_dir}")
                    valid = False
        
        if valid:
            logger.info("✓ Model repository is valid")
        else:
            logger.error("✗ Model repository validation failed")
        
        return valid
