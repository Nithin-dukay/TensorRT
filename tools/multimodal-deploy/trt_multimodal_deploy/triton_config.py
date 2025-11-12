#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Triton Configuration Generator Module

Generates Triton Inference Server model repository and configuration files
with support for multi-input/multi-output models and dynamic batching.
"""

import os
import logging
import shutil
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class TritonConfigGenerator:
    """Generates Triton Inference Server configurations."""
    
    DTYPE_MAP = {
        1: 'TYPE_FP32',    # ONNX FLOAT
        2: 'TYPE_UINT8',   # ONNX UINT8
        3: 'TYPE_INT8',    # ONNX INT8
        6: 'TYPE_INT32',   # ONNX INT32
        7: 'TYPE_INT64',   # ONNX INT64
        10: 'TYPE_FP16',   # ONNX FLOAT16
        11: 'TYPE_STRING', # ONNX STRING
    }
    
    def __init__(self, model_repository: str = './model_repository'):
        """
        Initialize Triton Config Generator.
        
        Args:
            model_repository: Path to Triton model repository
        """
        self.model_repository = Path(model_repository)
        self.model_repository.mkdir(parents=True, exist_ok=True)
        
    def create_model_repository(
        self,
        model_name: str,
        engine_path: str,
        model_metadata: Dict[str, Any],
        version: int = 1,
        max_batch_size: int = 8,
        instance_group: Optional[List[Dict]] = None,
        dynamic_batching: bool = True,
        **kwargs
    ) -> str:
        """
        Create Triton model repository structure.
        
        Args:
            model_name: Name of the model in Triton
            engine_path: Path to TensorRT engine file
            model_metadata: Metadata about model inputs/outputs
            version: Model version number
            max_batch_size: Maximum batch size
            instance_group: Instance group configuration
            dynamic_batching: Enable dynamic batching
            **kwargs: Additional configuration options
            
        Returns:
            Path to model repository
        """
        logger.info(f"Creating Triton model repository for {model_name}...")
        
        # Create model directory structure
        model_dir = self.model_repository / model_name
        version_dir = model_dir / str(version)
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy engine file
        engine_dest = version_dir / 'model.plan'
        shutil.copy(engine_path, engine_dest)
        logger.info(f"Copied engine to {engine_dest}")
        
        # Generate config.pbtxt
        config_path = model_dir / 'config.pbtxt'
        config_content = self._generate_config(
            model_name,
            model_metadata,
            max_batch_size,
            instance_group,
            dynamic_batching,
            **kwargs
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"Generated config at {config_path}")
        logger.info(f"Model repository created at {model_dir}")
        
        return str(model_dir)
    
    def _generate_config(
        self,
        model_name: str,
        model_metadata: Dict[str, Any],
        max_batch_size: int,
        instance_group: Optional[List[Dict]],
        dynamic_batching: bool,
        **kwargs
    ) -> str:
        """Generate Triton config.pbtxt content."""
        
        config_lines = [
            f'name: "{model_name}"',
            'platform: "tensorrt_plan"',
            f'max_batch_size: {max_batch_size}',
            '',
        ]
        
        # Add input configurations
        inputs = model_metadata.get('inputs', {})
        for input_name, input_info in inputs.items():
            config_lines.extend(self._generate_input_config(input_name, input_info))
        
        # Add output configurations
        outputs = model_metadata.get('outputs', {})
        for output_name, output_info in outputs.items():
            config_lines.extend(self._generate_output_config(output_name, output_info))
        
        # Add instance group configuration
        if instance_group:
            config_lines.append('instance_group [')
            for group in instance_group:
                config_lines.append('  {')
                config_lines.append(f'    count: {group.get("count", 1)}')
                config_lines.append(f'    kind: {group.get("kind", "KIND_GPU")}')
                if 'gpus' in group:
                    config_lines.append(f'    gpus: [{", ".join(map(str, group["gpus"]))}]')
                config_lines.append('  }')
            config_lines.append(']')
        else:
            # Default instance group
            config_lines.extend([
                'instance_group [',
                '  {',
                '    count: 1',
                '    kind: KIND_GPU',
                '  }',
                ']',
            ])
        
        config_lines.append('')
        
        # Add dynamic batching configuration
        if dynamic_batching:
            preferred_batch_sizes = kwargs.get('preferred_batch_sizes', [1, 2, 4, 8])
            max_queue_delay_microseconds = kwargs.get('max_queue_delay_microseconds', 100)
            
            config_lines.extend([
                'dynamic_batching {',
                f'  preferred_batch_size: [{", ".join(map(str, preferred_batch_sizes))}]',
                f'  max_queue_delay_microseconds: {max_queue_delay_microseconds}',
                '}',
                '',
            ])
        
        # Add optimization configuration
        config_lines.extend([
            'optimization {',
            '  cuda {',
            '    graphs: true',
            '  }',
            '}',
            '',
        ])
        
        # Add model warmup if specified
        if kwargs.get('enable_warmup', True):
            config_lines.extend(self._generate_warmup_config(inputs, max_batch_size))
        
        return '\n'.join(config_lines)
    
    def _generate_input_config(self, name: str, info: Dict) -> List[str]:
        """Generate input configuration."""
        shape = info.get('shape', [])
        dtype = info.get('dtype', 1)
        
        # Remove batch dimension if present (-1 or dynamic)
        shape_str = ', '.join(str(d) for d in shape if d != -1)
        if not shape_str:
            shape_str = '-1'  # Dynamic shape
        
        dtype_str = self.DTYPE_MAP.get(dtype, 'TYPE_FP32')
        
        return [
            'input [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {dtype_str}',
            f'    dims: [{shape_str}]',
            '  }',
            ']',
            '',
        ]
    
    def _generate_output_config(self, name: str, info: Dict) -> List[str]:
        """Generate output configuration."""
        shape = info.get('shape', [])
        dtype = info.get('dtype', 1)
        
        # Remove batch dimension if present
        shape_str = ', '.join(str(d) for d in shape if d != -1)
        if not shape_str:
            shape_str = '-1'
        
        dtype_str = self.DTYPE_MAP.get(dtype, 'TYPE_FP32')
        
        return [
            'output [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {dtype_str}',
            f'    dims: [{shape_str}]',
            '  }',
            ']',
            '',
        ]
    
    def _generate_warmup_config(self, inputs: Dict, batch_size: int) -> List[str]:
        """Generate model warmup configuration."""
        config = [
            'model_warmup [',
            '  {',
            '    name: "warmup_batch_1"',
            '    batch_size: 1',
            '    inputs {',
        ]
        
        for input_name, input_info in inputs.items():
            shape = input_info.get('shape', [])
            # Create zero tensor for warmup
            shape_str = ', '.join(str(d if d > 0 else 1) for d in shape if d != -1)
            
            config.extend([
                f'      key: "{input_name}"',
                '      value: {',
                f'        dims: [{shape_str}]',
                '        zero_data: true',
                '      }',
            ])
        
        config.extend([
            '    }',
            '  }',
            ']',
            '',
        ])
        
        return config
    
    def generate_ensemble_config(
        self,
        ensemble_name: str,
        models: List[Dict[str, Any]],
        **kwargs
    ) -> str:
        """
        Generate ensemble model configuration for multi-model pipelines.
        
        Args:
            ensemble_name: Name of the ensemble
            models: List of model configurations in the pipeline
            **kwargs: Additional options
            
        Returns:
            Path to ensemble model directory
        """
        logger.info(f"Creating ensemble configuration for {ensemble_name}...")
        
        ensemble_dir = self.model_repository / ensemble_name
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        
        config_lines = [
            f'name: "{ensemble_name}"',
            'platform: "ensemble"',
            'max_batch_size: 8',
            '',
            'input [',
        ]
        
        # Add ensemble inputs (from first model)
        first_model = models[0]
        for input_spec in first_model.get('inputs', []):
            config_lines.extend([
                '  {',
                f'    name: "{input_spec["name"]}"',
                f'    data_type: {input_spec["data_type"]}',
                f'    dims: {input_spec["dims"]}',
                '  }',
            ])
        
        config_lines.extend([
            ']',
            '',
            'output [',
        ])
        
        # Add ensemble outputs (from last model)
        last_model = models[-1]
        for output_spec in last_model.get('outputs', []):
            config_lines.extend([
                '  {',
                f'    name: "{output_spec["name"]}"',
                f'    data_type: {output_spec["data_type"]}',
                f'    dims: {output_spec["dims"]}',
                '  }',
            ])
        
        config_lines.extend([
            ']',
            '',
            'ensemble_scheduling {',
            '  step [',
        ])
        
        # Add pipeline steps
        for i, model in enumerate(models):
            config_lines.extend([
                '    {',
                f'      model_name: "{model["name"]}"',
                f'      model_version: {model.get("version", -1)}',
                '      input_map {',
            ])
            
            for input_map in model.get('input_map', []):
                config_lines.append(f'        key: "{input_map["key"]}"')
                config_lines.append(f'        value: "{input_map["value"]}"')
            
            config_lines.extend([
                '      }',
                '      output_map {',
            ])
            
            for output_map in model.get('output_map', []):
                config_lines.append(f'        key: "{output_map["key"]}"')
                config_lines.append(f'        value: "{output_map["value"]}"')
            
            config_lines.extend([
                '      }',
                '    }',
            ])
        
        config_lines.extend([
            '  ]',
            '}',
        ])
        
        config_path = ensemble_dir / 'config.pbtxt'
        with open(config_path, 'w') as f:
            f.write('\n'.join(config_lines))
        
        logger.info(f"Ensemble configuration created at {config_path}")
        return str(ensemble_dir)
