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

import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import shutil
from .utils import Logger, create_directory_structure


class TritonConfigGenerator:
    """
    Generate Triton Inference Server model repository and configuration.
    """
    
    # TensorRT to Triton datatype mapping
    DTYPE_MAP = {
        "DataType.FLOAT": "TYPE_FP32",
        "DataType.HALF": "TYPE_FP16",
        "DataType.INT8": "TYPE_INT8",
        "DataType.INT32": "TYPE_INT32",
        "DataType.INT64": "TYPE_INT64",
        "DataType.BOOL": "TYPE_BOOL",
    }
    
    def __init__(self, logger: Optional[Logger] = None):
        """
        Initialize TritonConfigGenerator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or Logger()
    
    def create_model_repository(
        self,
        repo_path: str,
        model_name: str,
        engine_path: str,
        engine_info: Dict[str, Any],
        max_batch_size: int = 16,
        instance_count: int = 1,
        dynamic_batching: bool = True
    ) -> str:
        """
        Create Triton model repository structure.
        
        Args:
            repo_path: Path to model repository root
            model_name: Name of the model
            engine_path: Path to TensorRT engine file
            engine_info: Engine information dictionary
            max_batch_size: Maximum batch size
            instance_count: Number of model instances
            dynamic_batching: Whether to enable dynamic batching
            
        Returns:
            Path to model directory
        """
        self.logger.info(f"Creating Triton model repository for {model_name}")
        
        # Create directory structure
        model_dir = Path(repo_path) / model_name
        version_dir = model_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy engine file
        engine_dest = version_dir / "model.plan"
        shutil.copy2(engine_path, engine_dest)
        self.logger.info(f"Copied engine to {engine_dest}")
        
        # Generate config.pbtxt
        config_path = model_dir / "config.pbtxt"
        config_content = self._generate_config(
            model_name=model_name,
            engine_info=engine_info,
            max_batch_size=max_batch_size,
            instance_count=instance_count,
            dynamic_batching=dynamic_batching
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        self.logger.success(f"Model repository created at {model_dir}")
        return str(model_dir)
    
    def _generate_config(
        self,
        model_name: str,
        engine_info: Dict[str, Any],
        max_batch_size: int,
        instance_count: int,
        dynamic_batching: bool
    ) -> str:
        """
        Generate Triton config.pbtxt content.
        
        Args:
            model_name: Name of the model
            engine_info: Engine information dictionary
            max_batch_size: Maximum batch size
            instance_count: Number of model instances
            dynamic_batching: Whether to enable dynamic batching
            
        Returns:
            Config file content as string
        """
        config_lines = [
            f'name: "{model_name}"',
            'platform: "tensorrt_plan"',
            f'max_batch_size: {max_batch_size}',
            ''
        ]
        
        # Add input configurations
        for binding in engine_info.get('bindings', []):
            if 'INPUT' in binding.get('mode', ''):
                config_lines.extend(self._generate_input_config(binding))
        
        # Add output configurations
        for binding in engine_info.get('bindings', []):
            if 'OUTPUT' in binding.get('mode', ''):
                config_lines.extend(self._generate_output_config(binding))
        
        # Add instance group
        config_lines.extend([
            'instance_group [',
            '  {',
            '    count: ' + str(instance_count),
            '    kind: KIND_GPU',
            '  }',
            ']',
            ''
        ])
        
        # Add dynamic batching
        if dynamic_batching:
            config_lines.extend([
                'dynamic_batching {',
                '  preferred_batch_size: [ 1, 2, 4, 8 ]',
                '  max_queue_delay_microseconds: 100',
                '}',
                ''
            ])
        
        # Add optimization
        config_lines.extend([
            'optimization {',
            '  cuda {',
            '    graphs: true',
            '  }',
            '}',
            ''
        ])
        
        return '\n'.join(config_lines)
    
    def _generate_input_config(self, binding: Dict[str, Any]) -> List[str]:
        """Generate input configuration lines."""
        name = binding['name']
        shape = binding['shape']
        dtype = self._convert_dtype(binding['dtype'])
        
        # Remove batch dimension if present
        dims = [str(d) for d in shape[1:]] if len(shape) > 1 else [str(d) for d in shape]
        
        config = [
            'input [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {dtype}',
            f'    dims: [ {", ".join(dims)} ]',
            '  }',
            ']',
            ''
        ]
        
        return config
    
    def _generate_output_config(self, binding: Dict[str, Any]) -> List[str]:
        """Generate output configuration lines."""
        name = binding['name']
        shape = binding['shape']
        dtype = self._convert_dtype(binding['dtype'])
        
        # Remove batch dimension if present
        dims = [str(d) for d in shape[1:]] if len(shape) > 1 else [str(d) for d in shape]
        
        config = [
            'output [',
            '  {',
            f'    name: "{name}"',
            f'    data_type: {dtype}',
            f'    dims: [ {", ".join(dims)} ]',
            '  }',
            ']',
            ''
        ]
        
        return config
    
    def _convert_dtype(self, trt_dtype: str) -> str:
        """Convert TensorRT dtype to Triton dtype."""
        return self.DTYPE_MAP.get(trt_dtype, "TYPE_FP32")
    
    def create_ensemble_config(
        self,
        repo_path: str,
        ensemble_name: str,
        models: List[Dict[str, Any]]
    ) -> str:
        """
        Create ensemble model configuration for multi-model pipelines.
        
        Args:
            repo_path: Path to model repository root
            ensemble_name: Name of the ensemble
            models: List of model dictionaries with name and input/output mappings
            
        Returns:
            Path to ensemble directory
        """
        self.logger.info(f"Creating ensemble configuration: {ensemble_name}")
        
        ensemble_dir = Path(repo_path) / ensemble_name
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        
        config_lines = [
            f'name: "{ensemble_name}"',
            'platform: "ensemble"',
            'max_batch_size: 1',
            '',
            'input [',
        ]
        
        # Add ensemble inputs (from first model)
        if models:
            first_model = models[0]
            for inp in first_model.get('inputs', []):
                config_lines.extend([
                    '  {',
                    f'    name: "{inp["name"]}"',
                    f'    data_type: {inp["dtype"]}',
                    f'    dims: {inp["dims"]}',
                    '  }',
                ])
        
        config_lines.extend([
            ']',
            '',
            'output [',
        ])
        
        # Add ensemble outputs (from last model)
        if models:
            last_model = models[-1]
            for out in last_model.get('outputs', []):
                config_lines.extend([
                    '  {',
                    f'    name: "{out["name"]}"',
                    f'    data_type: {out["dtype"]}',
                    f'    dims: {out["dims"]}',
                    '  }',
                ])
        
        config_lines.extend([
            ']',
            '',
            'ensemble_scheduling {',
            '  step [',
        ])
        
        # Add ensemble steps
        for idx, model in enumerate(models):
            config_lines.extend([
                '    {',
                f'      model_name: "{model["name"]}"',
                '      model_version: -1',
                '      input_map {',
            ])
            
            for inp_map in model.get('input_map', []):
                config_lines.append(f'        key: "{inp_map["key"]}"')
                config_lines.append(f'        value: "{inp_map["value"]}"')
            
            config_lines.extend([
                '      }',
                '      output_map {',
            ])
            
            for out_map in model.get('output_map', []):
                config_lines.append(f'        key: "{out_map["key"]}"')
                config_lines.append(f'        value: "{out_map["value"]}"')
            
            config_lines.extend([
                '      }',
                '    }',
            ])
        
        config_lines.extend([
            '  ]',
            '}',
        ])
        
        config_path = ensemble_dir / "config.pbtxt"
        with open(config_path, 'w') as f:
            f.write('\n'.join(config_lines))
        
        self.logger.success(f"Ensemble configuration created at {ensemble_dir}")
        return str(ensemble_dir)
    
    def validate_repository(self, repo_path: str) -> bool:
        """
        Validate Triton model repository structure.
        
        Args:
            repo_path: Path to model repository
            
        Returns:
            True if repository is valid
        """
        self.logger.info(f"Validating model repository: {repo_path}")
        
        repo = Path(repo_path)
        if not repo.exists():
            self.logger.error(f"Repository path does not exist: {repo_path}")
            return False
        
        # Check for model directories
        model_dirs = [d for d in repo.iterdir() if d.is_dir()]
        if not model_dirs:
            self.logger.error("No model directories found in repository")
            return False
        
        valid = True
        for model_dir in model_dirs:
            model_name = model_dir.name
            
            # Check for config.pbtxt
            config_file = model_dir / "config.pbtxt"
            if not config_file.exists():
                self.logger.error(f"Missing config.pbtxt for model: {model_name}")
                valid = False
                continue
            
            # Check for version directories
            version_dirs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.isdigit()]
            if not version_dirs:
                self.logger.error(f"No version directories found for model: {model_name}")
                valid = False
                continue
            
            # Check for model files in version directories
            for version_dir in version_dirs:
                model_files = list(version_dir.glob("model.*"))
                if not model_files:
                    self.logger.error(
                        f"No model file found in {model_name}/version {version_dir.name}"
                    )
                    valid = False
        
        if valid:
            self.logger.success("Model repository validation passed")
        else:
            self.logger.error("Model repository validation failed")
        
        return valid
