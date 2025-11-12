#!/usr/bin/env python3
"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Triton Inference Server Configuration Generator
Automatically generates config.pbtxt for TensorRT models
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TritonConfigGenerator:
    """Generate Triton Inference Server configuration files."""
    
    def __init__(self, model_name: str, engine_path: Path, platform: str = "tensorrt_plan"):
        self.model_name = model_name
        self.engine_path = Path(engine_path)
        self.platform = platform
        self.inputs = []
        self.outputs = []
        
        # Inspect engine to get input/output information
        self._inspect_engine()
    
    def _inspect_engine(self):
        """Inspect TensorRT engine to extract input/output specifications."""
        try:
            cmd = ["polygraphy", "inspect", "model", str(self.engine_path)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                self._parse_polygraphy_output(result.stdout)
            else:
                logger.warning("Could not inspect engine, using default configuration")
                self._use_default_config()
                
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning(f"Engine inspection failed: {str(e)}, using default configuration")
            self._use_default_config()
    
    def _parse_polygraphy_output(self, output: str):
        """Parse polygraphy inspect output to extract tensor information."""
        lines = output.split('\n')
        
        in_inputs = False
        in_outputs = False
        
        for line in lines:
            line = line.strip()
            
            if 'Engine Input' in line:
                in_inputs = True
                in_outputs = False
                continue
            elif 'Engine Output' in line:
                in_inputs = False
                in_outputs = True
                continue
            
            # Parse tensor information
            if (in_inputs or in_outputs) and '[' in line and ']' in line:
                tensor_info = self._parse_tensor_line(line)
                if tensor_info:
                    if in_inputs:
                        self.inputs.append(tensor_info)
                    else:
                        self.outputs.append(tensor_info)
        
        logger.info(f"Detected {len(self.inputs)} inputs and {len(self.outputs)} outputs")
    
    def _parse_tensor_line(self, line: str) -> Optional[Dict]:
        """Parse a single tensor line from polygraphy output."""
        try:
            # Example: {input [dtype=float32, shape=(1, 3, 224, 224)]}
            if '{' in line and '}' in line:
                content = line[line.find('{')+1:line.find('}')]
                
                # Extract name
                name = content.split('[')[0].strip()
                
                # Extract dtype
                dtype_str = None
                if 'dtype=' in content:
                    dtype_str = content.split('dtype=')[1].split(',')[0].strip()
                
                # Extract shape
                shape = None
                if 'shape=' in content:
                    shape_str = content.split('shape=')[1].split(')')[0] + ')'
                    shape_str = shape_str.replace('(', '').replace(')', '')
                    shape = [int(s.strip()) if s.strip().isdigit() else -1 
                            for s in shape_str.split(',')]
                
                return {
                    'name': name,
                    'dtype': self._convert_dtype(dtype_str),
                    'shape': shape
                }
        except Exception as e:
            logger.debug(f"Failed to parse tensor line: {line}, error: {str(e)}")
        
        return None
    
    def _convert_dtype(self, dtype_str: str) -> str:
        """Convert numpy/torch dtype to Triton dtype."""
        dtype_map = {
            'float32': 'TYPE_FP32',
            'float16': 'TYPE_FP16',
            'int32': 'TYPE_INT32',
            'int64': 'TYPE_INT64',
            'int8': 'TYPE_INT8',
            'uint8': 'TYPE_UINT8',
            'bool': 'TYPE_BOOL'
        }
        return dtype_map.get(dtype_str, 'TYPE_FP32')
    
    def _use_default_config(self):
        """Use default input/output configuration."""
        self.inputs = [
            {'name': 'input', 'dtype': 'TYPE_FP32', 'shape': [1, 3, 224, 224]}
        ]
        self.outputs = [
            {'name': 'output', 'dtype': 'TYPE_FP32', 'shape': [1, 1000]}
        ]
    
    def generate_config(self, max_batch_size: int = 8, instance_count: int = 1) -> str:
        """Generate Triton config.pbtxt content."""
        
        config_lines = [
            f'name: "{self.model_name}"',
            f'platform: "{self.platform}"',
            f'max_batch_size: {max_batch_size}',
            ''
        ]
        
        # Add inputs
        for inp in self.inputs:
            config_lines.extend(self._format_tensor('input', inp))
        
        # Add outputs
        for out in self.outputs:
            config_lines.extend(self._format_tensor('output', out))
        
        # Add instance group
        config_lines.extend([
            'instance_group [',
            '  {',
            f'    count: {instance_count}',
            '    kind: KIND_GPU',
            '  }',
            ']',
            ''
        ])
        
        # Add dynamic batching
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
    
    def _format_tensor(self, tensor_type: str, tensor_info: Dict) -> List[str]:
        """Format tensor information for config.pbtxt."""
        lines = [
            f'{tensor_type} [',
            '  {',
            f'    name: "{tensor_info["name"]}"',
            f'    data_type: {tensor_info["dtype"]}',
        ]
        
        # Add dims (excluding batch dimension)
        if tensor_info['shape']:
            dims = tensor_info['shape'][1:]  # Skip batch dimension
            dims_str = ', '.join(str(d) for d in dims)
            lines.append(f'    dims: [ {dims_str} ]')
        
        lines.extend([
            '  }',
            ']'
        ])
        
        return lines
    
    def save_config(self, output_path: Path):
        """Save configuration to file."""
        config_content = self.generate_config()
        
        with open(output_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"Configuration saved to {output_path}")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Triton config.pbtxt')
    parser.add_argument('--model-name', required=True, help='Model name')
    parser.add_argument('--engine', required=True, help='Path to TensorRT engine')
    parser.add_argument('--output', required=True, help='Output config.pbtxt path')
    parser.add_argument('--max-batch-size', type=int, default=8, help='Max batch size')
    parser.add_argument('--instance-count', type=int, default=1, help='Instance count')
    
    args = parser.parse_args()
    
    generator = TritonConfigGenerator(args.model_name, args.engine)
    config = generator.generate_config(args.max_batch_size, args.instance_count)
    
    with open(args.output, 'w') as f:
        f.write(config)
    
    print(f"Configuration saved to {args.output}")


if __name__ == '__main__':
    main()
