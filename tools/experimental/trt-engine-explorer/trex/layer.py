#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
TensorRT Engine Exploration API - Layer
"""


from .activations import *
from typing import Dict, List
import numpy as np


class Layer:
    def __init__(self, raw_dict: Dict):
        self.raw_dict = raw_dict
        self.name = raw_dict['Name']
        try:
            self.type = raw_dict['ParameterType']
        except KeyError:
            self.type = raw_dict['LayerType']
        try:
            self.metadata = raw_dict['Metadata']
        except KeyError:
            self.metadata = None
        self.subtype = raw_dict['LayerType']
        self.inputs = [Activation(tensor) for tensor in raw_dict['Inputs']]
        self.outputs = [Activation(tensor) for tensor in raw_dict['Outputs']]
        self.outputs_size_bytes = np.sum([i.size_bytes for i in self.outputs])
        if self.inputs:
            self.precision = self.inputs[0].precision
            self.inputs_size_bytes = np.sum([i.size_bytes for i in self.inputs])
        else:
            self.inputs_size_bytes = 0
            self.precision = None

        self.total_io_size_bytes = self.inputs_size_bytes + self.outputs_size_bytes
        self._parse_weights()
        self.total_footprint_bytes = self.total_io_size_bytes + self.weights_size

    def _parse_constant(const):
        cnt = const['Count']
        data_type = const['Type']
        try:
            data_size = dict(
                {"Int8": 1, "Half": 2, "Float": 4, "Int32": 4})[data_type]
        except KeyError:
            # Backward compatbility.
            data_size = dict(
                {"Int8": 1, "FP16": 2, "FP32": 4, "Int32": 4})[data_type]
        return cnt, data_type, cnt * data_size

    def _parse_weights(self):
        try:
            self.weights_cnt, self.weights_type, self.weights_size = \
                Layer._parse_constant(self.raw_dict['Weights'])
        except KeyError:
            self.weights_cnt = 0
            self.weights_type = None
            self.weights_size = 0
        try:
            self.bias_cnt, self.bias_type, self.bias_size = \
                Layer._parse_constant(self.raw_dict['Bias'])
        except KeyError:
            self.bias_cnt = 0
            self.bias_type = None
            self.bias_size = 0

    def _detect_attention_fusion(self):
        """Detect attention fusion type from TacticName and layer metadata.
        
        Returns:
            str: Description of attention fusion type, or None if not detected
        """
        tactic_name = self.raw_dict.get('TacticName', '').lower()
        layer_type = self.raw_dict.get('LayerType', '').lower()
        
        # Check for FlashAttention patterns
        if 'flash' in tactic_name or 'flash_attention' in tactic_name:
            return "FlashAttention"
        
        # Check for fused multi-head attention patterns
        if any(pattern in tactic_name for pattern in ['fmha', 'fused_multihead', 'multihead_attention']):
            return "Fused Multi-Head Attention"
        
        # Check for attention-related patterns
        if any(pattern in tactic_name for pattern in ['attention', 'qkv', 'softmax_qk']):
            return "Fused Attention"
        
        # Check for Myelin attention fusion
        if 'myelin' in layer_type and any(pattern in self.name.lower() for pattern in ['attention', 'qkv', 'mha']):
            return "Myelin Fused Attention"
        
        return None
    
    def _detect_quantization_info(self):
        """Extract quantization information from layer metadata.
        
        Returns:
            dict: Dictionary with quantization details, or None if not quantized
        """
        quant_info = {}
        
        # Check for explicit quantization indicators
        if 'Int8' in str(self.raw_dict.get('TacticName', '')):
            quant_info['mode'] = 'INT8'
        elif 'FP8' in str(self.raw_dict.get('TacticName', '')):
            quant_info['mode'] = 'FP8'
        
        # Check input/output precision for implicit quantization
        input_precisions = set()
        output_precisions = set()
        
        for inp in self.inputs:
            if inp.precision:
                input_precisions.add(inp.precision)
        
        for out in self.outputs:
            if out.precision:
                output_precisions.add(out.precision)
        
        # Detect implicit quantization (precision mismatch)
        if input_precisions and output_precisions:
            if any(p in input_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']) or \
               any(p in output_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']):
                quant_info['input_precision'] = ', '.join(sorted(input_precisions))
                quant_info['output_precision'] = ', '.join(sorted(output_precisions))
                
                # Detect implicit quantization mode
                if 'FP16' in input_precisions or 'FP32' in input_precisions:
                    if any(p in output_precisions for p in ['INT8', 'FP8', 'INT4', 'FP4']):
                        quant_info['implicit_quantization'] = 'Yes'
        
        return quant_info if quant_info else None
    
    def _is_myelin_layer(self):
        """Check if this is a Myelin-fused layer.
        
        Returns:
            bool: True if this is a Myelin layer
        """
        layer_type = self.raw_dict.get('LayerType', '').lower()
        tactic_name = self.raw_dict.get('TacticName', '').lower()
        
        return 'myelin' in layer_type or 'myelin' in tactic_name
    
    def tooltip(self):
        """Generate enhanced tooltip with attention fusion and quantization info."""
        tip = ""
        
        # Add attention fusion information if detected
        fusion_type = self._detect_attention_fusion()
        if fusion_type:
            tip += f"[FUSION INFO]\\n"
            tip += f"Fusion Type: {fusion_type}\\n"
            tip += "\\n"
        
        # Add quantization information if detected
        quant_info = self._detect_quantization_info()
        if quant_info:
            tip += f"[QUANTIZATION INFO]\\n"
            for key, value in quant_info.items():
                formatted_key = key.replace('_', ' ').title()
                tip += f"{formatted_key}: {value}\\n"
            tip += "\\n"
        
        # Add Myelin-specific information
        if self._is_myelin_layer():
            tip += f"[MYELIN OPTIMIZATION]\\n"
            tip += f"This layer is optimized by Myelin\\n"
            if 'TacticName' in self.raw_dict:
                tip += f"Myelin Kernel: {self.raw_dict['TacticName']}\\n"
            tip += "\\n"
        
        # Add standard layer information
        tip += "[LAYER DETAILS]\\n"
        for key, value in sorted(self.raw_dict.items()):
            if key not in ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
                    'ParameterType', 'LayerName']:
                tip += f"{key}: {value}\\n"
        
        return tip

    def __repr__(self):
        rep = f"Layer({self.name})"
        return rep


def fold_no_ops(layers: List, bindings: List) -> List:
    """Remove layers of type No-Op"""

    def consumers_producers_dict(layers) -> Dict[Activation, List[Layer]]:
        """Return a dictionary of consumer-layers per activation tensor"""
        consumers, producers = {}, {}
        for layer in layers:
            for loc, input in enumerate(layer.inputs):
                try:
                    consumers[input.name].append((layer.name, loc))
                except KeyError:
                    consumers[input.name] = [(layer.name, loc)]
            for loc, output in enumerate(layer.outputs):
                try:
                    producers[output.name].append((layer.name, loc))
                except KeyError:
                    producers[output.name] = [(layer.name, loc)]
        return consumers, producers

    def move_input(src: Layer, dst: Layer, loc: int=0):
        # Can safely assume src input port #0 because NoOp has only a single input.
        dst.inputs[loc] = src.inputs[0]

    def move_output(src: Layer, dst: Layer, loc: int=0):
        # Can safely assume src output port #0 because NoOp has only a single output.
        dst.outputs[loc] = src.outputs[0]

    def fold(no_op: Layer):
        try:
            successors = activation_consumers[no_op.outputs[0].name]
            for successor in successors:
                successor_name, successor_in_port = successor
                move_input(
                    src=no_op, dst=ret[successor_name], loc=successor_in_port)
        except KeyError:
            # A leaf NoOp layer: it's output is a binding so we need to move the
            # NoOp output to the output of the previous layer.
            if no_op.outputs[0].name in bindings :
                predecessors = activation_producers[no_op.inputs[0].name]
                for predecessor in predecessors:
                    predecessor_name, predecessor_out_port = predecessor
                    move_output(
                        src=no_op, dst=ret[predecessor_name], loc=predecessor_out_port)
            pass

    ret = {layer.name: layer for layer in layers}
    activation_consumers, activation_producers = consumers_producers_dict(layers)

    for layer in layers:
        if layer.type == 'NoOp':
            fold(layer)

    # Remove the No-Op layers from the final list.
    ret = [layer for layer in ret.values() if layer.type != 'NoOp']
    return ret
