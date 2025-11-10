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

    def _detect_flash_attention(self):
        """Detect if this layer uses FlashAttention.
        
        FlashAttention can be detected from:
        - TacticName containing keywords like 'flash', 'fmha', 'flashattention'
        - Metadata containing attention-related information
        - LayerType indicating attention operations
        
        Returns:
            bool: True if FlashAttention is detected, False otherwise
        """
        # Check TacticName for FlashAttention indicators
        tactic_name = self.raw_dict.get('TacticName', '').lower()
        if any(keyword in tactic_name for keyword in ['flash', 'fmha', 'flashattention']):
            return True
        
        # Check Metadata for FlashAttention indicators
        metadata = self.raw_dict.get('Metadata', '').lower()
        if any(keyword in metadata for keyword in ['flash', 'fmha', 'flashattention']):
            return True
        
        # Check LayerType for attention-specific types
        layer_type = self.raw_dict.get('LayerType', '').lower()
        if 'flashattention' in layer_type:
            return True
        
        return False

    def _get_quantization_info(self):
        """Extract quantization mode information from the layer.
        
        Looks for quantization-related fields in the layer's raw_dict:
        - QuantizationMode
        - ImplicitQuantization
        - Precision differences between inputs and outputs
        
        Returns:
            dict: Dictionary with quantization information, or None if not quantized
        """
        quant_info = {}
        
        # Check for explicit quantization mode field
        if 'QuantizationMode' in self.raw_dict:
            quant_info['mode'] = self.raw_dict['QuantizationMode']
        
        # Check for implicit quantization field
        if 'ImplicitQuantization' in self.raw_dict:
            quant_info['implicit'] = self.raw_dict['ImplicitQuantization']
        
        # Check for QDQ (Quantize-Dequantize) in Origin field
        if self.raw_dict.get('Origin') == 'QDQ':
            quant_info['type'] = 'QDQ'
        
        # Detect quantization from precision changes
        if self.inputs and self.outputs:
            input_precisions = set(inp.precision for inp in self.inputs)
            output_precisions = set(out.precision for out in self.outputs)
            
            # Check if there's a precision change involving INT8/INT4
            quant_precisions = {'INT8', 'INT4', 'FP8'}
            if (input_precisions & quant_precisions) or (output_precisions & quant_precisions):
                if not quant_info.get('mode'):
                    quant_info['detected_precisions'] = {
                        'input': list(input_precisions),
                        'output': list(output_precisions)
                    }
        
        return quant_info if quant_info else None

    def tooltip(self):
        """Generate tooltip text for the layer with enhanced information.
        
        The tooltip now includes:
        - FlashAttention usage indicator (if detected)
        - Quantization mode information (if present)
        - All other layer properties
        """
        tip = ""
        
        # Add FlashAttention information at the top if detected
        uses_flash_attention = self._detect_flash_attention()
        if uses_flash_attention:
            tip += "=== ATTENTION INFO ===\\n"
            tip += "FlashAttention: YES\\n"
            tip += "=====================\\n"
        
        # Add quantization information if present
        quant_info = self._get_quantization_info()
        if quant_info:
            tip += "=== QUANTIZATION INFO ===\\n"
            if 'mode' in quant_info:
                tip += f"Mode: {quant_info['mode']}\\n"
            if 'implicit' in quant_info:
                tip += f"Implicit: {quant_info['implicit']}\\n"
            if 'type' in quant_info:
                tip += f"Type: {quant_info['type']}\\n"
            if 'detected_precisions' in quant_info:
                tip += f"Input Precision: {', '.join(quant_info['detected_precisions']['input'])}\\n"
                tip += f"Output Precision: {', '.join(quant_info['detected_precisions']['output'])}\\n"
            tip += "=========================\\n"
        
        # Add all other layer properties
        for key, value in sorted(self.raw_dict.items()):
            if key not in ['InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
                    'ParameterType', 'LayerName']:
                tip += f"{key}:{value}\\n"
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
