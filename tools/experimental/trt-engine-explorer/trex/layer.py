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

    def _is_myelin_layer(self) -> bool:
        """Check if this is a Myelin or kgen layer."""
        layer_type = self.raw_dict.get('LayerType', '')
        return 'Myelin' in layer_type or 'kgen' in layer_type

    def _is_attention_layer(self) -> bool:
        """Detect if this layer is part of an attention operation."""
        name_lower = self.name.lower()
        attention_keywords = ['attention', 'qkv', 'softmax', 'matmul', 'bmm', 'query', 'key', 'value']
        
        # Check layer name
        if any(keyword in name_lower for keyword in attention_keywords):
            return True
        
        # Check for attention-related operations in PointWise layers
        if 'Operations' in self.raw_dict or 'Instructions' in self.raw_dict:
            ops = self.raw_dict.get('Operations', []) or self.raw_dict.get('Instructions', [])
            ops_str = str(ops).lower()
            if any(keyword in ops_str for keyword in attention_keywords):
                return True
        
        return False

    def _detect_fusion_type(self) -> str:
        """Detect the type of fusion used in this layer."""
        fusion_info = []
        
        # Check for Myelin fusion
        if self._is_myelin_layer():
            fusion_info.append("Myelin Fusion")
        
        # Check for fused activation
        activation = self.raw_dict.get('Activation', 'NONE')
        if activation and activation != 'NONE':
            fusion_info.append(f"Fused {activation}")
        
        # Check for PointWise fusion
        if 'Operations' in self.raw_dict:
            nb_ops = self.raw_dict.get('NbOperations', 0)
            if nb_ops > 1:
                fusion_info.append(f"PointWise Fusion ({nb_ops} ops)")
        elif 'Instructions' in self.raw_dict:
            nb_inst = self.raw_dict.get('NbInstructions', 0)
            if nb_inst > 1:
                fusion_info.append(f"PointWise Fusion ({nb_inst} instructions)")
        
        # Check for FlashAttention patterns in tactic name
        tactic_name = self.raw_dict.get('TacticName', '')
        if tactic_name:
            tactic_lower = tactic_name.lower()
            if 'flash' in tactic_lower:
                fusion_info.append("FlashAttention")
            elif 'fmha' in tactic_lower or 'multihead' in tactic_lower:
                fusion_info.append("Fused Multi-Head Attention")
            elif 'xmma' in tactic_lower and self._is_attention_layer():
                fusion_info.append("XMMA Attention Kernel")
        
        return " + ".join(fusion_info) if fusion_info else "No Fusion Detected"

    def _get_quantization_info(self) -> Dict[str, str]:
        """Extract quantization information from the layer."""
        quant_info = {}
        
        # Check origin for explicit QDQ
        origin = self.raw_dict.get('Origin', '')
        if origin == 'QDQ':
            quant_info['mode'] = 'Explicit QDQ'
        
        # Check input/output precisions
        input_precisions = set()
        output_precisions = set()
        
        for inp in self.inputs:
            if inp.precision:
                input_precisions.add(inp.precision)
        
        for out in self.outputs:
            if out.precision:
                output_precisions.add(out.precision)
        
        # Detect quantized types
        quantized_types = {'INT8', 'UINT8', 'INT4', 'FP8', 'FP4'}
        input_quant = input_precisions & quantized_types
        output_quant = output_precisions & quantized_types
        
        if input_quant or output_quant:
            if not quant_info.get('mode'):
                quant_info['mode'] = 'Implicit Quantization'
            quant_info['input_precision'] = ', '.join(sorted(input_precisions))
            quant_info['output_precision'] = ', '.join(sorted(output_precisions))
        
        # Check weights quantization
        if self.weights_type in quantized_types:
            quant_info['weights'] = self.weights_type
        
        # Check for mixed precision
        all_precisions = input_precisions | output_precisions
        if self.weights_type:
            all_precisions.add(self.weights_type)
        
        if len(all_precisions) > 1:
            quant_info['mixed_precision'] = 'Yes'
        
        return quant_info

    def _parse_tactic_name(self) -> Dict[str, str]:
        """Parse tactic name to extract meaningful information."""
        tactic_info = {}
        
        # Try TacticName first (used for Myelin layers), then TacticValue
        tactic_name = self.raw_dict.get('TacticName', '')
        if not tactic_name:
            tactic_value = self.raw_dict.get('TacticValue', '')
            if tactic_value:
                tactic_info['tactic_value'] = tactic_value
                return tactic_info
        
        if not tactic_name:
            return tactic_info
        
        tactic_info['full_name'] = tactic_name
        
        # Extract SM architecture
        if 'sm' in tactic_name.lower():
            import re
            sm_match = re.search(r'sm(\d+)', tactic_name.lower())
            if sm_match:
                tactic_info['sm_arch'] = f"SM{sm_match.group(1)}"
        
        # Extract precision hints
        precision_hints = []
        if 'fp16' in tactic_name.lower() or 'f16' in tactic_name.lower():
            precision_hints.append('FP16')
        if 'fp32' in tactic_name.lower() or 'f32' in tactic_name.lower():
            precision_hints.append('FP32')
        if 'int8' in tactic_name.lower():
            precision_hints.append('INT8')
        if 'fp8' in tactic_name.lower():
            precision_hints.append('FP8')
        if precision_hints:
            tactic_info['precision'] = '/'.join(precision_hints)
        
        # Extract tile size
        import re
        tile_match = re.search(r'tilesize(\d+x\d+x\d+)', tactic_name.lower())
        if tile_match:
            tactic_info['tile_size'] = tile_match.group(1)
        
        # Check for special kernels
        if 'xmma' in tactic_name.lower():
            tactic_info['kernel_type'] = 'XMMA (Tensor Core)'
        elif 'cudnn' in tactic_name.lower():
            tactic_info['kernel_type'] = 'cuDNN'
        elif 'cublas' in tactic_name.lower():
            tactic_info['kernel_type'] = 'cuBLAS'
        
        return tactic_info

    def tooltip(self):
        tip = ""
        
        # Add enhanced information sections
        enhanced_sections = []
        
        # 1. Myelin/Fusion Information
        if self._is_myelin_layer():
            enhanced_sections.append("=== MYELIN LAYER ===")
        
        fusion_type = self._detect_fusion_type()
        if fusion_type != "No Fusion Detected":
            enhanced_sections.append(f"Fusion: {fusion_type}")
        
        # 2. Attention Information
        if self._is_attention_layer():
            enhanced_sections.append("⚠ Attention Operation Detected")
        
        # 3. Quantization Information
        quant_info = self._get_quantization_info()
        if quant_info:
            quant_lines = ["=== QUANTIZATION INFO ==="]
            for key, value in quant_info.items():
                quant_lines.append(f"{key}: {value}")
            enhanced_sections.append("\\n".join(quant_lines))
        
        # 4. Tactic Information
        tactic_info = self._parse_tactic_name()
        if tactic_info and len(tactic_info) > 1:  # More than just full_name
            tactic_lines = ["=== TACTIC INFO ==="]
            for key, value in tactic_info.items():
                if key != 'full_name':  # Show full name in regular section
                    tactic_lines.append(f"{key}: {value}")
            enhanced_sections.append("\\n".join(tactic_lines))
        
        # Add enhanced sections at the top
        if enhanced_sections:
            tip += "\\n".join(enhanced_sections) + "\\n\\n=== LAYER DETAILS ===\\n"
        
        # Add original tooltip content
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
