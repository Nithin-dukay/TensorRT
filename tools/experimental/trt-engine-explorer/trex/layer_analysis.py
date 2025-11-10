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
TensorRT Engine Exploration API - Layer Analysis Utilities

This module provides utilities for analyzing and interpreting layer information,
particularly for attention fusion and quantization detection.
"""

import re
from typing import Dict, Optional, Tuple


class AttentionFusionInfo:
    """Information about attention fusion implementation."""
    
    def __init__(self):
        self.is_fused = False
        self.fusion_type = None  # 'FlashAttention', 'FusedMHA', 'Plugin', etc.
        self.version = None  # 'v1', 'v2', etc.
        self.data_type = None  # 'fp16', 'int8', 'fp32', etc.
        self.seq_len = None
        self.head_size = None
        self.is_interleaved = False
        self.is_unrolled = False
        self.sm_version = None
        self.kernel_variant = None  # 'ldgsts', 'noloop', etc.
    
    def __str__(self):
        if not self.is_fused:
            return "Not fused attention"
        
        parts = []
        if self.fusion_type:
            parts.append(f"Type: {self.fusion_type}")
        if self.version:
            parts.append(f"Version: {self.version}")
        if self.data_type:
            parts.append(f"DataType: {self.data_type.upper()}")
        if self.seq_len:
            parts.append(f"SeqLen: {self.seq_len}")
        if self.head_size:
            parts.append(f"HeadSize: {self.head_size}")
        if self.is_interleaved:
            parts.append("Interleaved: Yes")
        if self.is_unrolled:
            parts.append("Unrolled: Yes")
        if self.sm_version:
            parts.append(f"SM: {self.sm_version}")
        if self.kernel_variant:
            parts.append(f"Variant: {self.kernel_variant}")
        
        return ", ".join(parts)


class QuantizationInfo:
    """Information about quantization mode."""
    
    def __init__(self):
        self.is_quantized = False
        self.mode = None  # 'implicit', 'explicit', 'qdq'
        self.input_type = None
        self.output_type = None
        self.scale_mode = None  # 'per-tensor', 'per-channel', etc.
    
    def __str__(self):
        if not self.is_quantized:
            return "Not quantized"
        
        parts = []
        if self.mode:
            parts.append(f"Mode: {self.mode}")
        if self.input_type and self.output_type:
            parts.append(f"Types: {self.input_type} -> {self.output_type}")
        if self.scale_mode:
            parts.append(f"Scale: {self.scale_mode}")
        
        return ", ".join(parts)


def parse_fused_mha_kernel_name(tactic_name: str) -> Optional[AttentionFusionInfo]:
    """
    Parse fused multihead attention kernel names to extract implementation details.
    
    Kernel naming patterns:
    - fmha_v2_{dtype}_{seqlen}_{headsize}_sm{arch}_kernel[_nl][_il]
    - fused_multihead_attention_{dtype}_{seqlen}_{headsize}_kernel_sm{arch}
    
    Args:
        tactic_name: The tactic name from layer information
        
    Returns:
        AttentionFusionInfo object if pattern matches, None otherwise
    """
    if not tactic_name:
        return None
    
    info = AttentionFusionInfo()
    
    # Pattern for fmha_v2 kernels (newer version)
    # Example: fmha_v2_fp16_128_64_sm80_kernel_nl
    pattern_v2 = r'fmha_v2_(?P<dtype>\w+)_(?P<seqlen>\d+)_(?P<headsize>\d+)_sm(?P<sm>\d+)_kernel(?P<suffix>.*)'
    match = re.search(pattern_v2, tactic_name)
    
    if match:
        info.is_fused = True
        info.fusion_type = 'FlashAttention'
        info.version = 'v2'
        info.data_type = match.group('dtype')
        info.seq_len = int(match.group('seqlen'))
        info.head_size = int(match.group('headsize'))
        info.sm_version = match.group('sm')
        
        suffix = match.group('suffix')
        info.is_unrolled = '_nl' in suffix
        info.is_interleaved = '_il' in suffix or tactic_name.startswith('fmha_v2_il_')
        
        if 'ldgsts' in suffix:
            info.kernel_variant = 'ldgsts'
        
        return info
    
    # Pattern for fmha_v1 kernels (older version)
    # Example: fused_multihead_attention_fp16_128_64_kernel_sm75
    pattern_v1 = r'fused_multihead_attention_(?P<dtype>\w+)_(?P<seqlen>\d+)_(?P<headsize>\d+)_kernel_sm(?P<sm>\d+)'
    match = re.search(pattern_v1, tactic_name)
    
    if match:
        info.is_fused = True
        info.fusion_type = 'FusedMHA'
        info.version = 'v1'
        info.data_type = match.group('dtype')
        info.seq_len = int(match.group('seqlen'))
        info.head_size = int(match.group('headsize'))
        info.sm_version = match.group('sm')
        return info
    
    # Check for other attention-related patterns
    if any(pattern in tactic_name.lower() for pattern in ['xmma', 'hmma', 'imma', 'attention']):
        info.is_fused = True
        info.fusion_type = 'Optimized Attention'
        
        # Try to extract data type from kernel name
        if 'fp16' in tactic_name or 'half' in tactic_name.lower():
            info.data_type = 'fp16'
        elif 'int8' in tactic_name:
            info.data_type = 'int8'
        elif 'fp32' in tactic_name or 'float' in tactic_name.lower():
            info.data_type = 'fp32'
        
        # Try to extract SM version
        sm_match = re.search(r'sm(\d+)', tactic_name)
        if sm_match:
            info.sm_version = sm_match.group(1)
        
        return info
    
    return None


def detect_attention_fusion(layer_dict: Dict) -> Optional[AttentionFusionInfo]:
    """
    Detect if a layer uses attention fusion and extract details.
    
    Args:
        layer_dict: Raw layer dictionary from engine JSON
        
    Returns:
        AttentionFusionInfo object if attention fusion detected, None otherwise
    """
    layer_type = layer_dict.get('LayerType', '')
    layer_name = layer_dict.get('Name', '')
    tactic_name = layer_dict.get('TacticName', '')
    
    # Check tactic name for fused MHA kernels
    info = parse_fused_mha_kernel_name(tactic_name)
    if info:
        return info
    
    # Check for plugin-based attention
    if 'Plugin' in layer_type:
        if any(pattern in layer_name for pattern in ['QKVToContext', 'Attention', 'attention']):
            info = AttentionFusionInfo()
            info.is_fused = True
            info.fusion_type = 'Plugin'
            
            # Try to extract info from plugin name
            if 'QKVToContext' in layer_name:
                info.fusion_type = 'BERT QKV Plugin'
            
            return info
    
    # Check for Myelin attention fusion
    if layer_type == 'Myelin' or 'Myelin' in layer_type:
        # Myelin can fuse attention operations
        if 'attention' in layer_name.lower() or 'qkv' in layer_name.lower():
            info = AttentionFusionInfo()
            info.is_fused = True
            info.fusion_type = 'Myelin Fused'
            return info
    
    return None


def detect_quantization(layer_dict: Dict) -> Optional[QuantizationInfo]:
    """
    Detect quantization mode and extract details.
    
    Args:
        layer_dict: Raw layer dictionary from engine JSON
        
    Returns:
        QuantizationInfo object if quantization detected, None otherwise
    """
    inputs = layer_dict.get('Inputs', [])
    outputs = layer_dict.get('Outputs', [])
    layer_type = layer_dict.get('LayerType', '')
    tactic_name = layer_dict.get('TacticName', '')
    origin = layer_dict.get('Origin', '')
    
    if not inputs or not outputs:
        return None
    
    info = QuantizationInfo()
    
    # Get input/output data types
    input_format = inputs[0].get('Format/Datatype', '') if inputs else ''
    output_format = outputs[0].get('Format/Datatype', '') if outputs else ''
    
    # Extract precision from format strings
    def extract_precision(format_str: str) -> Optional[str]:
        format_str = format_str.lower()
        if 'int8' in format_str:
            return 'INT8'
        elif 'fp16' in format_str or 'half' in format_str:
            return 'FP16'
        elif 'fp32' in format_str or 'float' in format_str:
            return 'FP32'
        elif 'int32' in format_str:
            return 'INT32'
        elif 'fp8' in format_str:
            return 'FP8'
        return None
    
    input_precision = extract_precision(input_format)
    output_precision = extract_precision(output_format)
    
    info.input_type = input_precision
    info.output_type = output_precision
    
    # Detect Q/DQ layers
    if origin == 'QDQ' or layer_type in ['Quantize', 'Dequantize']:
        info.is_quantized = True
        info.mode = 'explicit'
        return info
    
    # Detect implicit quantization (INT8 operations without explicit Q/DQ)
    if input_precision == 'INT8' or output_precision == 'INT8':
        info.is_quantized = True
        
        # Check if this is implicit quantization
        # Implicit: INT8 compute without separate Q/DQ layers
        if 'int8' in tactic_name.lower():
            # Check for interleaved format (common in implicit quantization)
            if '_il_' in tactic_name or 'interleaved' in input_format.lower():
                info.mode = 'implicit'
                info.scale_mode = 'per-tensor'
            else:
                info.mode = 'implicit'
        else:
            info.mode = 'explicit'
        
        return info
    
    # Check for FP8 quantization
    if input_precision == 'FP8' or output_precision == 'FP8':
        info.is_quantized = True
        info.mode = 'fp8'
        return info
    
    return None


def get_myelin_info(layer_dict: Dict) -> Optional[str]:
    """
    Extract Myelin-specific information.
    
    Args:
        layer_dict: Raw layer dictionary from engine JSON
        
    Returns:
        String describing Myelin characteristics, or None
    """
    layer_type = layer_dict.get('LayerType', '')
    tactic_name = layer_dict.get('TacticName', '')
    
    if 'Myelin' not in layer_type and 'kgen' not in layer_type.lower():
        return None
    
    info_parts = []
    
    # Myelin uses TacticName instead of TacticValue
    if tactic_name and tactic_name != 'Unknown':
        info_parts.append(f"Kernel: {tactic_name}")
    
    # Identify Myelin operation type
    if 'Reformat' in layer_type:
        info_parts.append("Type: Reformat")
    elif 'Pointwise' in layer_type:
        info_parts.append("Type: Pointwise")
    elif layer_type == 'Myelin':
        info_parts.append("Type: Fused Operations")
    
    return ", ".join(info_parts) if info_parts else "Myelin Optimized"


def enhance_layer_tooltip(layer_dict: Dict) -> str:
    """
    Generate enhanced tooltip with attention fusion and quantization information.
    
    Args:
        layer_dict: Raw layer dictionary from engine JSON
        
    Returns:
        Enhanced tooltip string with semantic information
    """
    tooltip_parts = []
    
    # Check for attention fusion
    attention_info = detect_attention_fusion(layer_dict)
    if attention_info:
        tooltip_parts.append(f"🔥 Attention Fusion: {attention_info}")
    
    # Check for quantization
    quant_info = detect_quantization(layer_dict)
    if quant_info:
        tooltip_parts.append(f"⚡ Quantization: {quant_info}")
    
    # Check for Myelin-specific info
    myelin_info = get_myelin_info(layer_dict)
    if myelin_info:
        tooltip_parts.append(f"🧠 Myelin: {myelin_info}")
    
    return "\\n".join(tooltip_parts) if tooltip_parts else ""
