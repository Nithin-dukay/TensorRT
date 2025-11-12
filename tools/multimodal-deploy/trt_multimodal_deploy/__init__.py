#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""
TensorRT Multi-Modal Deployment Tool

A comprehensive solution for one-click containerized workflow for multi-modal model 
deployment using ONNX→TensorRT→Triton Server pipeline.

This tool addresses the pain points in production deployment of multi-modal models
by providing:
- Automated model conversion (PyTorch/HuggingFace → ONNX → TensorRT)
- Operator compatibility checking and error handling
- Dynamic shape profile configuration
- Triton Server model repository setup
- FP16/INT8 quantization support
- Integrated validation and health checks
"""

__version__ = '1.0.0'
__author__ = 'NVIDIA CORPORATION'
__license__ = 'Apache-2.0'

from .model_converter import ModelConverter
from .trt_builder import TensorRTBuilder
from .triton_config import TritonConfigGenerator
from .validator import ModelValidator

__all__ = [
    'ModelConverter',
    'TensorRTBuilder',
    'TritonConfigGenerator',
    'ModelValidator',
]
