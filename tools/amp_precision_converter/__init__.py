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
AMP-Aware TensorRT FP16 Converter

A tool to safely convert ONNX FP32 models to TensorRT FP16 engines by analyzing
PyTorch AMP training patterns and applying appropriate precision constraints.
"""

from .amp_to_trt_precision import AMPPrecisionAnalyzer, PyTorchAMPTracer

__version__ = "1.0.0"
__all__ = ["AMPPrecisionAnalyzer", "PyTorchAMPTracer"]
