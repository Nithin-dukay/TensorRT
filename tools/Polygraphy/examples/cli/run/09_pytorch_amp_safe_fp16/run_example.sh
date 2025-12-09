#!/bin/bash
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

# Complete example demonstrating safe FP16 conversion based on PyTorch AMP training

set -e  # Exit on error

echo "=========================================="
echo "PyTorch AMP Safe FP16 Conversion Example"
echo "=========================================="
echo ""

# Step 1: Create and export the example model
echo "Step 1: Creating and exporting PyTorch model to ONNX..."
python3 example_model.py --model-type simple --output example_model.onnx
echo ""

# Step 2: Extract AMP precision information
echo "Step 2: Extracting AMP precision information from PyTorch model..."
python3 extract_amp_precision.py \
    --model example_model.py \
    --onnx example_model.onnx \
    --output amp_precision_constraints.json \
    --input-shape 1 128
echo ""

# Step 3: Run ONNX-Runtime as baseline (FP32)
echo "Step 3: Running ONNX-Runtime inference (FP32 baseline)..."
polygraphy run example_model.onnx \
    --onnxrt \
    --save-inputs inputs.json \
    --save-outputs outputs_fp32.json
echo ""

# Step 4: Run TensorRT with FP16 WITHOUT constraints (may have accuracy issues)
echo "Step 4: Running TensorRT with FP16 WITHOUT AMP constraints..."
echo "  (This may show accuracy degradation or numerical issues)"
polygraphy run example_model.onnx \
    --trt --fp16 \
    --load-inputs inputs.json \
    --load-outputs outputs_fp32.json \
    --atol 1e-3 --rtol 1e-3 \
    || echo "  WARNING: Accuracy check failed without constraints (expected)"
echo ""

# Step 5: Run TensorRT with FP16 WITH AMP-based constraints
echo "Step 5: Running TensorRT with FP16 WITH AMP-based constraints..."
echo "  (This should maintain accuracy by keeping sensitive ops in FP32)"
polygraphy run example_model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --load-inputs inputs.json \
    --load-outputs outputs_fp32.json \
    --atol 1e-3 --rtol 1e-3
echo ""

echo "=========================================="
echo "Example completed successfully!"
echo "=========================================="
echo ""
echo "Summary:"
echo "  1. Created PyTorch model and exported to ONNX"
echo "  2. Extracted AMP precision constraints"
echo "  3. Compared TensorRT FP16 with and without constraints"
echo ""
echo "The AMP-based constraints ensure that operations which ran in FP32"
echo "during PyTorch AMP training also run in FP32 in TensorRT, preventing"
echo "numerical overflow and maintaining accuracy."
echo ""
echo "Generated files:"
echo "  - example_model.onnx: ONNX model"
echo "  - amp_precision_constraints.json: Precision constraints"
echo "  - inputs.json: Test inputs"
echo "  - outputs_fp32.json: Reference outputs"
