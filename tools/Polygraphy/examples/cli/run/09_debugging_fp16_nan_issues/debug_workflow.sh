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

# Complete workflow for debugging FP16 NaN issues
# This script demonstrates the recommended approach when --trt-outputs mark all fails

set -e  # Exit on error

echo "=========================================="
echo "FP16 NaN Debugging Workflow"
echo "=========================================="
echo ""

# Configuration
MODEL="nan_in_fp16.onnx"
DATA_LOADER="sample_loader.py"

# Step 0: Generate test model if it doesn't exist
if [ ! -f "$MODEL" ]; then
    echo "Step 0: Generating test model..."
    python3 generate_test_model.py
    echo "✓ Test model generated"
    echo ""
fi

# Step 1: Verify the issue exists
echo "Step 1: Verifying NaN issue in FP16..."
echo "Running: polygraphy run $MODEL --trt --fp16 --validate -v"
echo ""

if polygraphy run "$MODEL" --trt --fp16 --validate -v 2>&1 | grep -q "NaN Detected"; then
    echo "✓ Confirmed: NaN detected in FP16 output"
else
    echo "⚠ Warning: NaN not detected. The model may not exhibit the issue with current input data."
fi
echo ""

# Step 2: Verify model works in FP32
echo "Step 2: Verifying model works in FP32..."
echo "Running: polygraphy run $MODEL --trt --validate -v"
echo ""

if polygraphy run "$MODEL" --trt --validate -v 2>&1 | grep -q "PASSED"; then
    echo "✓ Model works correctly in FP32"
else
    echo "✗ Error: Model fails even in FP32. This is not an FP16-specific issue."
    exit 1
fi
echo ""

# Step 3: Prepare the model
echo "Step 3: Preparing model (folding constants)..."
echo "Running: polygraphy surgeon sanitize $MODEL -o folded.onnx --fold-constants"
echo ""

polygraphy surgeon sanitize "$MODEL" -o folded.onnx --fold-constants
echo "✓ Model prepared: folded.onnx"
echo ""

# Step 4: Generate reference outputs
echo "Step 4: Generating reference outputs with ONNX Runtime..."
echo "Running: polygraphy run folded.onnx --onnxrt --save-inputs inputs.json --save-outputs golden_outputs.json"
echo ""

polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

echo "✓ Reference data saved:"
echo "  - inputs.json"
echo "  - golden_outputs.json"
echo ""

# Step 5: Use debug reduce (bisect mode)
echo "Step 5: Using debug reduce to find failing subgraph (bisect mode)..."
echo "This may take a few iterations..."
echo ""

polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

echo "✓ Reduced model created: reduced.onnx"
echo ""

# Step 6: Refine with linear mode
echo "Step 6: Refining with linear mode..."
echo ""

polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

echo "✓ Final reduced model created: final_reduced.onnx"
echo ""

# Step 7: Inspect the problematic layers
echo "Step 7: Inspecting problematic layers..."
echo "Running: polygraphy inspect model final_reduced.onnx --show layers"
echo ""

polygraphy inspect model final_reduced.onnx --show layers

echo ""
echo "=========================================="
echo "Debugging Complete!"
echo "=========================================="
echo ""
echo "Summary:"
echo "  1. ✓ Confirmed NaN in FP16"
echo "  2. ✓ Verified model works in FP32"
echo "  3. ✓ Isolated failing subgraph"
echo "  4. ✓ Identified problematic layers (see above)"
echo ""
echo "Next Steps:"
echo "  - Review the layer information above"
echo "  - Apply precision constraints to problematic layers:"
echo "    polygraphy run $MODEL --trt --fp16 \\"
echo "      --precision-constraints obey \\"
echo "      --layer-precisions <layer_name>:fp32"
echo ""
echo "Files created:"
echo "  - folded.onnx           (preprocessed model)"
echo "  - inputs.json           (test inputs)"
echo "  - golden_outputs.json   (reference outputs)"
echo "  - reduced.onnx          (reduced model - bisect)"
echo "  - final_reduced.onnx    (minimal failing case)"
echo ""
