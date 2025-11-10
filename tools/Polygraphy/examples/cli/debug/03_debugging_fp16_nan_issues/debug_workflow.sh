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
# This script demonstrates the recommended approach for debugging NaN issues
# when --trt-outputs mark all fails with Myelin errors

set -e  # Exit on error

# Configuration
MODEL_PATH="${1:-model.onnx}"
DATA_LOADER="${2:-loader.py}"
OUTPUT_DIR="debug_output"

echo "=========================================="
echo "FP16 NaN Debugging Workflow"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Data Loader: $DATA_LOADER"
echo "Output Directory: $OUTPUT_DIR"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Step 1: Confirm the issue
echo "Step 1: Confirming NaN/Inf issue..."
echo "----------------------------------------"
if [ -f "$DATA_LOADER" ]; then
    polygraphy run "$MODEL_PATH" \
        --trt --fp16 \
        --precision-constraints none \
        --data-loader-script "$DATA_LOADER" \
        --validate \
        --fail-fast \
        -v 2>&1 | tee "$OUTPUT_DIR/step1_confirm_issue.log"
else
    polygraphy run "$MODEL_PATH" \
        --trt --fp16 \
        --precision-constraints none \
        --validate \
        --fail-fast \
        -v 2>&1 | tee "$OUTPUT_DIR/step1_confirm_issue.log"
fi

if grep -q "NaN Detected\|Inf Detected" "$OUTPUT_DIR/step1_confirm_issue.log"; then
    echo "✓ NaN/Inf issue confirmed"
else
    echo "✗ No NaN/Inf detected. Exiting."
    exit 0
fi
echo ""

# Step 2: Check if it's TensorRT-specific
echo "Step 2: Checking if issue is TensorRT-specific..."
echo "----------------------------------------"
echo "Converting model to FP16..."
polygraphy convert "$MODEL_PATH" \
    --convert-to fp16 \
    -o "$OUTPUT_DIR/model_fp16.onnx" 2>&1 | tee "$OUTPUT_DIR/step2_convert.log"

echo "Testing with ONNX Runtime..."
if [ -f "$DATA_LOADER" ]; then
    polygraphy run "$OUTPUT_DIR/model_fp16.onnx" \
        --onnxrt \
        --data-loader-script "$DATA_LOADER" \
        --validate \
        -v 2>&1 | tee "$OUTPUT_DIR/step2_onnxrt_test.log"
else
    polygraphy run "$OUTPUT_DIR/model_fp16.onnx" \
        --onnxrt \
        --validate \
        -v 2>&1 | tee "$OUTPUT_DIR/step2_onnxrt_test.log"
fi

if grep -q "NaN Detected\|Inf Detected" "$OUTPUT_DIR/step2_onnxrt_test.log"; then
    echo "⚠ NaN/Inf also occurs in ONNX Runtime - this is a fundamental FP16 limitation"
    echo "  Consider: model retraining, normalization, or using FP32"
else
    echo "✓ Issue is TensorRT-specific - proceeding with TensorRT debugging"
fi
echo ""

# Step 3: Use debug precision
echo "Step 3: Using debug precision to identify problematic layers..."
echo "----------------------------------------"
echo "This may take several minutes..."

# Create check command
if [ -f "$DATA_LOADER" ]; then
    CHECK_CMD="polygraphy run polygraphy_debug.engine --trt --data-loader-script $DATA_LOADER --validate --fail-fast"
else
    CHECK_CMD="polygraphy run polygraphy_debug.engine --trt --validate --fail-fast"
fi

polygraphy debug precision "$MODEL_PATH" \
    --fp16 \
    --precision-constraints obey \
    --artifacts-dir "$OUTPUT_DIR/precision_artifacts" \
    --check "$CHECK_CMD" 2>&1 | tee "$OUTPUT_DIR/step3_debug_precision.log"

if grep -q "To achieve acceptable accuracy" "$OUTPUT_DIR/step3_debug_precision.log"; then
    echo "✓ Debug precision completed successfully"
    echo ""
    echo "Results:"
    grep "To achieve acceptable accuracy" "$OUTPUT_DIR/step3_debug_precision.log"
    echo ""
    echo "Next steps:"
    echo "1. Inspect the model to get layer names:"
    echo "   polygraphy inspect model $MODEL_PATH --mode=full > $OUTPUT_DIR/model_layers.txt"
    echo ""
    echo "2. Build engine with precision constraints for the identified layers:"
    echo "   polygraphy run $MODEL_PATH --trt --fp16 --precision-constraints obey \\"
    echo "       --layer-precisions layer_0:float32 layer_1:float32 ... \\"
    echo "       --validate"
else
    echo "⚠ Debug precision did not find a solution"
    echo "  Trying alternative approach: debug reduce"
    echo ""
    
    # Step 4: Try debug reduce as fallback
    echo "Step 4: Using debug reduce to create minimal failing model..."
    echo "----------------------------------------"
    
    # Create check script if it doesn't exist
    if [ ! -f "check_nan.sh" ]; then
        cat > "$OUTPUT_DIR/check_nan_temp.sh" << 'EOF'
#!/bin/bash
polygraphy run "$1" \
    --trt --fp16 \
    --precision-constraints none \
    --validate \
    --fail-fast 2>&1 | grep -q "NaN Detected"
EOF
        chmod +x "$OUTPUT_DIR/check_nan_temp.sh"
        CHECK_SCRIPT="$OUTPUT_DIR/check_nan_temp.sh"
    else
        CHECK_SCRIPT="check_nan.sh"
    fi
    
    polygraphy debug reduce "$MODEL_PATH" \
        --output "$OUTPUT_DIR/reduced_model.onnx" \
        --check "$CHECK_SCRIPT" 2>&1 | tee "$OUTPUT_DIR/step4_debug_reduce.log"
    
    if [ -f "$OUTPUT_DIR/reduced_model.onnx" ]; then
        echo "✓ Reduced model created: $OUTPUT_DIR/reduced_model.onnx"
        echo ""
        echo "Analyzing reduced model..."
        polygraphy inspect model "$OUTPUT_DIR/reduced_model.onnx" --mode=full > "$OUTPUT_DIR/reduced_model_analysis.txt"
        echo "✓ Analysis saved to: $OUTPUT_DIR/reduced_model_analysis.txt"
        echo ""
        echo "Next steps:"
        echo "1. Review the reduced model analysis"
        echo "2. Try debug precision on the reduced model"
        echo "3. Consider model modifications or retraining"
    else
        echo "✗ Debug reduce failed to create a reduced model"
    fi
fi

echo ""
echo "=========================================="
echo "Debugging workflow complete!"
echo "=========================================="
echo "All outputs saved to: $OUTPUT_DIR/"
echo ""
echo "Summary of files:"
ls -lh "$OUTPUT_DIR/"
