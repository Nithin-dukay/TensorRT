#!/bin/bash

# Example script for debugging FP16 NaN outputs in TensorRT using Polygraphy
# This script demonstrates the recommended workflow for issue #4502

set -e  # Exit on error

MODEL="model.onnx"
DATA_LOADER="loader.py"

echo "=========================================="
echo "FP16 NaN Debugging Workflow"
echo "=========================================="

# Step 1: Verify the issue exists
echo ""
echo "Step 1: Verifying FP16 NaN issue..."
echo "Running: polygraphy run $MODEL --trt --fp16 --validate"
polygraphy run "$MODEL" \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script "$DATA_LOADER" \
    -v --validate --fail-fast || {
    echo "✓ Confirmed: FP16 produces NaN outputs"
}

# Step 2: Check if it's a general FP16 issue or TensorRT-specific
echo ""
echo "Step 2: Testing with ONNX Runtime to determine if issue is TensorRT-specific..."
echo "First, fold constants and convert to FP16..."
polygraphy surgeon sanitize "$MODEL" \
    --fold-constants \
    -o model_folded.onnx

polygraphy convert model_folded.onnx \
    --convert-to onnx \
    --fp-to-fp16 \
    -o model_fp16.onnx

echo "Testing FP16 model with ONNX Runtime..."
polygraphy run model_fp16.onnx \
    --onnxrt \
    --data-loader-script "$DATA_LOADER" \
    --validate \
    --fail-fast && {
    echo "✓ ONNX Runtime handles FP16 correctly - this is a TensorRT-specific issue"
} || {
    echo "✗ ONNX Runtime also fails with FP16 - this is a model limitation"
    echo "  Consider retraining the model with better numerical stability"
}

# Step 3: Use debug precision to find problematic layers
echo ""
echo "Step 3: Using 'debug precision' to identify layers that need FP32..."
echo "This will use binary search to find the minimum set of layers"
polygraphy debug precision "$MODEL" \
    --fp16 \
    --precision-constraints none \
    --data-loader-script "$DATA_LOADER" \
    --mode bisect \
    --dir forward \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script "$DATA_LOADER" \
        --validate \
        --fail-fast

echo ""
echo "✓ Debug precision completed!"
echo "  Check the output above to see which layers need FP32"

# Step 4: Generate layer-wise outputs using ONNX Runtime (workaround for TensorRT limitation)
echo ""
echo "Step 4: Generating layer-wise outputs using ONNX Runtime..."
echo "This avoids the Myelin optimizer error with --trt-outputs mark all"
polygraphy run "$MODEL" \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script "$DATA_LOADER" \
    --save-outputs onnxrt_layerwise.json \
    --save-inputs inputs.json

echo "✓ Layer-wise outputs saved to onnxrt_layerwise.json"

# Step 5: Compare TensorRT FP16 against ONNX Runtime baseline
echo ""
echo "Step 5: Comparing TensorRT FP16 against ONNX Runtime baseline..."
polygraphy run "$MODEL" \
    --trt --fp16 \
    --onnxrt \
    --precision-constraints none \
    --data-loader-script "$DATA_LOADER" \
    --atol 1e-2 --rtol 1e-2 \
    -v

# Step 6: Try with different precision constraint modes
echo ""
echo "Step 6: Testing with 'prefer' precision constraints..."
polygraphy run "$MODEL" \
    --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script "$DATA_LOADER" \
    --validate \
    --fail-fast && {
    echo "✓ Using 'prefer' mode resolves the issue!"
} || {
    echo "✗ 'prefer' mode still produces NaN"
}

# Step 7: Reduce the model to minimal failing case (optional)
echo ""
echo "Step 7: (Optional) Reducing model to minimal failing case..."
echo "This helps create a reproducible test case for bug reports"
polygraphy debug reduce "$MODEL" \
    -o reduced_model.onnx \
    --mode bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx \
        --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --validate \
        --fail-fast

echo ""
echo "=========================================="
echo "Debugging workflow completed!"
echo "=========================================="
echo ""
echo "Summary of generated files:"
echo "  - model_folded.onnx: Constant-folded model"
echo "  - model_fp16.onnx: FP16 version for ONNX Runtime testing"
echo "  - onnxrt_layerwise.json: Layer-wise outputs from ONNX Runtime"
echo "  - inputs.json: Input data used for testing"
echo "  - reduced_model.onnx: Minimal failing subgraph (if reduction succeeded)"
echo ""
echo "Next steps:"
echo "  1. Review the 'debug precision' output to identify layers needing FP32"
echo "  2. Apply precision constraints to those layers"
echo "  3. If issue persists, use reduced_model.onnx to file a bug report"
