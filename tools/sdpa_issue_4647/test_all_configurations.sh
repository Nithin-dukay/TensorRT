#!/bin/bash
# Test script for validating SDPA accuracy across different configurations

set -e

echo "=========================================="
echo "SDPA Issue #4647 - Comprehensive Testing"
echo "=========================================="
echo ""

# Check if required tools are available
command -v python3 >/dev/null 2>&1 || { echo "Error: python3 is required but not installed."; exit 1; }

# Create output directory
OUTPUT_DIR="test_results"
mkdir -p "$OUTPUT_DIR"

echo "[1/5] Reproducing the original issue..."
python3 reproduce_issue.py
echo ""

echo "[2/5] Exporting model with explicit operations (recommended)..."
python3 export_sdpa_model.py --output "$OUTPUT_DIR/sdpa_explicit.onnx" --explicit-ops
echo ""

echo "[3/5] Exporting model with fused operations (problematic)..."
python3 export_sdpa_model.py --output "$OUTPUT_DIR/sdpa_fused.onnx" --fused
echo ""

# Check if polygraphy is available
if command -v polygraphy >/dev/null 2>&1; then
    echo "[4/5] Testing with polygraphy (FP32)..."
    
    echo "  Testing fused model (should fail)..."
    polygraphy run "$OUTPUT_DIR/sdpa_fused.onnx" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \
        --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
        --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --log-file "$OUTPUT_DIR/fused_fp32.log" \
        --save-engine "$OUTPUT_DIR/sdpa_fused_fp32.engine" \
        || echo "  ✗ Fused model failed (expected)"
    
    echo ""
    echo "  Testing explicit model (should pass)..."
    polygraphy run "$OUTPUT_DIR/sdpa_explicit.onnx" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \
        --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
        --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --log-file "$OUTPUT_DIR/explicit_fp32.log" \
        --save-engine "$OUTPUT_DIR/sdpa_explicit_fp32.engine" \
        && echo "  ✓ Explicit model passed" \
        || echo "  ✗ Explicit model failed (unexpected)"
    
    echo ""
    echo "[5/5] Testing with polygraphy (BF16)..."
    
    echo "  Testing explicit model with BF16..."
    polygraphy run "$OUTPUT_DIR/sdpa_explicit.onnx" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --bf16 \
        --val-range [-100,100] \
        --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \
        --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
        --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \
        --log-file "$OUTPUT_DIR/explicit_bf16.log" \
        --save-engine "$OUTPUT_DIR/sdpa_explicit_bf16.engine" \
        && echo "  ✓ Explicit model with BF16 passed" \
        || echo "  ✗ Explicit model with BF16 failed"
else
    echo "[4/5] Skipping polygraphy tests (not installed)"
    echo "  Install with: pip install polygraphy"
    echo ""
    
    echo "[5/5] Running Python validation instead..."
    if python3 -c "import tensorrt" 2>/dev/null; then
        python3 validate_sdpa_accuracy.py \
            --onnx-model "$OUTPUT_DIR/sdpa_explicit.onnx" \
            --input-shapes "query:[8,1,16,124,72],key:[8,1,16,124,72],value:[8,1,16,124,72]" \
            --precision fp32 \
            --tolerance "abs=1e-3,rel=1e-3"
    else
        echo "  TensorRT Python bindings not available, skipping validation"
    fi
fi

echo ""
echo "=========================================="
echo "Testing Complete"
echo "=========================================="
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Summary:"
echo "  - Fused SDPA: Expected to fail due to layer fusion issues"
echo "  - Explicit SDPA: Should pass with good accuracy"
echo ""
echo "Recommendations:"
echo "  1. Use explicit operations for production deployments"
echo "  2. Always validate accuracy after ONNX->TensorRT conversion"
echo "  3. Use appropriate tolerances for your application"
echo "  4. Consider FP32 for accuracy-critical applications"
echo ""
