# Quick Reference: Debugging FP16 NaN Issues

## Problem
Getting NaN outputs with FP16 in TensorRT, and `--trt-outputs mark all` fails with Myelin error.

## Quick Diagnosis
```bash
# Check for NaN/Inf
polygraphy run model.onnx --trt --fp16 --validate --fail-fast -vv
```

## Solution Paths

### Path 1: Binary Search (Fast, Manual)
```bash
# 1. Inspect model
polygraphy inspect model model.onnx --show layers

# 2. Mark selective outputs (binary search approach)
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output middle_tensor \
    --onnxrt --onnx-outputs output middle_tensor \
    --validate --fail-fast
```

### Path 2: Automated Reduction (Recommended)
```bash
# 1. Sanitize
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# 3. Combine data
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# 4. Reduce model
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate
```

### Path 3: Manual Extraction
```bash
# Extract subgraph
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor \
    --outputs suspected_output

# Test subgraph
polygraphy run subgraph.onnx --trt --fp16 --onnxrt --validate
```

## Fix: Apply Precision Constraints
```bash
# Direct approach
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_name:float32 \
    --onnxrt --validate

# Script approach (for complex cases)
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script constraints.py \
    --onnxrt --validate
```

## Common Problematic Layers
- **Exp/Log operations**: Constrain to FP32
- **Normalization layers**: Constrain to FP32 or increase epsilon
- **Large MatMul/Conv**: Constrain to FP32 or use TF32
- **Division operations**: Constrain to FP32

## Alternative: Use TF32
```bash
polygraphy run model.onnx --trt --tf32 --onnxrt --validate
```

## Full Documentation
See: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

## Example
See: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`
