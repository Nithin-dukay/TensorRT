# Issue #4600 Analysis: TensorRT 8.4 QDQ ONNX Optimizer Error

## Problem Summary

**Error Message:**
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

**Environment:**
- TensorRT Version: 8.4
- Platform: NVIDIA Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX model with INT8 quantization

## Root Cause Analysis

This error occurs in TensorRT's internal optimizer during the graph optimization phase when building an engine from a QDQ ONNX model. The specific issues are:

1. **Cost Computation Failure**: The optimizer fails to compute valid costs for certain node configurations in the QDQ graph
2. **TensorRT 8.4 Limitation**: This version has known issues with complex QDQ models, especially those with:
   - LayerNorm operations with QDQ nodes
   - QKV (Query-Key-Value) attention patterns with quantization
   - Complex fusion patterns in quantized models

3. **Graph Optimization Issue**: The error occurs during the `match` phase of optimization where TensorRT tries to find optimal kernel implementations but fails to assign costs to certain node patterns

## Recommended Solutions

### Solution 1: Upgrade to TensorRT 8.5+ (Recommended)

The current TensorRT OSS repository is at version **10.13.3.9**, which includes numerous fixes for QDQ model handling:

**Key improvements in newer versions:**
- TensorRT 8.5.1+: Improved QDQ node handling and INT8 quantization support
- TensorRT 8.6.0+: Native support for many operations that previously required plugins
- TensorRT 10.x: Comprehensive QDQ support with better optimization

**Action Items:**
```bash
# Upgrade TensorRT on your Orin device
# Download the appropriate TensorRT package for Jetson/Orin from:
# https://developer.nvidia.com/tensorrt

# For JetPack, use the appropriate version that includes TensorRT 8.5+
```

### Solution 2: Simplify QDQ Model Graph

Modify your ONNX model to avoid problematic patterns:

**Steps:**
1. Remove unnecessary QDQ node pairs
2. Simplify LayerNorm and attention patterns
3. Use ONNX GraphSurgeon to optimize the graph

**Implementation:**
See `ISSUE_4600_FIX_SCRIPT.py` for a complete implementation.

### Solution 3: Adjust TensorRT Build Flags

Try different builder configurations to avoid the problematic optimization path:

**Command modifications:**
```bash
# Original command:
# ./trtexec --onnx=model.onnx --int8 --fp16

# Try these alternatives:

# Option 1: Disable certain optimizations
./trtexec --onnx=model.onnx --int8 --fp16 \
  --noBuilderCache \
  --verbose

# Option 2: Use explicit precision mode
./trtexec --onnx=model.onnx --int8 --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions=layer_name:fp16

# Option 3: Increase workspace and use timing cache
./trtexec --onnx=model.onnx --int8 --fp16 \
  --workspace=4096 \
  --timingCacheFile=timing.cache

# Option 4: Disable specific tactics
./trtexec --onnx=model.onnx --int8 --fp16 \
  --tacticSources=-CUDNN,-CUBLAS
```

### Solution 4: Model Optimization with ONNX GraphSurgeon

Use ONNX GraphSurgeon to clean up and optimize the QDQ model before conversion.

## Workaround Script

A Python script has been created to help diagnose and fix common QDQ model issues:
- `ISSUE_4600_FIX_SCRIPT.py` - Analyzes and optimizes QDQ ONNX models

## Additional Resources

### Related TensorRT Changelog Entries

From the TensorRT OSS changelog:

**TensorRT 8.5.1 (2022-11-01):**
- Improved QDQ node handling
- Better INT8 quantization support

**TensorRT 8.5.2 (2022-12-12):**
- Added LayerNorm, SplitGeLU, GroupNorm plugins
- KV-cache optimizations

**TensorRT 8.6.0 (2023-03-10):**
- Native support for many operations (no plugins needed)
- Improved QDQ operator support

**TensorRT 10.x:**
- Added support for INT4 quantization
- Improved QDQ axis handling
- Better support for mixed-precision models

### Known Issues in TensorRT 8.4

1. **QDQ LayerNorm Issues**: Complex patterns with LayerNorm + QDQ nodes
2. **Attention Mechanism Quantization**: QKV patterns with per-tensor quantization
3. **Graph Optimization Failures**: Certain fusion patterns cause optimizer crashes

## Testing Recommendations

After applying fixes:

1. **Validate Model Accuracy:**
   ```python
   # Compare outputs between ONNX Runtime and TensorRT
   import onnxruntime as ort
   import tensorrt as trt
   
   # Run inference with both and compare results
   ```

2. **Profile Performance:**
   ```bash
   ./trtexec --onnx=fixed_model.onnx --int8 --fp16 \
     --dumpProfile \
     --exportProfile=profile.json
   ```

3. **Check Layer Precision:**
   ```bash
   ./trtexec --onnx=fixed_model.onnx --int8 --fp16 \
     --dumpLayerInfo \
     --exportLayerInfo=layers.json
   ```

## Conclusion

The recommended approach is to **upgrade to TensorRT 8.5 or later**, as this version includes critical fixes for QDQ model handling. If upgrading is not immediately possible, use the provided scripts to optimize your ONNX model and try alternative builder configurations.

For Orin devices, ensure you're using the latest JetPack version that includes an updated TensorRT runtime.
