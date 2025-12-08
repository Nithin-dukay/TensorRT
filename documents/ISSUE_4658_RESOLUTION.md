# Resolution Guide for Issue #4658: Quantized ConvTranspose Build Failure

## Issue Summary

**GitHub Issue**: [#4658](https://github.com/NVIDIA/TensorRT/issues/4658)  
**Title**: ONNX to Engine Failure of TensorRT 10.8.0 when running trtexec.exe on GPU 3060TI  
**Status**: Addressed with workarounds and tooling  
**Affected Versions**: TensorRT 8.x through 10.8.0+

## Problem Statement

Users encounter engine build failures when converting ONNX models with quantized ConvTranspose operations to TensorRT engines. The error manifests as:

```
Error Code: 9: Skipping tactic [...] due to exception Assertion vol == 1 failed.
Error Code: 10: Could not find any implementation for node [...]/QuantizeLinear + [...]/ConvTranspose.
```

## Root Cause

This is a **known limitation** in TensorRT's INT8 kernel implementations for ConvTranspose (transposed convolution) operations. The issue occurs during the tactic selection phase when TensorRT attempts to fuse `QuantizeLinear` nodes with `ConvTranspose` operations but cannot find valid kernel implementations for the resulting quantized deconvolution.

## Solution Overview

Since this is an internal TensorRT limitation (not a bug in the OSS parser), we provide:

1. **Enhanced Detection**: Parser warnings to alert users early
2. **Documentation**: Comprehensive guide on the issue and workarounds
3. **Automated Tooling**: Python utility to fix affected ONNX models
4. **Best Practices**: Recommendations for model design and export

## Implementation Details

### 1. Parser Enhancements

**File**: `parsers/onnx/onnxOpImporters.cpp`

**Changes**:
- Added detection logic in the `ConvTranspose` importer to identify quantized inputs
- Added warning messages when quantized ConvTranspose patterns are detected
- Added documentation comments referencing the issue guide

**Code Location**: Lines 940-990 in `onnxOpImporters.cpp`

**Warning Messages**:
```cpp
LOG_WARNING("Detected quantized ConvTranspose operation. This may cause engine build failures due to "
            "missing INT8 kernel implementations in TensorRT. "
            "Consider using FP16 precision or removing quantization from ConvTranspose layers. "
            "See documents/quantized_convtranspose_issue.md for workarounds.");
```

### 2. Documentation

**File**: `documents/quantized_convtranspose_issue.md`

**Contents**:
- Detailed problem description
- Root cause analysis
- Affected configurations
- Five comprehensive workarounds:
  1. Selective quantization (skip ConvTranspose)
  2. Replace ConvTranspose with Upsample + Conv
  3. Use FP16 instead of INT8
  4. Remove quantization from ONNX model
  5. Use PTQ instead of QAT
- Verification steps
- Related issues and resources

### 3. Automated Fixing Tool

**File**: `tools/onnx/remove_convtranspose_quantization.py`

**Features**:
- Scans ONNX models for problematic patterns
- Automatically removes QuantizeLinear nodes before ConvTranspose
- Preserves other quantization in the model
- Generates detailed modification reports
- Supports check-only mode for analysis
- Verbose logging for debugging

**Usage**:
```bash
python tools/onnx/remove_convtranspose_quantization.py \
    --input model_quantized.onnx \
    --output model_fixed.onnx \
    --verbose
```

**Algorithm**:
1. Load and validate ONNX model
2. Find all ConvTranspose nodes
3. Find all QuantizeLinear nodes
4. Identify QuantizeLinear → ConvTranspose patterns
5. Remove QuantizeLinear nodes and reconnect graph
6. Clean up unused nodes
7. Validate and save fixed model

### 4. Test Infrastructure

**File**: `tools/onnx/test_remove_convtranspose_quantization.py`

**Purpose**: Generate test ONNX models to verify the fixer utility

**Test Cases**:
1. Model with quantized ConvTranspose (should be fixed)
2. Model without quantization (should pass through unchanged)

## User Workflow

### For Users Encountering This Issue

1. **Identify the Problem**:
   ```bash
   trtexec --onnx=model.onnx --saveEngine=model.engine --verbose
   ```
   Look for "Assertion vol == 1 failed" errors.

2. **Apply the Fix**:
   ```bash
   python tools/onnx/remove_convtranspose_quantization.py \
       --input model.onnx \
       --output model_fixed.onnx
   ```

3. **Verify the Fix**:
   ```bash
   # Validate ONNX
   python -c "import onnx; onnx.checker.check_model(onnx.load('model_fixed.onnx'))"
   
   # Test with ONNXRuntime
   polygraphy run model_fixed.onnx --onnxrt
   
   # Build TensorRT engine
   trtexec --onnx=model_fixed.onnx --saveEngine=model.engine
   ```

4. **Verify Accuracy**:
   Compare inference results between original (ONNXRuntime) and fixed (TensorRT) models.

### For Model Developers

**Prevention Strategy**:

1. **During Model Design**:
   - Consider using Upsample + Conv instead of ConvTranspose
   - Plan quantization strategy to exclude ConvTranspose layers

2. **During PyTorch Export**:
   ```python
   # Skip quantization for ConvTranspose layers
   def skip_convtranspose_quantization(model):
       for name, module in model.named_modules():
           if isinstance(module, torch.nn.ConvTranspose2d):
               module.qconfig = None
       return model
   
   model = skip_convtranspose_quantization(model)
   ```

3. **During ONNX Export**:
   - Use the fixer utility as a post-processing step
   - Validate with `trtexec` before deployment

## Testing and Validation

### Unit Tests

The solution includes test infrastructure to validate the fixer utility:

```bash
# Generate test models
python tools/onnx/test_remove_convtranspose_quantization.py

# Run fixer on test models
python tools/onnx/remove_convtranspose_quantization.py \
    --input /tmp/tensorrt_test_models/model_with_quantized_convtranspose.onnx \
    --output /tmp/tensorrt_test_models/fixed_model.onnx \
    --verbose
```

### Integration Tests

For real-world validation:

1. Test with actual user models (e.g., DPUNet from issue #4658)
2. Verify engine builds successfully
3. Compare inference accuracy
4. Measure performance impact

## Performance Considerations

### Impact of Workarounds

| Workaround | Model Size | Inference Speed | Accuracy | Ease of Use |
|------------|-----------|-----------------|----------|-------------|
| Remove Quantization (Tool) | Larger | Slower | Same | ⭐⭐⭐⭐⭐ |
| Use FP16 | Medium | Fast | Same | ⭐⭐⭐⭐⭐ |
| Replace ConvTranspose | Same | Similar | ~Same | ⭐⭐⭐ |
| Selective Quantization | Medium | Fast | Same | ⭐⭐⭐⭐ |

**Recommendation**: Use the automated tool for quick fixes, but consider selective quantization or FP16 for production deployments.

## Future Improvements

### Short-term (Parser Level)

1. ✅ Add detection and warning messages (Implemented)
2. ✅ Provide automated fixing tool (Implemented)
3. ✅ Comprehensive documentation (Implemented)
4. ⏳ Add parser flag to automatically skip ConvTranspose quantization
5. ⏳ Improve error messages with actionable suggestions

### Long-term (TensorRT Core)

These require NVIDIA TensorRT team implementation:

1. Implement missing INT8 kernels for ConvTranspose
2. Add automatic fallback to FP16 for unsupported quantized operations
3. Improve tactic selection to handle edge cases
4. Better error reporting during engine building

## Related Issues and References

### GitHub Issues
- [#4658](https://github.com/NVIDIA/TensorRT/issues/4658) - Current issue (RTX 3060 Ti, TensorRT 10.8.0)
- [#4028](https://github.com/NVIDIA/TensorRT/issues/4028) - Similar issue (RTX A6000, TensorRT 10.0.1)
- [#1934](https://github.com/NVIDIA/TensorRT/issues/1934) - Grouped quantized transposed convolution
- [#1519](https://github.com/NVIDIA/TensorRT/issues/1519) - TensorRT 8 quantized model build failure

### Documentation
- [TensorRT Developer Guide - INT8 Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [ONNX Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)

## Support and Feedback

### Getting Help

1. **Check Documentation**: Review `documents/quantized_convtranspose_issue.md`
2. **Use the Tool**: Try the automated fixer utility
3. **Community Support**: Post on [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
4. **Report Issues**: Open GitHub issues with detailed information

### Providing Feedback

If you encounter issues with the solution:

1. Provide your TensorRT version and GPU model
2. Share the ONNX model structure (use `--check-only` mode)
3. Include full error logs with `--verbose` flag
4. Describe any workarounds you've tried

## Conclusion

While this is a known limitation in TensorRT's INT8 kernel implementations, the provided solution offers:

- ✅ **Immediate Relief**: Automated tool to fix affected models
- ✅ **Clear Guidance**: Comprehensive documentation and best practices
- ✅ **Early Detection**: Parser warnings to catch issues early
- ✅ **Multiple Options**: Five different workarounds for various scenarios

Users can now successfully deploy quantized models with ConvTranspose layers by applying the appropriate workaround for their use case.

---

**Document Version**: 1.0  
**Last Updated**: December 8, 2025  
**Maintainer**: TensorRT OSS Team
