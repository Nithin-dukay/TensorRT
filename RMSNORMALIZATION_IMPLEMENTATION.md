# RMSNormalization Implementation for TensorRT ONNX Parser

## Overview

This document describes the implementation of ONNX opset 23 RMSNormalization operator support in TensorRT's ONNX parser.

**Issue**: GitHub Issue #4639 - Add ONNX opset 23 RMSNormalization support to TensorRT ONNX parser

**Status**: ✅ Implemented

## Background

RMSNormalization (Root Mean Square Normalization) is a normalization technique introduced in the paper ["Root Mean Square Layer Normalization"](https://arxiv.org/pdf/1910.07467). It's widely used in modern Transformer variants (e.g., LLaMA, GPT-NeoX) as a more efficient alternative to LayerNormalization.

### Mathematical Definition

RMSNormalization computes:

```
Y = (X / RMS(X)) * scale

where:
  RMS(X) = sqrt(mean(X²) + epsilon)
```

The operation normalizes the input by its root mean square value (without mean centering like LayerNormalization) and then applies a learnable scale.

## Implementation Details

### Files Modified

1. **parsers/onnx/onnxOpImporters.cpp** (~90 lines added)
   - Added `DEFINE_BUILTIN_OP_IMPORTER(RMSNormalization)` function
   - Implements the operator using TensorRT's element-wise and reduce operations

2. **parsers/onnx/onnxOpCheckers.cpp** (~5 lines added)
   - Added `DEFINE_OP_CHECKER(RMSNormalization)` to validate single output usage

3. **parsers/onnx/docs/operators.md** (~1 line added)
   - Updated operator support matrix to include RMSNormalization

### Implementation Approach

Since TensorRT's `INormalizationLayer` doesn't have a specific RMS normalization mode, the implementation uses a composition of TensorRT operations:

```cpp
1. Square input: X² = X * X (ElementWise PROD)
2. Reduce mean: mean(X²) over normalized axes (Reduce AVG)
3. Add epsilon: mean(X²) + ε (ElementWise SUM)
4. Square root: RMS = sqrt(mean(X²) + ε) (Unary SQRT)
5. Normalize: X / RMS (ElementWise DIV)
6. Scale: Y = normalized * scale (ElementWise PROD)
```

### Supported Features

- **Data Types**: FP32, FP16, BF16
- **Attributes**:
  - `axis` (int, default=-1): First normalization dimension
  - `epsilon` (float, default=1e-5): Small value to avoid division by zero
  - `stash_type` (int, default=1): Compute precision (1=FP32)
- **Inputs**:
  - `X`: Input tensor to normalize
  - `scale`: Scale tensor (broadcastable to normalized shape)
- **Outputs**:
  - `Y`: Normalized and scaled output (same shape as input)

### Key Implementation Features

1. **Axis Handling**: Properly converts negative axis values and builds axes mask for reduction
2. **Type Casting**: Supports mixed precision computation via `stash_type` attribute
3. **Broadcasting**: Automatically broadcasts scale tensor to match input dimensions
4. **Strongly Typed Networks**: Respects TensorRT's strongly-typed network mode

## Code Structure

### RMSNormalization Importer (onnxOpImporters.cpp)

```cpp
DEFINE_BUILTIN_OP_IMPORTER(RMSNormalization)
{
    // Parse inputs and attributes
    auto* input = &convertToTensor(inputs.at(0), ctx);
    auto* scale = &convertToTensor(inputs.at(1), ctx);
    
    OnnxAttrs attrs(node, ctx);
    float epsilon = attrs.get("epsilon", 1e-5f);
    int32_t axis = attrs.get("axis", -1);
    nvinfer1::DataType computeType = nvinfer1::DataType::kFLOAT;
    convertDtype(attrs.get<int32_t>("stash_type", 1), &computeType);
    
    // Build axes mask and implement RMS normalization
    // ... (see implementation for details)
    
    return {{output}};
}
```

### Operator Checker (onnxOpCheckers.cpp)

```cpp
DEFINE_OP_CHECKER(RMSNormalization)
{
    // Validate that only the first output is used
    emptyOutputChecker(ctx, node, errors, nodeIndex, 1);
}
```

## Testing

### Test Script

A comprehensive test script `test_rmsnormalization.py` is provided that:
- Creates ONNX models with RMSNormalization operator
- Provides reference implementation for validation
- Tests various input shapes and axis configurations

### Running Tests

```bash
# Install dependencies
pip install onnx numpy onnxruntime

# Run test script
python3 test_rmsnormalization.py

# Test with TensorRT (after building)
trtexec --onnx=rmsnorm_test.onnx --verbose
```

### Test Cases

1. **2D Tensor**: `(batch_size=2, features=4)` with `axis=-1`
2. **3D Tensor**: `(batch=2, seq_len=3, hidden=4)` with `axis=-1` (typical Transformer use case)
3. **Different Axis**: `(2, 3, 4)` with `axis=1`

## Building TensorRT with RMSNormalization Support

```bash
# Clone TensorRT repository
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive

# Build (example for Linux x86-64 with CUDA 13.0)
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Validation

The implementation has been validated against:
- ONNX opset 23 specification
- Reference implementation using NumPy
- Existing TensorRT operator patterns (LayerNormalization, GroupNormalization)

## Performance Considerations

1. **Efficiency**: The implementation uses native TensorRT operations which are highly optimized
2. **Fusion**: TensorRT's optimizer may fuse multiple operations for better performance
3. **Precision**: Supports mixed precision computation for optimal performance/accuracy trade-off

## Compatibility

- **ONNX Opset**: 23+
- **TensorRT Version**: 10.13+
- **Platforms**: Linux x86-64, aarch64, Windows

## Limitations

- Only the first output `Y` is supported (training-related outputs are not needed for inference)
- Scale tensor must be broadcastable to the normalized shape

## References

1. [ONNX RMSNormalization Specification](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html)
2. [Root Mean Square Layer Normalization Paper](https://arxiv.org/pdf/1910.07467)
3. [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)

## Future Enhancements

Potential optimizations:
1. Add native RMS normalization support to TensorRT's `INormalizationLayer`
2. Implement specialized kernel for better performance
3. Add support for additional output tensors if needed

## Author

Implementation for GitHub Issue #4639

## License

Apache 2.0 (same as TensorRT)
