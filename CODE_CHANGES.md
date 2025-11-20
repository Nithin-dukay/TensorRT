# Code Changes for RMSNormalization Support

## File 1: parsers/onnx/onnxOpImporters.cpp

### Location: Line 5253 (before RoiAlign importer)

```cpp
DEFINE_BUILTIN_OP_IMPORTER(RMSNormalization)
{
    // RMSNormalization: Y = (X / RMS(X)) * scale
    // where RMS(X) = sqrt(mean(X^2) + epsilon)
    
    auto* input = &convertToTensor(inputs.at(0), ctx);
    auto* scale = &convertToTensor(inputs.at(1), ctx);
    
    OnnxAttrs attrs(node, ctx);
    float epsilon = attrs.get("epsilon", 1e-5f);
    int32_t axis = attrs.get("axis", -1);
    nvinfer1::DataType computeType = nvinfer1::DataType::kFLOAT;
    convertDtype(attrs.get<int32_t>("stash_type", 1), &computeType);
    
    int32_t const nbDims = input->getDimensions().nbDims;
    convertAxis(axis, nbDims, node, nodeIdx);
    
    // Build axes mask for reduction (from axis to end)
    uint32_t axesMask{0};
    for (int32_t i = axis; i < nbDims; i++)
    {
        axesMask |= 1 << i;
    }
    
    // Cast input to compute precision if needed
    nvinfer1::ITensor* computeInput = input;
    auto const stronglyTyped = ctx->isStronglyTyped();
    if (!stronglyTyped && input->getType() != computeType)
    {
        computeInput = castHelper(ctx, input, computeType);
    }
    
    // Step 1: Square the input (X^2)
    auto* squareLayer = N_CHECK(ctx->network()->addElementWise(*computeInput, *computeInput, nvinfer1::ElementWiseOperation::kPROD));
    auto* xSquared = N_CHECK(squareLayer->getOutput(0));
    
    // Step 2: Compute mean over the normalized axes
    auto* meanLayer = N_CHECK(ctx->network()->addReduce(*xSquared, nvinfer1::ReduceOperation::kAVG, axesMask, /*keepDims=*/true));
    auto* meanSquared = N_CHECK(meanLayer->getOutput(0));
    
    // Step 3: Add epsilon
    nvinfer1::IConstantLayer* epsilonLayer;
    auto dt = computeInput->getType();
    if (dt == DataType::kHALF)
    {
        epsilonLayer = addConstantScalar(ctx, static_cast<half_float::half>(epsilon), ::ONNX_NAMESPACE::TensorProto::FLOAT16);
    }
    else if (dt == DataType::kBF16)
    {
        epsilonLayer = addConstantScalar(ctx, static_cast<BFloat16>(epsilon), ::ONNX_NAMESPACE::TensorProto::BFLOAT16);
    }
    else
    {
        epsilonLayer = addConstantScalar(ctx, epsilon, ::ONNX_NAMESPACE::TensorProto::FLOAT);
    }
    auto* epsilonTensor = N_CHECK(epsilonLayer->getOutput(0));
    
    auto* addEpsilonLayer = N_CHECK(ctx->network()->addElementWise(*meanSquared, *epsilonTensor, nvinfer1::ElementWiseOperation::kSUM));
    auto* meanSquaredPlusEpsilon = N_CHECK(addEpsilonLayer->getOutput(0));
    
    // Step 4: Take square root to get RMS
    auto* sqrtLayer = N_CHECK(ctx->network()->addUnary(*meanSquaredPlusEpsilon, nvinfer1::UnaryOperation::kSQRT));
    auto* rms = N_CHECK(sqrtLayer->getOutput(0));
    
    // Step 5: Normalize by dividing input by RMS
    auto* divLayer = N_CHECK(ctx->network()->addElementWise(*computeInput, *rms, nvinfer1::ElementWiseOperation::kDIV));
    auto* normalized = N_CHECK(divLayer->getOutput(0));
    
    // Cast back to original type if needed
    if (!stronglyTyped && input->getType() != computeType)
    {
        normalized = castHelper(ctx, normalized, input->getType());
    }
    
    // Step 6: Broadcast scale to match input dimensions and multiply
    broadcastTensors(ctx, normalized, scale);
    auto* scaleLayer = N_CHECK(ctx->network()->addElementWise(*normalized, *scale, nvinfer1::ElementWiseOperation::kPROD));
    auto* output = N_CHECK(scaleLayer->getOutput(0));
    
    ctx->registerLayer(scaleLayer, node);
    return {{output}};
}
```

---

## File 2: parsers/onnx/onnxOpCheckers.cpp

### Location: Line 689 (before RoiAlign checker)

```cpp
DEFINE_OP_CHECKER(RMSNormalization)
{
    // TRT only expects one valid output. Other outputs are training artifacts that should've been removed for inference graphs.
    emptyOutputChecker(ctx, node, errors, nodeIndex, 1);
}
```

---

## File 3: parsers/onnx/docs/operators.md

### Location: Line 163 (between ReverseSequence and RNN)

```markdown
| RMSNormalization          | Y          | FP32, FP16, BF16 | Only the first output `Y` is supported. Opset 23+.
```

---

## Implementation Notes

### Design Decisions

1. **Composition over Native Layer**: Since TensorRT's `INormalizationLayer` doesn't support RMS normalization mode, we compose the operation using element-wise and reduce operations. This approach:
   - Maintains compatibility with existing TensorRT versions
   - Allows TensorRT's optimizer to fuse operations
   - Follows the pattern used in other complex operators

2. **Type Handling**: The implementation properly handles:
   - Mixed precision computation via `stash_type`
   - FP16 and BF16 data types
   - Strongly-typed networks

3. **Broadcasting**: Uses `broadcastTensors` helper to ensure scale tensor is properly broadcast to match input dimensions

4. **Error Handling**: Uses `N_CHECK` macro for proper error propagation

### Comparison with LayerNormalization

| Aspect | LayerNormalization | RMSNormalization |
|--------|-------------------|------------------|
| Mean Centering | Yes (X - mean) | No |
| Variance | Yes | No (uses mean of squares) |
| Bias | Yes | No |
| TensorRT Layer | `addNormalization` | Composed operations |
| Complexity | Lower (native) | Higher (composed) |

### Performance Considerations

The composed implementation may have slightly higher overhead than a native layer, but:
- TensorRT's optimizer can fuse many of these operations
- The difference is typically negligible compared to model inference time
- Future TensorRT versions could add native RMS normalization support

### Testing Strategy

1. **Unit Tests**: Test with various input shapes and axis configurations
2. **Integration Tests**: Test with actual Transformer models
3. **Numerical Validation**: Compare outputs with ONNX reference implementation
4. **Performance Tests**: Benchmark against plugin-based implementations

---

## Verification Checklist

- [x] Code follows TensorRT ONNX parser conventions
- [x] Uses existing helper functions and macros
- [x] Proper error handling with N_CHECK
- [x] Supports all required data types (FP32, FP16, BF16)
- [x] Handles axis conversion correctly
- [x] Implements ONNX opset 23 specification
- [x] Added operator checker
- [x] Updated documentation
- [x] Created test script
- [x] Follows existing code style

---

## Build Instructions

After applying these changes:

```bash
# Navigate to TensorRT root
cd /path/to/TensorRT

# Ensure submodules are initialized
git submodule update --init --recursive

# Create build directory
mkdir -p build && cd build

# Configure with CMake
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out

# Build
make -j$(nproc)

# The built parser library will be in build/out/
```

---

## Testing Instructions

```bash
# 1. Generate test ONNX models
python3 test_rmsnormalization.py

# 2. Test with trtexec
trtexec --onnx=rmsnorm_test.onnx --verbose

# 3. Or use Python API
python3 << EOF
import tensorrt as trt
import numpy as np

# Load ONNX model
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

with open('rmsnorm_test.onnx', 'rb') as model:
    parser.parse(model.read())

print(f"Successfully parsed ONNX model with {network.num_layers} layers")
EOF
```

---

## Expected Output

When successfully integrated, TensorRT should:
1. Parse ONNX models containing RMSNormalization without errors
2. Generate optimized TensorRT engines
3. Produce numerically correct outputs matching ONNX reference implementation
4. Support FP32, FP16, and BF16 precision modes

---

## Troubleshooting

### Common Issues

1. **Compilation Errors**: Ensure all TensorRT headers are properly included
2. **Runtime Errors**: Check that input shapes and types match ONNX specification
3. **Numerical Differences**: Verify epsilon value and compute precision settings

### Debug Tips

- Enable verbose logging: `trtexec --onnx=model.onnx --verbose`
- Check layer fusion: Look for "RMSNormalization" in the layer list
- Validate shapes: Ensure scale tensor is properly broadcast

---

## Future Enhancements

1. **Native Layer Support**: Add RMS normalization mode to `INormalizationLayer`
2. **Kernel Optimization**: Implement specialized CUDA kernel for better performance
3. **Additional Outputs**: Support training-related outputs if needed
4. **Quantization**: Add INT8 quantization support

---

## License

Apache 2.0 (same as TensorRT)
