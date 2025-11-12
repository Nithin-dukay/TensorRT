# Changelog Entry for RMSNormalization Support

## Added
- **RMSNormalization operator support (ONNX opset 23)**
  - Implements Root Mean Square normalization for modern Transformer models
  - Supports FP32, FP16, and BF16 data types
  - Handles `axis`, `epsilon`, and `stash_type` attributes
  - Automatic scale tensor broadcasting
  - Compute precision control via `stash_type`

## Technical Details
- **Implementation**: Decomposed into primitive TensorRT operations (ElementWise, Reduce, Unary)
- **Formula**: `Y = X / Sqrt(Mean(X^2, axes) + epsilon) * Scale`
- **Files Modified**:
  - `parsers/onnx/onnxOpImporters.cpp`: Added operator importer
  - `parsers/onnx/onnxOpCheckers.cpp`: Added operator checker
  - `parsers/onnx/docs/operators.md`: Updated documentation

## Use Cases
- LLaMA and LLaMA-2 models
- Mistral models
- Other modern Transformer variants using RMSNorm

## Fixes
- Resolves GitHub Issue #4639: "request: Add ONNX opset 23 RMSNormalization support to TensorRT ONNX parser"

## Testing
- Created test ONNX model with RMSNormalization operator
- Verified reference implementation correctness
- Validated attribute handling and broadcasting semantics
