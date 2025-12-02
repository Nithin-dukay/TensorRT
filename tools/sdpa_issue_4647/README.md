# GitHub Issue #4647: ONNX and TensorRT Output Differences for SDPA

## Issue Summary

When converting PyTorch models with Scaled Dot Product Attention (SDPA) to ONNX and then to TensorRT, significant numerical differences are observed between ONNX Runtime and TensorRT inference outputs.

## Root Cause Analysis

The issue stems from aggressive layer fusion optimizations in TensorRT that can introduce numerical instabilities in the SDPA computation path. Specifically:

1. **Layer Fusion**: TensorRT aggressively fuses operations in the attention mechanism (MatMul, Softmax, etc.) which can lead to different numerical precision characteristics compared to ONNX Runtime's sequential execution.

2. **Precision Handling**: 
   - In FP32 mode: Large absolute differences (abs=257.55) suggest accumulation errors in fused kernels
   - In BF16 mode: Variable differences indicate precision loss during intermediate computations

3. **Reshape Operations**: The workaround of marking `/Reshape_6_output_0` as a debug tensor prevents certain fusions, which improves accuracy but at the cost of performance.

## Affected Scenarios

- Models using `F.scaled_dot_product_attention` from PyTorch
- Multi-head attention mechanisms with dynamic shapes
- Both FP32 and BF16 precision modes
- TensorRT 10.13.3.9 with CUDA 13.0

## Solutions and Workarounds

### Solution 1: Disable Aggressive Fusion (Recommended for Accuracy)

Use the `--mark-debug` flag to prevent problematic layer fusions:

```bash
polygraphy run ./sdpa_visal.onnx \
  --model-type onnx \
  --onnxrt \
  --trt \
  --validate \
  --mark-debug /Reshape_6_output_0 \
  --mark-debug /MatMul_output_0 \
  --mark-debug /Softmax_output_0 \
  ...
```

### Solution 2: Use Stricter Builder Configuration

Configure TensorRT builder with stricter optimization settings:

```python
import tensorrt as trt

config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.STRICT_TYPES)
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
```

### Solution 3: Increase Numerical Precision

For critical applications, use FP32 precision or enable TF32:

```python
# Enable TF32 for better accuracy with minor performance impact
config.set_flag(trt.BuilderFlag.TF32)
```

### Solution 4: Export with Explicit Operations

Modify the PyTorch export to use explicit operations instead of `F.scaled_dot_product_attention`:

```python
# Instead of:
# attn_output = F.scaled_dot_product_attention(query, key, value, ...)

# Use explicit implementation:
attn_scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
attn_probs = torch.softmax(attn_scores, dim=-1)
attn_output = torch.matmul(attn_probs, value)
```

## Validation Script

Use the provided validation script to test your model:

```bash
python tools/sdpa_issue_4647/validate_sdpa_accuracy.py \
  --onnx-model sdpa_visal.onnx \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
  --tolerance abs=1e-3,rel=1e-3
```

## Best Practices

1. **Always validate accuracy** after ONNX to TensorRT conversion for attention-based models
2. **Use appropriate tolerances** based on your application requirements
3. **Profile both accuracy and performance** when applying workarounds
4. **Consider using FP32** for the attention layers while keeping other layers in lower precision
5. **Test with representative input data** that covers your expected input distribution

## Performance Impact

| Configuration | Accuracy | Performance | Recommendation |
|--------------|----------|-------------|----------------|
| Default (with fusion) | Poor | Best | Not recommended |
| With --mark-debug | Good | Moderate | Recommended for accuracy-critical apps |
| FP32 only | Best | Slower | Recommended for validation |
| Explicit ops export | Good | Good | Recommended for production |

## Related Issues

- TensorRT layer fusion with attention mechanisms
- BF16 precision handling in fused kernels
- Dynamic shape handling in attention operations

## References

- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [ONNX Operator Compatibility](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)
- PyTorch SDPA Documentation
