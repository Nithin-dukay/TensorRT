# Technical Analysis: GitHub Issue #4647

## Executive Summary

This document provides a detailed technical analysis of the numerical accuracy issues observed when converting PyTorch models with Scaled Dot Product Attention (SDPA) to TensorRT via ONNX.

## Problem Statement

### Observed Behavior

When comparing ONNX Runtime and TensorRT inference outputs for SDPA models:

**FP32 Precision:**
- Maximum absolute difference: 257.55
- Maximum relative difference: 1.7841e+07
- Error distribution: Widespread across output tensor

**BF16 Precision:**
- Maximum absolute difference: 73.42 (variable)
- Maximum relative difference: 1.8111e+05
- Behavior: Non-deterministic, sometimes small, sometimes large

### Test Configuration

- **Model**: PyTorch SDPA with Linear projection
- **Input Shape**: (8, 1, 16, 1008, 72) - [grid_t, batch_size, num_heads, grid_hw, head_dim]
- **TensorRT Version**: 10.13.3.9
- **CUDA Version**: 13.0
- **GPU**: NVIDIA L20
- **Docker Image**: nvcr.io/nvidia/tensorrt:25.10-py3

## Root Cause Analysis

### 1. Layer Fusion in TensorRT

TensorRT's optimization pipeline aggressively fuses operations to improve performance. For SDPA, this typically includes:

```
Query/Key/Value Processing → MatMul → Scale → Softmax → MatMul → Reshape → Linear
```

The fusion creates a single kernel that:
- Reduces memory bandwidth requirements
- Minimizes kernel launch overhead
- Enables better instruction-level parallelism

However, this fusion can introduce numerical instabilities:

#### Issue 1: Intermediate Precision Loss

When operations are fused, intermediate results may be stored in lower precision:
- FP32 inputs → FP16 intermediate → FP32 output
- Accumulation errors compound through the attention mechanism
- Softmax normalization amplifies small errors

#### Issue 2: Different Computation Order

Fused kernels may reorder operations for efficiency:
```python
# ONNX Runtime (sequential):
scores = Q @ K.T / sqrt(d_k)
probs = softmax(scores)
output = probs @ V

# TensorRT (fused, potentially reordered):
output = fused_attention_kernel(Q, K, V, scale)
```

Different computation orders lead to different rounding errors due to floating-point non-associativity.

#### Issue 3: Reshape Operation Placement

The `/Reshape_6_output_0` tensor is critical because it sits at the boundary between:
- Attention computation (multi-head format)
- Linear projection (flattened format)

When this reshape is fused with surrounding operations, TensorRT may:
- Use different memory layouts
- Apply different tiling strategies
- Introduce additional transpose operations

### 2. BF16 Precision Characteristics

BF16 (Brain Float 16) has:
- 8-bit exponent (same as FP32)
- 7-bit mantissa (vs 23-bit in FP32)
- Better dynamic range than FP16
- Lower precision than FP16 for small numbers

In SDPA, this causes issues:
```python
# Attention scores can have large dynamic range
scores = Q @ K.T  # Range: [-1000, 1000]
scores = scores / sqrt(d_k)  # Scale factor: ~0.118

# Softmax requires high precision for stability
exp_scores = exp(scores - max(scores))  # BF16 loses precision here
probs = exp_scores / sum(exp_scores)    # Normalization errors accumulate
```

### 3. Dynamic Shape Handling

The model uses dynamic shapes:
```python
dynamic_axes={
    'query': {0: 'grid_t', 1: 'batch_size', 3: 'grid_hw'},
    ...
}
```

TensorRT's optimization profile:
- Min: [1, 1, 16, 4, 72]
- Opt: [1, 1, 16, 4, 72]
- Max: [8, 1, 16, 1008, 72]

The large range (4 to 1008 for grid_hw) forces TensorRT to:
- Use generic kernels instead of specialized ones
- Apply conservative fusion strategies
- Handle edge cases that may have numerical issues

## Detailed Error Analysis

### Error Distribution

From the polygraphy output:

```
Absolute Difference Stats:
  mean=37.626, std-dev=28.434
  median=31.813
  min=0, max=257.55
  p90=77.559, p95=92.425, p99=121.51
```

This distribution indicates:
1. **Systematic bias**: Non-zero mean suggests consistent error direction
2. **High variance**: Large std-dev indicates error is not uniform
3. **Heavy tail**: p99 >> median suggests outliers in specific regions

### Spatial Error Pattern

Errors are not uniformly distributed:
```
max=257.55 at (3266, 476)  # Specific location in output tensor
```

This suggests:
- Certain attention patterns are more problematic
- Specific head/position combinations accumulate more error
- May be related to input value ranges or attention weights

### Workaround Effectiveness

Adding `--mark-debug /Reshape_6_output_0`:

**Before:**
- Max abs diff: 257.55
- Max rel diff: 1.7841e+07

**After:**
- Max abs diff: 0.00010681
- Max rel diff: 7.3592

**Improvement:** ~2.4 million times better!

This confirms that the reshape operation is a critical fusion boundary.

## Solutions

### Solution 1: Explicit Operations (Recommended)

**Implementation:**
```python
# Instead of F.scaled_dot_product_attention
attn_scores = torch.matmul(query, key.transpose(-2, -1))
attn_scores = attn_scores * scale_factor
attn_probs = F.softmax(attn_scores, dim=-1)
attn_output = torch.matmul(attn_probs, value)
```

**Advantages:**
- Full control over operation order
- Explicit intermediate tensors prevent aggressive fusion
- Better numerical stability
- Easier to debug

**Disadvantages:**
- Slightly more verbose code
- May miss some PyTorch optimizations

**Performance Impact:** Minimal (< 5% in most cases)

### Solution 2: Debug Tensor Marking

**Implementation:**
```bash
--mark-debug /Reshape_6_output_0 \
--mark-debug /MatMul_output_0 \
--mark-debug /Softmax_output_0
```

**Advantages:**
- No code changes required
- Can be applied selectively
- Easy to experiment with

**Disadvantages:**
- Requires identifying problematic tensors
- May need different tensors for different models
- Not portable across model versions

**Performance Impact:** Moderate (10-20% depending on marked tensors)

### Solution 3: Strict Type Configuration

**Implementation:**
```python
config.set_flag(trt.BuilderFlag.STRICT_TYPES)
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
```

**Advantages:**
- Prevents implicit type conversions
- More predictable behavior
- Better for mixed-precision models

**Disadvantages:**
- May reduce optimization opportunities
- Can increase memory usage
- Requires careful layer-wise precision specification

**Performance Impact:** Variable (0-30% depending on model)

### Solution 4: Increased Precision

**Implementation:**
```python
# Use FP32 for attention layers
for layer in attention_layers:
    layer.precision = trt.DataType.FLOAT

# Or enable TF32
config.set_flag(trt.BuilderFlag.TF32)
```

**Advantages:**
- Best accuracy
- Simple to implement
- Minimal code changes

**Disadvantages:**
- Increased memory usage
- Slower inference
- May not be feasible for large models

**Performance Impact:** Significant (30-50% slower for FP32)

## Recommendations

### For Development/Validation
1. Use explicit operations export
2. Validate with FP32 precision
3. Use strict tolerances (abs=1e-5, rel=1e-5)

### For Production
1. Use explicit operations export
2. Test with representative data
3. Use application-appropriate tolerances
4. Profile both accuracy and performance
5. Consider mixed precision (FP32 attention, FP16/BF16 elsewhere)

### For Debugging
1. Use polygraphy with --verbose
2. Mark intermediate tensors as debug outputs
3. Compare layer-by-layer outputs
4. Use --trt-outputs to inspect specific layers

## Testing Methodology

### Validation Pipeline

```bash
# 1. Export with explicit ops
python export_sdpa_model.py --explicit-ops --output model.onnx

# 2. Validate accuracy
python validate_sdpa_accuracy.py \
    --onnx-model model.onnx \
    --precision fp32 \
    --tolerance abs=1e-3,rel=1e-3

# 3. Profile performance
trtexec --onnx=model.onnx \
    --shapes=query:8x1x16x1008x72,key:8x1x16x1008x72,value:8x1x16x1008x72 \
    --dumpProfile

# 4. Test with real data
python test_with_real_data.py --model model.onnx --data validation_set.npz
```

### Acceptance Criteria

| Metric | Threshold | Rationale |
|--------|-----------|-----------|
| Max abs diff | < 1e-3 | Acceptable for most vision tasks |
| Max rel diff | < 1e-2 | 1% relative error is reasonable |
| Mean abs diff | < 1e-4 | Average error should be much smaller |
| Mismatch rate | < 1% | Most elements should match closely |

## Future Work

1. **TensorRT Enhancement**: Request NVIDIA to improve SDPA fusion accuracy
2. **ONNX Operator**: Propose dedicated SDPA operator in ONNX
3. **Automatic Detection**: Tool to identify problematic fusion patterns
4. **Precision Analysis**: Layer-wise precision profiling tool

## References

1. TensorRT Best Practices: https://docs.nvidia.com/deeplearning/tensorrt/best-practices/
2. ONNX-TensorRT: https://github.com/onnx/onnx-tensorrt
3. PyTorch SDPA: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
4. Floating Point Arithmetic: "What Every Computer Scientist Should Know About Floating-Point Arithmetic"

## Appendix: Reproduction Steps

See `reproduce_issue.py` for exact reproduction of the reported issue.

## Contact

For questions or issues, please refer to:
- GitHub Issue: #4647
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
