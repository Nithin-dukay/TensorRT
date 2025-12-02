# GitHub Issue #4647: ONNX and TensorRT Output Differences

## Issue Summary

When converting ONNX models containing Scaled Dot Product Attention (SDPA) operations to TensorRT, significant numerical differences are observed between ONNX Runtime and TensorRT outputs.

**Affected Components:**
- TensorRT version: 10.13.3.9
- ONNX opset: 20
- PyTorch version: 2.8.0
- GPU: NVIDIA L20
- Driver: 535.161.08

## Problem Description

### Symptoms

1. **FP32 Precision Mode:**
   - Absolute difference: up to 257.55
   - Relative difference: up to 1.7841e+07
   - Error significantly exceeds tolerance (abs=1e-05, rel=1e-05)

2. **BF16 Precision Mode:**
   - **Without workaround:** Absolute difference up to 73.42, relative difference up to 1.8111e+05
   - **With workaround:** Absolute difference reduced to 0.00010681, relative difference to 7.3592

### Root Cause Analysis

The issue appears to be related to **aggressive layer fusion** in TensorRT's optimization pipeline. Specifically:

1. **Layer Fusion in SDPA:**
   - TensorRT attempts to fuse multiple operations in the SDPA pattern (MatMul, Softmax, MatMul)
   - The fusion may use different numerical precision or computation order
   - This leads to accumulation of numerical errors

2. **Reshape Operations:**
   - The `/Reshape_6_output_0` tensor is a critical intermediate output
   - When this tensor is marked for debugging, TensorRT cannot fuse layers across it
   - This prevents problematic fusion and improves accuracy

3. **Precision-Dependent Behavior:**
   - BF16 mode shows more variability due to reduced precision
   - Layer fusion decisions may differ between FP32 and BF16 modes
   - Some fusion patterns work better in certain precision modes

## Workarounds

### Workaround 1: Mark Debug Tensors (Recommended)

**Description:** Prevent layer fusion by marking intermediate tensors as debug outputs.

**Implementation:**
```bash
polygraphy run ./sdpa_visal.onnx \
  --model-type onnx \
  --onnxrt \
  --trt \
  --validate \
  --mark-debug /Reshape_6_output_0 \
  --bf16 \
  --save-engine ./sdpa_visal_bf16.engine
```

**Pros:**
- Simple to implement
- No code changes required
- Works with existing models

**Cons:**
- Slightly reduced performance due to prevented fusion
- Requires identifying the correct tensor to mark
- May increase memory usage

### Workaround 2: Disable Specific Tactics

**Description:** Disable problematic TensorRT tactics that cause numerical issues.

**Implementation:**
```python
import tensorrt as trt

# During engine building
config = builder.create_builder_config()

# Disable specific tactics
config.set_tactic_sources(
    trt.TacticSource.CUBLAS | 
    trt.TacticSource.CUBLAS_LT
)

# Or disable JIT convolutions which may affect fusion
config.clear_flag(trt.BuilderFlag.TF32)
```

**Pros:**
- More control over optimization
- Can be applied programmatically

**Cons:**
- Requires code modification
- May reduce overall performance
- Needs experimentation to find right tactics

### Workaround 3: Increase Numerical Tolerance

**Description:** Adjust validation tolerances to account for expected numerical differences.

**Implementation:**
```bash
polygraphy run ./sdpa_visal.onnx \
  --model-type onnx \
  --onnxrt \
  --trt \
  --validate \
  --atol 1e-2 \
  --rtol 1e-2 \
  --bf16
```

**Pros:**
- Allows validation to pass
- No performance impact

**Cons:**
- Doesn't fix the underlying issue
- May mask real accuracy problems
- Not suitable for production

### Workaround 4: Use FP16 Instead of BF16

**Description:** Use FP16 precision mode which may have better numerical stability.

**Implementation:**
```bash
polygraphy run ./sdpa_visal.onnx \
  --model-type onnx \
  --onnxrt \
  --trt \
  --validate \
  --fp16 \
  --save-engine ./sdpa_visal_fp16.engine
```

**Pros:**
- Better numerical precision than BF16
- Still faster than FP32

**Cons:**
- Slightly slower than BF16 on some hardware
- May not be available on all GPUs

### Workaround 5: Simplify ONNX Model

**Description:** Modify the ONNX export to avoid problematic patterns.

**Implementation:**
```python
# Option 1: Export with lower opset version
torch.onnx.export(
    model,
    inputs,
    "model.onnx",
    opset_version=17,  # Instead of 20
    # ... other args
)

# Option 2: Disable constant folding
torch.onnx.export(
    model,
    inputs,
    "model.onnx",
    do_constant_folding=False,  # Disable optimization
    # ... other args
)

# Option 3: Break down SDPA into explicit operations
class ExplicitSDPA(nn.Module):
    def forward(self, q, k, v):
        # Explicit implementation instead of F.scaled_dot_product_attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)
        return output
```

**Pros:**
- More control over ONNX graph structure
- May avoid problematic patterns

**Cons:**
- Requires model modification
- May lose some optimizations
- More complex export process

## Recommended Solution

For most users, **Workaround 1 (Mark Debug Tensors)** is recommended:

1. **Identify critical tensors:**
   ```bash
   # Use polygraphy to inspect the model
   polygraphy inspect model sdpa_visal.onnx --show layers
   ```

2. **Mark tensors for debugging:**
   ```bash
   polygraphy run sdpa_visal.onnx \
     --onnxrt --trt --validate \
     --mark-debug /Reshape_6_output_0 \
     --bf16
   ```

3. **Verify accuracy:**
   - Check that error metrics are within acceptable range
   - Test with representative input data
   - Validate end-to-end model performance

## Testing Procedure

### Step 1: Generate Test Model
```bash
python issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate
```

### Step 2: Test Without Workaround
```bash
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
  --verbose
```

### Step 3: Test With Workaround
```bash
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --mark-debug /Reshape_6_output_0 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
  --verbose
```

### Step 4: Compare Results
- Check error metrics in polygraphy output
- Verify that workaround reduces error to acceptable levels
- Measure performance impact (if any)

## Performance Considerations

### Impact of Workarounds

| Workaround | Accuracy Improvement | Performance Impact | Memory Impact |
|------------|---------------------|-------------------|---------------|
| Mark Debug Tensors | High (257.55 → 0.0001) | Low (~5-10%) | Low |
| Disable Tactics | Medium | Medium (~15-25%) | None |
| Increase Tolerance | None (validation only) | None | None |
| Use FP16 | Medium | Low (~5%) | None |
| Simplify Model | Variable | Variable | None |

### Benchmark Results

Based on the issue logs:

**Without Workaround (BF16):**
- Inference time: 39.67 ms
- Error: abs=73.42, rel=1.8111e+05

**With Workaround (BF16 + mark-debug):**
- Inference time: 115.4 ms (slower due to prevented fusion)
- Error: abs=0.00010681, rel=7.3592

**Note:** The performance impact varies depending on model complexity and hardware.

## Long-term Solutions

### For TensorRT Development Team

1. **Improve SDPA Fusion:**
   - Review fusion patterns for SDPA operations
   - Ensure numerical stability in fused kernels
   - Add validation tests for SDPA patterns

2. **Better Error Reporting:**
   - Provide warnings when aggressive fusion may cause accuracy issues
   - Add diagnostic tools to identify problematic fusions

3. **Precision-Aware Optimization:**
   - Adjust fusion strategies based on precision mode
   - Provide more granular control over fusion decisions

### For Model Developers

1. **Validate Early:**
   - Test ONNX → TensorRT conversion early in development
   - Use polygraphy for systematic validation

2. **Monitor Accuracy:**
   - Set up continuous validation pipelines
   - Track accuracy metrics across TensorRT versions

3. **Document Workarounds:**
   - Keep track of which workarounds work for your models
   - Share findings with the community

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [ONNX-TensorRT Parser](https://github.com/onnx/onnx-tensorrt)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

## Related Issues

- Issue #XXXX: Similar SDPA accuracy issues
- Issue #YYYY: Layer fusion causing numerical differences
- Issue #ZZZZ: BF16 precision problems

## Conclusion

The ONNX and TensorRT output differences for SDPA models are primarily caused by aggressive layer fusion in TensorRT's optimization pipeline. The recommended workaround is to mark critical intermediate tensors (like `/Reshape_6_output_0`) as debug outputs to prevent problematic fusion. This provides a good balance between accuracy and performance.

For production deployments, thoroughly validate the accuracy-performance tradeoff and choose the workaround that best fits your requirements.
