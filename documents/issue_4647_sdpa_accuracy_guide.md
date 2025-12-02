# GitHub Issue #4647: ONNX and TensorRT Output Differences in SDPA

## Issue Summary

When converting PyTorch models with `F.scaled_dot_product_attention` (SDPA) to ONNX and then running inference with TensorRT, significant numerical differences are observed between ONNX Runtime and TensorRT outputs. This issue affects both FP32 and BF16 precision modes, with BF16 showing more severe discrepancies.

**Affected Components:**
- TensorRT version: 10.13.3.9
- ONNX Opset: 20
- PyTorch: 2.8.0+
- GPU: NVIDIA L20, Driver 535.161.08

## Root Cause Analysis

### 1. Layer Fusion Issues

TensorRT's graph optimizer aggressively fuses operations to improve performance. However, in the case of SDPA, this fusion can lead to numerical instability:

- **Attention Pattern Fusion**: TensorRT fuses MatMul → Softmax → MatMul patterns
- **Reshape/Transpose Fusion**: Multiple reshape and transpose operations are combined
- **Precision Accumulation**: Intermediate results may use different precision than expected

### 2. Numerical Precision Differences

**FP32 Mode:**
- Absolute difference: up to 257.55
- Relative difference: up to 1.78e+07
- Mean absolute difference: 37.626

**BF16 Mode:**
- Absolute difference: up to 73.42
- Relative difference: up to 1.81e+05
- Mean absolute difference: 0.75056 (with debug tensor)
- Mean absolute difference: varies significantly without debug tensor

### 3. Attention Computation Differences

The SDPA operation involves:
```
attention_scores = (Q @ K^T) / sqrt(d_k)
attention_weights = softmax(attention_scores)
output = attention_weights @ V
```

TensorRT may:
- Use different kernel implementations for matrix multiplication
- Apply different softmax algorithms (online softmax vs. standard)
- Reorder operations for performance, affecting numerical stability

## Workarounds and Solutions

### Solution 1: Mark Intermediate Tensors as Debug Outputs (Recommended)

Marking intermediate tensors as debug outputs prevents TensorRT from fusing them, improving numerical accuracy:

```bash
polygraphy run model.onnx \
  --onnxrt \
  --trt \
  --mark-debug /Reshape_6_output_0 \
  --bf16 \
  --atol 1e-2 \
  --rtol 1e-2
```

**Pros:**
- Significantly improves accuracy
- Minimal code changes required
- Works with existing models

**Cons:**
- May reduce performance due to prevented fusion
- Requires identifying the correct intermediate tensor names

### Solution 2: Adjust Tolerance Thresholds

For applications where slight numerical differences are acceptable:

```bash
# FP32: Use relaxed tolerances
--atol 1e-3 --rtol 1e-3

# BF16: Use even more relaxed tolerances
--atol 1e-2 --rtol 1e-2
```

**When to use:**
- End-to-end accuracy is acceptable despite numerical differences
- Performance is critical
- Application has built-in robustness to numerical variations

### Solution 3: Disable Specific TensorRT Optimizations

Use TensorRT builder flags to control optimization behavior:

```python
import tensorrt as trt

config = builder.create_builder_config()

# Disable aggressive fusion
config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)

# Use strict type constraints
config.set_flag(trt.BuilderFlag.STRICT_TYPES)

# Prefer precision over performance
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
```

### Solution 4: Use FP32 Precision for Critical Layers

For hybrid precision, keep attention layers in FP32:

```python
# In PyTorch model
class SDPAModel(nn.Module):
    def forward(self, query, key, value):
        # Force FP32 for attention computation
        query_fp32 = query.float()
        key_fp32 = key.float()
        value_fp32 = value.float()
        
        attn_output = F.scaled_dot_product_attention(
            query_fp32, key_fp32, value_fp32
        )
        
        # Convert back to original dtype if needed
        return attn_output.to(query.dtype)
```

### Solution 5: Implement Custom SDPA Plugin

For maximum control, implement a custom TensorRT plugin:

```cpp
// Custom SDPA plugin with controlled precision
class SDPAPlugin : public IPluginV3 {
    // Implement with explicit control over:
    // - Matrix multiplication precision
    // - Softmax computation method
    // - Intermediate tensor precision
};
```

## Best Practices

### 1. Model Export

```python
# Use appropriate ONNX opset (20+ for SDPA support)
torch.onnx.export(
    model,
    args,
    "model.onnx",
    opset_version=20,
    do_constant_folding=True,
    # Keep attention operations explicit
    operator_export_type=torch.onnx.OperatorExportTypes.ONNX
)
```

### 2. TensorRT Engine Building

```python
import tensorrt as trt

# Create builder with appropriate settings
builder = trt.Builder(logger)
config = builder.create_builder_config()

# Set workspace size
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB

# For accuracy-critical applications
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

# Enable profiling to identify problematic layers
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

### 3. Validation Strategy

```python
# Always validate with representative data
def validate_model(onnx_path, trt_engine_path, test_inputs):
    # Run ONNX Runtime
    ort_session = ort.InferenceSession(onnx_path)
    ort_outputs = ort_session.run(None, test_inputs)
    
    # Run TensorRT
    trt_outputs = run_trt_inference(trt_engine_path, test_inputs)
    
    # Compare with appropriate tolerances
    for ort_out, trt_out in zip(ort_outputs, trt_outputs):
        abs_diff = np.abs(ort_out - trt_out)
        rel_diff = abs_diff / (np.abs(ort_out) + 1e-8)
        
        print(f"Max abs diff: {np.max(abs_diff)}")
        print(f"Max rel diff: {np.max(rel_diff)}")
        
        # Assert with appropriate tolerances
        assert np.allclose(ort_out, trt_out, atol=1e-2, rtol=1e-2)
```

### 4. Debugging Workflow

1. **Identify problematic layers:**
   ```bash
   polygraphy run model.onnx --trt --onnxrt --validate --verbose
   ```

2. **Inspect layer outputs:**
   ```bash
   polygraphy run model.onnx --trt --onnxrt \
     --mark-debug layer1 --mark-debug layer2 \
     --validate
   ```

3. **Profile execution:**
   ```bash
   trtexec --onnx=model.onnx \
     --dumpProfile \
     --dumpLayerInfo \
     --verbose
   ```

4. **Compare tactics:**
   ```bash
   polygraphy run model.onnx --trt \
     --save-tactics tactics.json \
     --verbose
   ```

## Testing and Validation

### Automated Testing

Use the provided reproduction script:

```bash
# Export ONNX model
python tools/issue_4647_sdpa_reproduction.py --export

# Validate with ONNX Runtime
python tools/issue_4647_sdpa_reproduction.py --validate

# Test with TensorRT (requires polygraphy)
./sdpa_visual_polygraphy_commands.sh
```

### Manual Testing

```bash
# Test FP32
polygraphy run sdpa_visual.onnx \
  --onnxrt --trt --validate \
  --atol 1e-3 --rtol 1e-3

# Test BF16
polygraphy run sdpa_visual.onnx \
  --onnxrt --trt --validate \
  --bf16 --atol 1e-2 --rtol 1e-2

# Test with workaround
polygraphy run sdpa_visual.onnx \
  --onnxrt --trt --validate \
  --bf16 --mark-debug /Reshape_6_output_0 \
  --atol 1e-2 --rtol 1e-2
```

## Performance Considerations

### Impact of Workarounds

| Method | Accuracy Improvement | Performance Impact | Complexity |
|--------|---------------------|-------------------|------------|
| Debug tensors | High | Low-Medium | Low |
| Relaxed tolerances | N/A | None | Low |
| Disable optimizations | Medium | High | Medium |
| FP32 for attention | High | Medium | Low |
| Custom plugin | Highest | Variable | High |

### Recommended Approach by Use Case

**Production Inference (Accuracy Critical):**
- Use debug tensor workaround
- Validate with representative dataset
- Monitor accuracy metrics in production

**Production Inference (Performance Critical):**
- Use relaxed tolerances
- Implement end-to-end validation
- Consider custom plugin if needed

**Research/Development:**
- Use FP32 for attention layers
- Extensive validation with debug tensors
- Profile and optimize iteratively

## Known Limitations

1. **BF16 Precision**: BF16 mode shows more significant differences due to reduced mantissa precision
2. **Dynamic Shapes**: Issues may be more pronounced with dynamic batch sizes or sequence lengths
3. **Hardware Dependency**: Results may vary across different GPU architectures
4. **TensorRT Version**: Behavior may change across TensorRT versions

## Future Improvements

1. **TensorRT Core Team**: Investigate and improve SDPA fusion accuracy
2. **ONNX Parser**: Add flags to control attention operation handling
3. **Documentation**: Expand guidance on precision-sensitive operations
4. **Testing**: Add automated regression tests for SDPA accuracy

## References

- [TensorRT Developer Guide - Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [ONNX Operator Schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md)
- [PyTorch SDPA Documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

## Support

For additional support:
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- NVIDIA Developer Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
- Enterprise Support: NVIDIA AI Enterprise

---

**Document Version**: 1.0  
**Last Updated**: December 2025  
**Issue Reference**: #4647
