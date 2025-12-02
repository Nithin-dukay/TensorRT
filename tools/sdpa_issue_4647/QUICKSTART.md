# Quick Start Guide: Fixing SDPA Accuracy Issues

This guide helps you quickly resolve ONNX to TensorRT accuracy issues with Scaled Dot Product Attention (SDPA) models.

## Prerequisites

```bash
# Install Python dependencies
pip install -r requirements.txt

# Optional: Install TensorRT (if not already installed)
# pip install tensorrt

# Optional: Install polygraphy for advanced testing
# pip install polygraphy
```

## Quick Fix (5 minutes)

### Step 1: Export Your Model with Explicit Operations

Instead of using `F.scaled_dot_product_attention`, use explicit operations:

```python
# Replace this:
attn_output = F.scaled_dot_product_attention(query, key, value, ...)

# With this:
import math
scale = 1.0 / math.sqrt(query.size(-1))
attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale
attn_probs = F.softmax(attn_scores, dim=-1)
attn_output = torch.matmul(attn_probs, value)
```

### Step 2: Export to ONNX

```python
torch.onnx.export(
    model,
    (query, key, value),
    "model.onnx",
    opset_version=20,
    # ... other parameters
)
```

### Step 3: Validate Accuracy

```bash
python validate_sdpa_accuracy.py \
    --onnx-model model.onnx \
    --input-shapes "query:[B,1,H,S,D],key:[B,1,H,S,D],value:[B,1,H,S,D]" \
    --tolerance "abs=1e-3,rel=1e-3"
```

## Using the Provided Tools

### Option 1: Use the Export Script

```bash
# Export with explicit operations (recommended)
python export_sdpa_model.py --explicit-ops --output my_model.onnx

# Or export with fused operations (to reproduce the issue)
python export_sdpa_model.py --fused --output my_model.onnx
```

### Option 2: Reproduce the Original Issue

```bash
# Generate the exact model from the GitHub issue
python reproduce_issue.py

# This creates sdpa_visal.onnx
```

### Option 3: Run Comprehensive Tests

```bash
# Test all configurations
./test_all_configurations.sh

# Results will be saved to test_results/
```

## Validation with Polygraphy

If you have polygraphy installed:

```bash
# Basic validation
polygraphy run model.onnx \
    --model-type onnx \
    --onnxrt \
    --trt \
    --validate

# With specific shapes
polygraphy run model.onnx \
    --model-type onnx \
    --onnxrt \
    --trt \
    --validate \
    --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]

# With debug tensors (workaround)
polygraphy run model.onnx \
    --model-type onnx \
    --onnxrt \
    --trt \
    --validate \
    --mark-debug /Reshape_6_output_0
```

## Common Issues and Solutions

### Issue 1: Large Accuracy Differences

**Symptom:** Max absolute difference > 1.0

**Solution:**
1. Use explicit operations instead of fused SDPA
2. Export with `--explicit-ops` flag
3. Validate with stricter tolerances

### Issue 2: BF16 Precision Issues

**Symptom:** Variable accuracy with `--bf16` flag

**Solution:**
1. Use FP32 for attention layers
2. Apply mixed precision carefully
3. Test with representative data

### Issue 3: Dynamic Shape Problems

**Symptom:** Accuracy varies with input size

**Solution:**
1. Set appropriate min/opt/max shapes
2. Test with actual deployment shapes
3. Use fixed shapes if possible

## Performance Considerations

| Configuration | Accuracy | Speed | Memory | Recommendation |
|--------------|----------|-------|--------|----------------|
| Fused SDPA | Poor | Fast | Low | ❌ Not recommended |
| Explicit Ops | Good | Fast | Low | ✅ Recommended |
| With --mark-debug | Best | Moderate | Low | ⚠️ For debugging |
| FP32 only | Best | Slow | High | ⚠️ For validation |

## Next Steps

1. **Read the full documentation**: See `README.md` for detailed information
2. **Understand the technical details**: See `TECHNICAL_ANALYSIS.md`
3. **Customize for your model**: Adapt the export script to your needs
4. **Validate thoroughly**: Test with your actual data and use cases

## Getting Help

If you encounter issues:

1. Check the logs in `test_results/`
2. Review `TECHNICAL_ANALYSIS.md` for detailed explanations
3. Post on TensorRT forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
4. Reference GitHub Issue #4647

## Example: Complete Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Export your model with explicit operations
python export_sdpa_model.py --explicit-ops --output my_model.onnx

# 3. Validate accuracy
python validate_sdpa_accuracy.py \
    --onnx-model my_model.onnx \
    --input-shapes "query:[8,1,16,1008,72],key:[8,1,16,1008,72],value:[8,1,16,1008,72]" \
    --precision fp32 \
    --tolerance "abs=1e-3,rel=1e-3"

# 4. If validation passes, build TensorRT engine
trtexec --onnx=my_model.onnx \
    --saveEngine=my_model.engine \
    --shapes=query:8x1x16x1008x72,key:8x1x16x1008x72,value:8x1x16x1008x72

# 5. Deploy!
```

## Tips for Success

✅ **DO:**
- Always validate accuracy after conversion
- Use explicit operations for production
- Test with representative data
- Profile both accuracy and performance
- Document your tolerance requirements

❌ **DON'T:**
- Assume default fusion is safe for attention
- Skip validation with real data
- Use overly tight tolerances without justification
- Ignore warnings from polygraphy or validation scripts
- Deploy without testing edge cases

## Troubleshooting

### Script fails with "module not found"
```bash
pip install -r requirements.txt
```

### TensorRT not available
```bash
# Install from PyPI (if compatible)
pip install tensorrt

# Or use NVIDIA's container
docker pull nvcr.io/nvidia/tensorrt:25.10-py3
```

### Polygraphy command not found
```bash
pip install polygraphy
```

### Validation fails with large errors
1. Check if you're using explicit operations
2. Try marking debug tensors
3. Use FP32 precision
4. Review TECHNICAL_ANALYSIS.md

## Success Criteria

Your fix is successful when:
- ✅ Max absolute difference < 1e-3
- ✅ Max relative difference < 1e-2
- ✅ Mismatch rate < 1%
- ✅ Performance is acceptable for your use case
- ✅ Accuracy is validated with real data

---

**Need more help?** See the full documentation in `README.md` and `TECHNICAL_ANALYSIS.md`.
