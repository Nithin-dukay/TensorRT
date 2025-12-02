# Issue #4647 Quick Reference Guide

## Problem
ONNX and TensorRT produce different outputs for models with `scaled_dot_product_attention`.

## Quick Fix (Recommended)

```bash
polygraphy run model.onnx \
  --onnxrt --trt \
  --mark-debug /Reshape_6_output_0 \
  --bf16 \
  --atol 1e-2 --rtol 1e-2 \
  --validate
```

## Test Your Model

```bash
# 1. Export ONNX model
cd tools
python issue_4647_sdpa_reproduction.py --export

# 2. Run validation
./test_sdpa_accuracy.sh --full
```

## Workarounds by Use Case

### Production (Accuracy Critical)
```bash
# Use debug tensor to prevent fusion
--mark-debug /Reshape_6_output_0
```

### Production (Performance Critical)
```bash
# Use relaxed tolerances
--atol 1e-2 --rtol 1e-2
```

### Development/Research
```python
# Force FP32 for attention in PyTorch
query_fp32 = query.float()
attn_output = F.scaled_dot_product_attention(query_fp32, key_fp32, value_fp32)
```

## Validation Tolerances

| Precision | Recommended atol | Recommended rtol |
|-----------|------------------|------------------|
| FP32      | 1e-3             | 1e-3             |
| BF16      | 1e-2             | 1e-2             |

## Files Reference

- **Reproduction**: `tools/issue_4647_sdpa_reproduction.py`
- **Testing**: `tools/test_sdpa_accuracy.sh`
- **Analysis**: `tools/sdpa_accuracy_validator.py`
- **Full Guide**: `documents/issue_4647_sdpa_accuracy_guide.md`
- **Tool Docs**: `tools/README_ISSUE_4647.md`

## Common Commands

```bash
# Export model
python tools/issue_4647_sdpa_reproduction.py --export

# Validate ONNX
python tools/issue_4647_sdpa_reproduction.py --validate

# Test FP32
polygraphy run model.onnx --onnxrt --trt --validate --atol 1e-3 --rtol 1e-3

# Test BF16 with workaround
polygraphy run model.onnx --onnxrt --trt --bf16 --mark-debug /Reshape_6_output_0 --validate

# Analyze model
python tools/sdpa_accuracy_validator.py model.onnx --inspect
```

## Expected Results

### Without Workaround
- ❌ Max abs diff: ~73.42 (BF16)
- ❌ Max rel diff: ~1.81e+05

### With Workaround
- ✅ Max abs diff: ~0.0001 (BF16)
- ✅ Max rel diff: ~7.36
- ✅ Validation passes

## Need Help?

1. Check `tools/README_ISSUE_4647.md` for detailed instructions
2. Read `documents/issue_4647_sdpa_accuracy_guide.md` for comprehensive guide
3. Run `./tools/test_sdpa_accuracy.sh --full` for automated testing
4. Open GitHub issue with test results if problems persist

---
**Quick Links**: [Full Guide](documents/issue_4647_sdpa_accuracy_guide.md) | [Tools README](tools/README_ISSUE_4647.md) | [Summary](ISSUE_4647_SUMMARY.md)
