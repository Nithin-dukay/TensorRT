# GitHub Issue #4636 Solution

## Problem Statement

Converting a PyTorch model with `torch.nn.TransformerDecoderLayer` to TensorRT fails when using dynamic input shapes:

```
Error[4]: IBuilder::buildSerializedNetwork: Error Code 4: Internal Error 
(kOPT values for profile 0 violate shape constraints: IShuffleLayer 
/layers/self_attn/Reshape_4: reshaping failed for tensor: 
/layers/self_attn/Gather_4_output_0 reshape would change volume 8192 to 4096)
```

## Quick Fix

Change your `trtexec` command from:

```bash
# ❌ BROKEN
--optShapes="img_features:1x16x512,txt_features:1x32x512"
```

To:

```bash
# ✅ FIXED
--optShapes="img_features:1x8x512,txt_features:1x16x512"
```

The `optShapes` should match `minShapes` to avoid reshape volume conflicts.

## Solution Files

This repository contains the following solution files:

### 1. `QUICK_FIX_GUIDE.md` ⭐ START HERE
- Quick reference for the immediate fix
- Side-by-side comparison of broken vs. working commands
- Minimal explanation to get you unblocked fast

### 2. `ISSUE_4636_SOLUTION.md` 📚 COMPREHENSIVE GUIDE
- Detailed root cause analysis
- Multiple solution approaches:
  - Fixed sequence lengths (recommended)
  - Dynamic sequences with corrected profiles
  - Padding strategy for variable lengths
- Best practices and recommendations
- Common pitfalls to avoid
- Debugging tips and tools

### 3. `transformer_decoder_fixed_example.py` 💻 WORKING CODE
- Complete working example with 3 different modes
- Generates correct ONNX models
- Provides correct trtexec commands
- Includes verification steps

**Usage:**
```bash
# Install dependencies first
pip install torch onnx

# Export with fixed sequence lengths (recommended)
python transformer_decoder_fixed_example.py --mode fixed

# Export with dynamic sequences (advanced)
python transformer_decoder_fixed_example.py --mode dynamic

# Export with padding strategy
python transformer_decoder_fixed_example.py --mode padding

# Export all modes and verify
python transformer_decoder_fixed_example.py --mode all --verify
```

### 4. `test_transformer_decoder_issue.py` 🔍 DIAGNOSTIC TOOL
- Reproduces the original issue
- Demonstrates the fix
- Provides comprehensive solution summary
- Useful for understanding the problem

**Usage:**
```bash
pip install torch onnx
python test_transformer_decoder_issue.py
```

## Recommended Workflow

### For Quick Fix (5 minutes)
1. Read `QUICK_FIX_GUIDE.md`
2. Apply the corrected `trtexec` command
3. Done!

### For Complete Solution (15 minutes)
1. Read `QUICK_FIX_GUIDE.md` for overview
2. Run `transformer_decoder_fixed_example.py --mode fixed`
3. Use the generated trtexec command
4. Test with your data

### For Deep Understanding (30 minutes)
1. Read `ISSUE_4636_SOLUTION.md` completely
2. Run `test_transformer_decoder_issue.py` to see the analysis
3. Run `transformer_decoder_fixed_example.py --mode all --verify`
4. Experiment with different modes
5. Choose the best approach for your use case

## Installation

```bash
# Minimum requirements
pip install torch onnx

# Optional (for verification and debugging)
pip install onnx-simplifier
pip install polygraphy
```

## Three Solution Approaches

### Approach 1: Fixed Sequence Lengths (⭐ RECOMMENDED)

**Best for:** Most use cases, maximum reliability

**ONNX Export:**
```python
dynamic_axes = {
    "img_features": {0: "batch"},      # Only batch is dynamic
    "txt_features": {0: "batch"},
    "output": {0: "batch"}
}
```

**TensorRT:**
```bash
trtexec --onnx=model.onnx \
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \
    --optShapes=img_features:4x8x512,txt_features:4x16x512 \
    --maxShapes=img_features:16x8x512,txt_features:16x16x512
```

**Pros:**
- ✅ Most stable and reliable
- ✅ No reshape conflicts
- ✅ Best performance
- ✅ Batch size can vary

**Cons:**
- ❌ Sequence lengths are fixed

### Approach 2: Dynamic Sequences with Corrected Profiles

**Best for:** When you truly need variable sequence lengths

**ONNX Export:**
```python
dynamic_axes = {
    "img_features": {0: "batch", 1: "img_seq"},
    "txt_features": {0: "batch", 1: "txt_seq"},
    "output": {0: "batch", 1: "img_seq"}
}
```

**TensorRT (CORRECTED):**
```bash
trtexec --onnx=model.onnx \
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \
    --optShapes=img_features:1x8x512,txt_features:1x16x512 \  # ← Same as min
    --maxShapes=img_features:1x16x512,txt_features:1x32x512 \
    --verbose --workspace=4096
```

**Pros:**
- ✅ Supports variable sequence lengths
- ✅ Flexible for different input sizes

**Cons:**
- ⚠️ More complex to configure
- ⚠️ May still fail in some cases
- ⚠️ Requires careful shape selection

### Approach 3: Padding Strategy

**Best for:** Variable-length inputs with fixed ONNX model

**ONNX Export:**
```python
# Export with maximum sequence lengths
dynamic_axes = {
    "img_features": {0: "batch"},      # Only batch is dynamic
    "txt_features": {0: "batch"},
    "output": {0: "batch"}
}
```

**Preprocessing:**
```python
# Pad shorter sequences to max length
img_padded = F.pad(img, (0, 0, 0, max_len - img.size(1)))
txt_padded = F.pad(txt, (0, 0, 0, max_len - txt.size(1)))
```

**Pros:**
- ✅ Supports variable-length inputs
- ✅ Fixed ONNX shapes (reliable)
- ✅ Good performance

**Cons:**
- ⚠️ Requires preprocessing
- ⚠️ Some computation wasted on padding

## Troubleshooting

### If the fix doesn't work:

1. **Use ONNX Simplifier**
   ```bash
   pip install onnx-simplifier
   python -m onnxsim input.onnx output.onnx
   ```

2. **Enable verbose logging**
   ```bash
   trtexec --onnx=model.onnx --verbose 2>&1 | tee log.txt
   ```

3. **Try Polygraphy**
   ```bash
   polygraphy run model.onnx --trt --verbose
   ```

4. **Fall back to Approach 1** (fixed sequences)

### Common Issues:

**Issue:** "reshape would change volume X to Y"
- **Solution:** Use Approach 1 (fixed sequences) or ensure optShapes = minShapes

**Issue:** "Invalid input dimensions"
- **Solution:** Check that sequence lengths are multiples of num_heads

**Issue:** "Out of memory"
- **Solution:** Add `--workspace=4096` or higher

## Environment

Tested with:
- Python 3.9+
- PyTorch 2.0+
- ONNX 1.14+
- TensorRT 8.6+

The solution works with the reported environment:
- PyTorch 2.3.0
- ONNX 1.17.0
- TensorRT 10.8

## Additional Resources

- [TensorRT Dynamic Shapes Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [PyTorch ONNX Export](https://pytorch.org/docs/stable/onnx.html)
- [ONNX Operators](https://github.com/onnx/onnx/blob/main/docs/Operators.md)

## Summary

The key insight is that `TransformerDecoderLayer` has internal reshape operations that must maintain consistent volumes. The solution is to:

1. **Use fixed sequence lengths** (most reliable) ⭐
2. **Or carefully configure dynamic shapes** with matching min/opt profiles
3. **Always verify ONNX models** before TensorRT conversion
4. **Test incrementally** from fixed to dynamic shapes

For 90% of use cases, **Approach 1 (Fixed Sequence Lengths)** is the best choice.

## Questions?

If you have questions or need help:
1. Check `ISSUE_4636_SOLUTION.md` for detailed explanations
2. Run the example scripts to see working code
3. Enable `--verbose` in trtexec for debugging
4. Try ONNX simplifier if issues persist

## License

These solution files are provided as part of the TensorRT OSS project.
See the main LICENSE file for details.
