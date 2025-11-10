# Quick Fix Guide for Issue #4636

## TL;DR - The Fix

Your original command had a problem with the `optShapes` parameter. Here's the corrected version:

### ❌ Original (Broken)
```bash
trtexec --onnx=./test.onnx \
    --saveEngine=./test.trt \
    --skipInference \
    --minShapes="img_features:1x8x512,txt_features:1x16x512" \
    --optShapes="img_features:1x16x512,txt_features:1x32x512" \  # ← PROBLEM
    --maxShapes="img_features:1x16x512,txt_features:1x32x512"
```

### ✅ Fixed (Working)
```bash
trtexec --onnx=./test.onnx \
    --saveEngine=./test.trt \
    --skipInference \
    --minShapes="img_features:1x8x512,txt_features:1x16x512" \
    --optShapes="img_features:1x8x512,txt_features:1x16x512" \  # ← FIXED
    --maxShapes="img_features:1x16x512,txt_features:1x32x512" \
    --verbose \
    --workspace=4096
```

**Key Change**: `optShapes` now matches `minShapes` instead of jumping to different dimensions.

## Why This Works

The `TransformerDecoderLayer` internally reshapes tensors for multi-head attention. When you change the sequence length between `minShapes` and `optShapes`, TensorRT's shape inference calculates incompatible volumes for these internal reshapes, causing the error:

```
reshape would change volume 8192 to 4096
```

By keeping `minShapes` and `optShapes` identical, you establish a stable baseline that respects the internal reshape constraints.

## Even Better Solution: Fixed Sequence Lengths

For maximum reliability, only make the batch dimension dynamic:

### ONNX Export
```python
dynamic_axes = {
    "img_features": {0: "batch"},      # Only batch is dynamic
    "txt_features": {0: "batch"},      # Sequence lengths are fixed
    "output": {0: "batch"}
}
```

### TensorRT Conversion
```bash
trtexec --onnx=./test.onnx \
    --saveEngine=./test.trt \
    --minShapes="img_features:1x8x512,txt_features:1x16x512" \
    --optShapes="img_features:4x8x512,txt_features:4x16x512" \
    --maxShapes="img_features:16x8x512,txt_features:16x16x512"
```

This approach:
- ✅ Most stable and reliable
- ✅ No reshape conflicts
- ✅ Batch size can still vary (1-16)
- ✅ Best performance

## Quick Test

Run the provided test script:

```bash
# Install dependencies
pip install torch onnx

# Run the test (creates ONNX models with correct configurations)
python transformer_decoder_fixed_example.py --mode fixed

# Or test all modes
python transformer_decoder_fixed_example.py --mode all --verify
```

## If It Still Fails

1. **Use ONNX Simplifier**
   ```bash
   pip install onnx-simplifier
   python -m onnxsim test.onnx test_simplified.onnx
   ```

2. **Check TensorRT Logs**
   ```bash
   trtexec --onnx=./test.onnx --verbose 2>&1 | tee trt_log.txt
   ```

3. **Try Polygraphy**
   ```bash
   pip install polygraphy
   polygraphy run test.onnx --trt --verbose
   ```

4. **Use Fixed Shapes** (most reliable fallback)
   - See "Even Better Solution" above

## Files Provided

- `ISSUE_4636_SOLUTION.md` - Comprehensive solution documentation
- `transformer_decoder_fixed_example.py` - Working example with 3 modes
- `test_transformer_decoder_issue.py` - Diagnostic and test script
- `QUICK_FIX_GUIDE.md` - This file

## Need More Help?

See the full documentation in `ISSUE_4636_SOLUTION.md` for:
- Detailed root cause analysis
- Multiple solution approaches
- Padding strategy for variable lengths
- Debugging tips and tools
- Common pitfalls to avoid
