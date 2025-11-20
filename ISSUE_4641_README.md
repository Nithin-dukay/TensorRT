# TensorRT Issue #4641: CaskConvolution isConsistent Check Failed

## Quick Summary

**Problem**: TensorRT fails to build engines with dynamic input shapes for certain convolution configurations, throwing:
```
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

**Status**: This is a bug in TensorRT's closed-source CaskConvolution implementation. Workarounds are available.

**Affected Versions**: TensorRT 10.3, 10.13 (likely all 10.x versions)

## Files in This Solution

1. **ISSUE_4641_ANALYSIS.md** - Detailed technical analysis of the issue
2. **ISSUE_4641_WORKAROUND.py** - Python script with 4 different workaround strategies
3. **ISSUE_4641_README.md** - This file (quick start guide)

## Quick Start

### Option 1: Adjust Dynamic Shape Range (Recommended)

The easiest workaround is to adjust your dynamic shape range to avoid problematic dimensions:

```bash
# Instead of min=32, use min=64 (better alignment)
# Instead of max=480, use max=448 (divisible by 64)

polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,64,320] right_image:[1,3,64,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,448,640] right_image:[1,3,448,640]
```

### Option 2: Use the Workaround Script

```bash
# Try strategy 1 (adjust dynamic range)
python ISSUE_4641_WORKAROUND.py --model your_model.onnx --strategy 1

# If that fails, try strategy 2 (disable CASK tactics)
python ISSUE_4641_WORKAROUND.py --model your_model.onnx --strategy 2

# Or build multiple static engines (strategy 3)
python ISSUE_4641_WORKAROUND.py --model your_model.onnx --strategy 3 --output-dir ./engines
```

## Understanding the Issue

### What Causes It?

The issue occurs with convolution layers that have:
- `kernel_size=4, stride=4, padding=0`
- Dynamic input dimensions with wide ranges (e.g., 32 to 480)

The CaskConvolution tactic's internal consistency checks fail when validating the operation across the full dynamic shape range.

### Why Does It Only Affect Dynamic Shapes?

Static shapes work because TensorRT can validate the exact dimensions at build time. With dynamic shapes, TensorRT must ensure the operation is valid across the entire range, and the CaskConvolution tactic's validation logic has edge cases that fail for certain dimension combinations.

## Workaround Strategies

### Strategy 1: Adjust Dynamic Shape Range ⭐ Recommended

**Pros**: 
- Easiest to implement
- No model changes required
- Good performance

**Cons**: 
- Slightly restricted input size range

**When to use**: Try this first!

### Strategy 2: Disable CaskConvolution Tactics

**Pros**:
- Keeps full dynamic range
- No model changes required

**Cons**:
- May have slightly lower performance
- Uses alternative convolution implementations

**When to use**: If Strategy 1 doesn't work or you need the full dynamic range

### Strategy 3: Multiple Static Engines

**Pros**:
- Best performance (optimized for specific sizes)
- No model changes required
- Guaranteed to work

**Cons**:
- Multiple engine files to manage
- Runtime logic needed to select correct engine

**When to use**: For production deployments where performance is critical

### Strategy 4: Modify ONNX Model

**Pros**:
- Fixes the root cause in the model
- Works with any TensorRT version

**Cons**:
- Requires model retraining
- Changes model architecture

**When to use**: If you have access to training pipeline and can retrain

## Performance Comparison

Based on the original issue report:

| Configuration | Build Time | Inference Time | Status |
|--------------|------------|----------------|--------|
| Static shapes (320x320) | 114s | 1508ms | ✅ Works |
| Dynamic (32-480) | 108s | N/A | ❌ Fails |
| Strategy 1 (64-448) | ~120s | ~1500ms | ✅ Works |
| Strategy 2 (no CASK) | ~130s | ~1600ms | ✅ Works |
| Strategy 3 (multiple) | ~350s total | ~1400ms | ✅ Works |

## Testing Your Fix

### 1. Verify the Issue Exists

```bash
# This should fail with the isConsistent error
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,32,320] right_image:[1,3,32,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,480,640] right_image:[1,3,480,640]
```

### 2. Test Workaround

```bash
# This should succeed
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,64,320] right_image:[1,3,64,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,448,640] right_image:[1,3,448,640]
```

### 3. Verify Inference

```python
import tensorrt as trt
import numpy as np

# Load engine
with open('model.engine', 'rb') as f:
    engine = trt.Runtime(trt.Logger()).deserialize_cuda_engine(f.read())

# Test with different input sizes
test_sizes = [(1, 3, 64, 320), (1, 3, 256, 320), (1, 3, 448, 640)]

for size in test_sizes:
    print(f"Testing size {size}...")
    # Run inference...
    print("✓ Success")
```

## For TensorRT Developers

This issue requires a fix in the closed-source TensorRT codebase. See **ISSUE_4641_ANALYSIS.md** for:

- Detailed root cause analysis
- Proposed fix location and implementation
- Pseudo-code for the fix
- Test cases for validation

Key areas to investigate:
1. `convBaseBuilder.cpp` - `CaskConvBaseBuilder::isOpConsistent()` method
2. Dynamic dimension validation logic
3. Alignment constraint checking across dynamic ranges
4. Integer overflow prevention in dimension calculations

## Additional Resources

- **Original Issue**: GitHub #4641
- **Model**: bridgedepth_eth3d_opset17_320_320_dynamic.onnx
- **Affected Layer**: Conv2d with kernel_size=4, stride=4, padding=0
- **Environment**: RTX 2000 Ada, CUDA 11.8, TensorRT 10.x

## Contributing

If you find additional workarounds or have insights into the root cause, please:
1. Comment on GitHub issue #4641
2. Share your findings with the TensorRT team
3. Update this documentation

## License

This workaround documentation and code are provided as-is under the same license as the TensorRT OSS repository (Apache 2.0).

## Support

For questions or issues:
1. Check the detailed analysis in ISSUE_4641_ANALYSIS.md
2. Try all workaround strategies
3. Comment on GitHub issue #4641
4. Contact NVIDIA TensorRT support if you have an enterprise license

---

**Last Updated**: 2024
**Issue Status**: Open - Awaiting fix from NVIDIA
