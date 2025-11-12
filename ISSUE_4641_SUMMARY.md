# Issue #4641 Summary: Cask Convolution Dynamic Shape Failure

## Executive Summary

**Issue**: TensorRT fails to build engines with dynamic shapes for Conv2d layers with kernel_size=4, stride=4, padding=0.

**Status**: Bug confirmed - affects TensorRT 10.3 and 10.13

**Impact**: HIGH - Blocks deployment of models with dynamic shapes for affected convolution configurations

**Root Cause**: CaskConvolution tactic's `isOpConsistent` validation fails when computing dimension formulas across dynamic ranges

## Quick Fix for Users

### Option 1: Use Static Shapes (Recommended)
Build separate engines for each input size instead of using dynamic shapes.

```bash
# Build for 320x320
trtexec --onnx=model.onnx --shapes=input:1x3x320x320 --saveEngine=engine_320.trt

# Build for 256x320
trtexec --onnx=model.onnx --shapes=input:1x3x256x320 --saveEngine=engine_256.trt
```

### Option 2: Disable CaskConvolution
Exclude the problematic tactic:

```bash
trtexec --onnx=model.onnx \
        --minShapes=input:1x3x32x320 \
        --optShapes=input:1x3x320x320 \
        --maxShapes=input:1x3x480x640 \
        --tacticSources=-JIT_CONVOLUTIONS \
        --saveEngine=engine.trt
```

## Technical Details

### Affected Configuration
- **Layer Type**: Conv2d
- **Kernel Size**: 4x4
- **Stride**: 4x4
- **Padding**: 0x0
- **Dynamic Dimension**: Height varies from 32 to 480

### Error Location
```
File: convBaseBuilder.cpp
Function: CaskConvBaseBuilder::createConvolution
Line: 259
Error: Assertion isOpConsistent(convolution.get()) failed
```

### Why It Fails
The CaskConvolution implementation uses complex dimension formulas for memory alignment optimization. These formulas become inconsistent when applied across wide dynamic ranges, particularly with stride=4 and kernel=4.

## Files Created

1. **ISSUE_4641_ANALYSIS.md** - Detailed technical analysis
2. **ISSUE_4641_WORKAROUNDS.md** - Comprehensive workaround guide
3. **test_issue_4641.py** - Python test script to reproduce the issue
4. **ISSUE_4641_SUMMARY.md** - This file

## For TensorRT Developers

### Required Fix
Fix the `isOpConsistent` validation in `convBaseBuilder.cpp` to:
1. Properly validate dimension formulas across dynamic ranges
2. Implement fallback to alternative tactics when validation fails
3. Improve error messages to indicate problematic dimension ranges

### Suggested Code Changes

```cpp
// In convBaseBuilder.cpp, around line 259
bool isConsistent = isOpConsistent(convolution.get());
if (!isConsistent) {
    // Log detailed information about why consistency check failed
    logError("CaskConvolution consistency check failed for dynamic shapes");
    logError("Input shape range: [%d-%d, %d-%d]", minH, maxH, minW, maxW);
    logError("Kernel: %dx%d, Stride: %dx%d, Padding: %dx%d", 
             kH, kW, sH, sW, pH, pW);
    
    // Try fallback to CudnnConvolution or other tactics
    return tryFallbackTactic(convolution);
}
```

### Test Cases to Add

```cpp
// Test case 1: Conv2d with stride=4, kernel=4, dynamic height
TEST(CaskConvolution, DynamicShapeStride4Kernel4) {
    // Input: [1, 160, H, 320] where H varies from 32 to 480
    // Conv: kernel=4x4, stride=4x4, padding=0x0
    // Expected: Should build successfully or fallback gracefully
}

// Test case 2: Wide dynamic range with large stride
TEST(CaskConvolution, WideDynamicRangeLargeStride) {
    // Input: [1, C, H, W] where H varies from 32 to 480
    // Conv: kernel=4x4, stride=4x4
    // Expected: Should handle or fallback
}
```

## Priority and Timeline

**Priority**: P1 (High)
- Affects production deployments
- Blocks dynamic shape usage for common convolution patterns
- Has workarounds but impacts performance/flexibility

**Suggested Timeline**:
- Short-term (1-2 weeks): Document workarounds
- Medium-term (1-2 months): Implement fallback mechanism
- Long-term (3-6 months): Fix root cause in CaskConvolution

## Related Issues

- Similar issues with depthwise convolutions and dynamic shapes
- Problems with other large stride values (stride=8, stride=16)
- Dimension alignment issues with certain kernel sizes

## References

- Original Issue: #4641
- TensorRT Version: 10.3, 10.13
- CUDA Version: 11.8, 12.9
- Affected Models: bridgedepth, RT-Stereo, and similar architectures

## Contact

For questions or additional information:
- GitHub Issue: #4641
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
- Documentation: See ISSUE_4641_WORKAROUNDS.md for detailed solutions
