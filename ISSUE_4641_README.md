# Issue #4641: Cask Convolution isConsistent Check Failed

## Overview

This directory contains analysis, workarounds, and test cases for TensorRT Issue #4641, where engine building fails with dynamic shapes for specific Conv2d configurations.

## Problem Statement

When building TensorRT engines with dynamic input shapes, the following error occurs:

```
Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<...>::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

This happens specifically with:
- Conv2d layers with **kernel_size=4, stride=4, padding=0**
- **Dynamic height dimension** (e.g., varying from 32 to 480)
- **Static shapes work fine**, but dynamic shapes fail

## Quick Start

### For Users Experiencing This Issue

1. **Read the workarounds**: See [ISSUE_4641_WORKAROUNDS.md](ISSUE_4641_WORKAROUNDS.md)
2. **Try the quick fix**: Use static shapes or disable CaskConvolution tactics
3. **Test your solution**: Run the test script to verify

### For Developers

1. **Read the analysis**: See [ISSUE_4641_ANALYSIS.md](ISSUE_4641_ANALYSIS.md)
2. **Run the test**: Execute `python test_issue_4641.py`
3. **Review the summary**: See [ISSUE_4641_SUMMARY.md](ISSUE_4641_SUMMARY.md)

## Files in This Directory

| File | Description |
|------|-------------|
| `ISSUE_4641_README.md` | This file - overview and navigation |
| `ISSUE_4641_SUMMARY.md` | Executive summary for quick reference |
| `ISSUE_4641_ANALYSIS.md` | Detailed technical analysis of the issue |
| `ISSUE_4641_WORKAROUNDS.md` | Comprehensive workaround guide with examples |
| `test_issue_4641.py` | Python script to reproduce and test the issue |

## Recommended Workarounds

### 1. Use Static Shapes (Best Performance)

```bash
# Build separate engines for each size
trtexec --onnx=model.onnx --shapes=input:1x3x320x320 --saveEngine=engine_320.trt
trtexec --onnx=model.onnx --shapes=input:1x3x256x320 --saveEngine=engine_256.trt
```

**Pros**: Best performance, guaranteed to work
**Cons**: Need multiple engines, less flexible

### 2. Disable CaskConvolution (Most Flexible)

```bash
# Exclude problematic tactic
trtexec --onnx=model.onnx \
        --minShapes=input:1x3x32x320 \
        --optShapes=input:1x3x320x320 \
        --maxShapes=input:1x3x480x640 \
        --tacticSources=-JIT_CONVOLUTIONS \
        --saveEngine=engine.trt
```

**Pros**: Maintains dynamic shape flexibility
**Cons**: May have slightly lower performance

### 3. Limit Dynamic Range

```bash
# Use narrower range with multiples of 16
trtexec --onnx=model.onnx \
        --minShapes=input:1x3x64x320 \
        --optShapes=input:1x3x320x320 \
        --maxShapes=input:1x3x384x640 \
        --saveEngine=engine.trt
```

**Pros**: May avoid the issue while keeping some flexibility
**Cons**: Limited dynamic range

## Testing

Run the provided test script to reproduce the issue and verify workarounds:

```bash
python test_issue_4641.py
```

The script will:
1. Test with static shapes (should succeed)
2. Test with dynamic shapes (reproduces the issue)
3. Test workaround with limited range
4. Test workaround with disabled CaskConvolution

## Example Output

```
================================================================================
TensorRT Issue #4641 Reproduction Test
Cask convolution isConsistent check failed with dynamic shapes
================================================================================

================================================================================
Testing with STATIC shapes (should succeed)
================================================================================
✓ SUCCESS: Engine built with static shape [1, 160, 320, 320]

================================================================================
Testing with DYNAMIC shapes (reproduces issue #4641)
================================================================================
Dynamic shape profile:
  Min: [1, 160, 32, 320]
  Opt: [1, 160, 320, 320]
  Max: [1, 160, 480, 640]

Conv2d configuration:
  Kernel: 4x4
  Stride: 4x4
  Padding: 0x0

✗ FAILED: Could not build engine with dynamic shapes
   This reproduces issue #4641

================================================================================
Testing WORKAROUND: Disable CaskConvolution tactics
================================================================================
✓ SUCCESS: Workaround successful by disabling CaskConvolution
```

## Impact Assessment

### Severity: HIGH
- Blocks deployment of models with dynamic shapes
- Affects common convolution patterns (stride=4, kernel=4)
- Impacts production systems requiring variable input sizes

### Affected Users
- Users of depth estimation models (bridgedepth, RT-Stereo)
- Models with downsampling convolutions (stride=4)
- Any model requiring dynamic input dimensions

### Workaround Availability
- ✅ Multiple workarounds available
- ✅ Performance impact is manageable
- ✅ Can be implemented without model changes

## Technical Details

### Root Cause
The CaskConvolution tactic uses complex dimension formulas for memory alignment optimization. When validating these formulas across dynamic ranges, the `isOpConsistent` check fails for certain combinations of:
- Large stride values (4 or more)
- Wide dynamic ranges (e.g., 32 to 480)
- Specific kernel sizes (4x4)

### Affected Code
```
File: convBaseBuilder.cpp
Function: CaskConvBaseBuilder::createConvolution
Line: 259
```

### Dimension Formula Issue
The error occurs in dimension calculations involving:
```
E0=(- (MUL_ADD 16 (CEIL_DIV (+ height -15) 16) 16) height)
E1=(CAST_F32_TO_I (FLOOR (MUL_ADD_F 2 (CAST_I_TO_F32 (MUL_ADD 4 (CEIL_DIV ...))))))
```

These formulas become inconsistent when applied across the full dynamic range.

## For TensorRT Developers

### Suggested Fixes

1. **Short-term**: Implement fallback mechanism when `isOpConsistent` fails
2. **Medium-term**: Improve dimension formula validation for dynamic ranges
3. **Long-term**: Redesign CaskConvolution to handle arbitrary dynamic ranges

### Test Coverage Needed

- Conv2d with stride=4, kernel=4, dynamic shapes
- Wide dynamic ranges (min/max ratio > 10x)
- Various kernel and stride combinations with dynamic shapes

## Version Information

- **TensorRT Versions Affected**: 10.3, 10.13 (and likely others)
- **CUDA Versions**: 11.8, 12.9
- **GPU**: RTX 2000 Ada (and likely others)
- **Operating System**: Linux, Windows

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

## Contributing

If you have additional information, workarounds, or fixes for this issue:
1. Test with the provided test script
2. Document your findings
3. Submit to the TensorRT team via GitHub or forums

## License

This documentation is provided as-is for the TensorRT community. See the main TensorRT repository for license information.

## Last Updated

2025-01-XX (based on issue report date: 2025-11-11)
