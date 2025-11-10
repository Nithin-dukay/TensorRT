# GitHub Issue #4551: Incorrect CumSum Outputs Since TensorRT 10.8+

## Overview

This directory contains a comprehensive analysis, test suite, and workaround for a critical bug in TensorRT 10.8+ where multiple `ICumulativeLayer` instances produce incorrect outputs when operating on different axes.

## Problem Statement

When multiple cumulative sum layers are added to a TensorRT network with different axes, all layers produce the same output (using the last-configured axis) instead of respecting their individual axis configurations.

### Example

```python
# Create two cumsum layers on different axes
cumsum_axis_0 = network.add_cumulative(input, axis_0_tensor, ...)  # Should cumsum along axis 0
cumsum_axis_1 = network.add_cumulative(input, axis_1_tensor, ...)  # Should cumsum along axis 1

# Expected: Different outputs for each axis
# Actual (BUG): Both produce the same output (axis 1)
```

## Files in This Solution

### 1. Analysis and Documentation

- **`ISSUE_4551_ANALYSIS.md`** - Detailed technical analysis of the bug
  - Root cause hypotheses
  - Evidence and test case outputs
  - Impact assessment
  - Recommended fixes for TensorRT core team

- **`ISSUE_4551_FIX_GUIDE.md`** - Step-by-step fix guide for developers
  - Investigation procedures
  - Code patterns to look for
  - Implementation guidelines
  - Testing checklist

- **`ISSUE_4551_README.md`** - This file

### 2. Test Scripts

- **`test_cumsum_issue.py`** - Simple reproduction script
  - Minimal test case from the original issue report
  - Easy to run and verify the bug
  - Usage: `python test_cumsum_issue.py`

- **`test_cumsum_comprehensive.py`** - Comprehensive test suite
  - Multiple test scenarios (2D, 3D, different axis orders)
  - Detailed output and verification
  - Usage: `python test_cumsum_comprehensive.py`

### 3. Workaround Implementation

- **`cumsum_plugin_workaround.py`** - Working alternative implementation
  - Uses matrix multiplication with triangular matrix
  - Avoids the buggy `ICumulativeLayer`
  - Drop-in replacement for affected code
  - Usage: See instructions in the file

## Quick Start

### For Users: Verify the Bug

1. Install requirements:
   ```bash
   pip install tensorrt torch numpy
   ```

2. Run the simple test:
   ```bash
   python test_cumsum_issue.py
   ```

3. If you see identical outputs for both axes, the bug is present.

### For Users: Apply Workaround

1. Use the workaround implementation:
   ```python
   from cumsum_plugin_workaround import CumSumPluginWorkaround
   
   workaround = CumSumPluginWorkaround()
   output = workaround.add_cumsum_workaround(network, input_tensor, axis)
   ```

2. Or downgrade to TensorRT 10.7:
   ```bash
   pip install tensorrt==10.7.0
   ```

### For Developers: Fix the Bug

1. Read the analysis:
   ```bash
   cat ISSUE_4551_ANALYSIS.md
   ```

2. Follow the fix guide:
   ```bash
   cat ISSUE_4551_FIX_GUIDE.md
   ```

3. Implement the fix in the core TensorRT library

4. Verify with test suite:
   ```bash
   python test_cumsum_comprehensive.py
   ```

## Technical Details

### Affected Versions
- TensorRT 10.8.0 through 10.13.x (current)
- Bug introduced with "dynamic axes and improved performance" changes in 10.8

### Working Versions
- TensorRT 10.7.0 and earlier

### Root Cause (Hypothesis)
The bug is likely caused by one of:
1. Shared static variable for axis configuration across layer instances
2. Incorrect graph optimization that merges/reuses axis tensors
3. Dynamic axis support breaking the static axis case

### Impact
- **Severity**: CRITICAL
- **Type**: Silent correctness bug (no errors, just wrong results)
- **Scope**: All models with multiple CumSum operations on different axes
- **Platforms**: Both ONNX parser and native TensorRT API

## Workaround Comparison

| Solution | Pros | Cons |
|----------|------|------|
| **Downgrade to 10.7** | ✓ Simple<br>✓ Fully tested<br>✓ No code changes | ✗ Miss new features<br>✗ May have other bugs |
| **Use Workaround Plugin** | ✓ Works with latest TensorRT<br>✓ Correct results | ✗ Performance impact<br>✗ Limited to static shapes |
| **Separate Networks** | ✓ Uses official API | ✗ High overhead<br>✗ Complex integration |
| **Wait for Fix** | ✓ Official solution | ✗ Timeline uncertain<br>✗ Blocks production |

## Testing

### Test Coverage

The test suite covers:
- ✓ 2D tensors with 2 axes
- ✓ 3D tensors with 3 axes
- ✓ Different axis orderings
- ✓ Single axis (control test)
- ✓ Various tensor shapes
- ✓ Comparison with NumPy reference

### Running Tests

```bash
# Simple reproduction
python test_cumsum_issue.py

# Comprehensive suite
python test_cumsum_comprehensive.py

# Test workaround
python cumsum_plugin_workaround.py
```

### Expected Results

**With Bug (TensorRT 10.8+):**
```
✗ TEST FAILED
⚠️  ISSUE #4551 CONFIRMED: Multiple cumulative layers produce incorrect outputs
```

**After Fix:**
```
✓ All tests passed! Issue may be fixed in this TensorRT version.
```

## Contributing

If you have additional test cases or workarounds, please contribute:

1. Add test cases to `test_cumsum_comprehensive.py`
2. Document workarounds in `cumsum_plugin_workaround.py`
3. Update analysis in `ISSUE_4551_ANALYSIS.md`

## References

- **GitHub Issue**: [#4551](https://github.com/NVIDIA/TensorRT/issues/4551)
- **ONNX-TensorRT Issue**: [#1034](https://github.com/onnx/onnx-tensorrt/issues/1034)
- **TensorRT Documentation**: [ICumulativeLayer](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_cumulative_layer.html)
- **CHANGELOG**: TensorRT 10.8.0 - "Added support for dynamic axes and improved performance of CumSum operations"

## Status

- [x] Bug confirmed and reproduced
- [x] Root cause analyzed
- [x] Test suite created
- [x] Workaround implemented
- [x] Fix guide documented
- [ ] Fix implemented in core TensorRT (pending)
- [ ] Fix released (pending)

## Contact

For questions or issues:
- GitHub: Comment on issue #4551
- NVIDIA Developer Forums: [TensorRT Section](https://forums.developer.nvidia.com/c/ai/tensorrt/18)

## License

These test scripts and workarounds are provided under the same license as TensorRT OSS (Apache 2.0).

---

**Last Updated**: 2025-11-10  
**TensorRT Version Tested**: 10.8.0 - 10.13.x  
**Status**: Bug confirmed, awaiting fix from NVIDIA
