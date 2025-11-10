# GitHub Issue #4551 Analysis: Incorrect CumSum outputs since TensorRT 10.8+

## Issue Summary

Multiple `ICumulativeLayer` instances in the same network produce incorrect outputs when operating on different axes. The layers appear to share the same axis configuration, causing all cumulative operations to execute on the same axis regardless of their individual axis tensor settings.

## Root Cause Analysis

### Timeline
- **TensorRT 10.7 and earlier**: CumSum operations work correctly
- **TensorRT 10.8+**: Bug introduced with "dynamic axes and improved performance" changes

### Symptoms
When multiple cumulative layers are added to a network:
```python
cumulative_0 = network.add_cumulative(input, axis_0_tensor, ...)  # axis=0
cumulative_1 = network.add_cumulative(input, axis_1_tensor, ...)  # axis=1
```

**Expected behavior:**
- `cumulative_0` should perform cumsum along axis 0
- `cumulative_1` should perform cumsum along axis 1

**Actual behavior (TensorRT 10.8+):**
- Both layers produce the same output (cumsum along axis 1)
- The axis configuration appears to be shared or overwritten

### Technical Analysis

The issue is in the core TensorRT library (closed-source), specifically in the `ICumulativeLayer` implementation. The CHANGELOG for TensorRT 10.8.0 states:

> "Added support for dynamic axes and improved performance of `CumSum` operations."

This optimization likely introduced a bug where:

1. **Hypothesis 1: Shared Axis State**
   - Multiple cumulative layers may be sharing a common axis configuration buffer
   - The last-set axis value overwrites previous configurations
   - This would be a classic state-sharing bug in the optimization code

2. **Hypothesis 2: Incorrect Graph Optimization**
   - The graph optimizer may be incorrectly merging or reusing cumulative operations
   - Axis tensors might not be properly tracked during optimization passes
   - The "improved performance" changes may have introduced aggressive fusion that doesn't respect axis differences

3. **Hypothesis 3: Dynamic Axis Handling Bug**
   - The new dynamic axes support may have broken the static axis case
   - Axis tensor values might not be properly captured at build time
   - The runtime may be using a cached/shared axis value instead of per-layer values

## Evidence

### Test Case Output
```
Input: [[1, 1], [1, 1], [1, 1], [1, 1]]

Expected axis=0: [[1, 1], [2, 2], [3, 3], [4, 4]]
Expected axis=1: [[1, 2], [1, 2], [1, 2], [1, 2]]

Actual axis=0:   [[1, 2], [1, 2], [1, 2], [1, 2]]  ❌ WRONG
Actual axis=1:   [[1, 2], [1, 2], [1, 2], [1, 2]]  ✓ Correct
```

Both outputs are identical, showing cumsum along axis=1, even though they should differ.

## Impact

### Severity: HIGH
- **Accuracy**: Models with multiple CumSum operations produce incorrect results
- **Silent Failure**: No warnings or errors are generated
- **Widespread**: Affects all TensorRT 10.8+ versions (10.8, 10.9, 10.10, 10.11, 10.12, 10.13)
- **Platform**: Affects both ONNX parser and native TensorRT API

### Affected Use Cases
- Transformer models with cumulative attention masks
- Time-series models with cumulative statistics
- Any model using multiple CumSum operations on different axes

## Recommended Fix (for TensorRT Core Team)

Since this is a core library bug, the fix must be implemented in the closed-source TensorRT codebase:

### Investigation Areas

1. **Check `ICumulativeLayer` implementation**
   - Review axis tensor handling in the layer implementation
   - Ensure each layer instance maintains its own axis configuration
   - Verify axis values are not shared between layer instances

2. **Review Graph Optimization Passes**
   - Check cumulative layer fusion/optimization logic added in 10.8
   - Ensure axis tensors are properly tracked during optimization
   - Verify that layers with different axes are not incorrectly merged

3. **Inspect Dynamic Axis Support**
   - Review the dynamic axes implementation for cumulative operations
   - Ensure static axis case still works correctly
   - Check if axis tensor values are properly captured at build time

### Suggested Code Pattern to Check

Look for patterns like:
```cpp
// WRONG: Shared state
static int32_t current_axis;  // ❌ Shared across instances

// CORRECT: Per-instance state
class CumulativeLayerImpl {
    int32_t axis_;  // ✓ Each instance has its own axis
};
```

### Testing Requirements

1. Add regression test with multiple cumulative layers on different axes
2. Test both static and dynamic axis configurations
3. Verify with various tensor shapes and axis values
4. Test exclusive/inclusive and forward/reverse combinations

## Workarounds

### Workaround 1: Use Single Axis Per Network (Not Practical)
Build separate engines for each axis - not feasible for production.

### Workaround 2: Downgrade to TensorRT 10.7
Use TensorRT 10.7 or earlier where the bug doesn't exist.

### Workaround 3: Custom Plugin
Implement a custom cumulative sum plugin as a temporary solution:
- Bypasses the buggy core implementation
- Requires additional development effort
- May have performance implications

### Workaround 4: Post-Processing
Compute cumulative sums outside TensorRT:
- Extract intermediate tensors
- Compute cumsum on CPU/GPU separately
- Not ideal for performance

## Verification Steps

To verify the fix:

1. Run the provided test script (`test_cumsum_issue.py`)
2. Check that both outputs match NumPy reference:
   ```python
   assert np.allclose(trt_out_0, np.cumsum(input, axis=0))
   assert np.allclose(trt_out_1, np.cumsum(input, axis=1))
   ```
3. Test with various shapes: (2,3), (4,5,6), (1,10), etc.
4. Test with different data types: float32, float16, int32
5. Test exclusive/inclusive and forward/reverse modes

## Related Issues

- ONNX-TensorRT Issue #1034: Same issue reported in onnx-tensorrt repository
- Affects both ONNX parser and native TensorRT API
- Regression introduced in TensorRT 10.8.0

## Priority

**CRITICAL** - This is a correctness bug that silently produces wrong results in production models.

## Next Steps

1. ✅ Document the issue thoroughly (this file)
2. ✅ Create reproducible test case
3. ⏳ TensorRT core team to investigate and fix
4. ⏳ Add regression tests to prevent future occurrences
5. ⏳ Release patch in next TensorRT version
