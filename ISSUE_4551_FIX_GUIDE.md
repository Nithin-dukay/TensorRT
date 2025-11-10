# Fix Guide for GitHub Issue #4551

## Quick Reference

**Issue**: Multiple `ICumulativeLayer` instances produce incorrect outputs in TensorRT 10.8+  
**Status**: Confirmed bug in core TensorRT library  
**Severity**: CRITICAL - Silent correctness bug  
**Affected Versions**: TensorRT 10.8.0 through 10.13.x  
**Working Versions**: TensorRT 10.7.0 and earlier  

## For Users: Immediate Actions

### Option 1: Downgrade (Recommended for Production)
```bash
pip install tensorrt==10.7.0
```

### Option 2: Use Workaround (If Downgrade Not Possible)
Use the provided workaround implementation:
```python
from cumsum_plugin_workaround import CumSumPluginWorkaround

# Instead of:
# cumsum_layer = network.add_cumulative(input, axis_tensor, ...)

# Use:
workaround = CumSumPluginWorkaround()
output = workaround.add_cumsum_workaround(network, input, axis)
```

### Option 3: Separate Networks
Build separate TensorRT engines for each axis (not recommended - significant overhead).

## For TensorRT Developers: Investigation Guide

### Step 1: Reproduce the Bug

Run the provided test script:
```bash
python test_cumsum_issue.py
```

Expected output showing the bug:
```
TensorRT cumsum axis=0:
[[1. 2.]
 [1. 2.]
 [1. 2.]
 [1. 2.]]

TensorRT cumsum axis=1:
[[1. 2.]
 [1. 2.]
 [1. 2.]
 [1. 2.]]
```

Both outputs are identical (axis=1 result), but axis=0 should be:
```
[[1. 1.]
 [2. 2.]
 [3. 3.]
 [4. 4.]]
```

### Step 2: Locate the Bug

The bug is in the core TensorRT library (closed-source). Key areas to investigate:

#### A. ICumulativeLayer Implementation
File: `src/layers/CumulativeLayer.cpp` (or similar)

Look for:
1. **Shared state between layer instances**
   ```cpp
   // WRONG - shared across instances
   static int32_t s_axis;
   
   // CORRECT - per-instance
   class CumulativeLayerImpl {
       int32_t m_axis;
   };
   ```

2. **Axis tensor value capture**
   ```cpp
   // Check if axis value is properly captured at build time
   // and stored per-layer-instance
   void CumulativeLayer::configure(const Dims& inputDims, const Weights& axisWeights) {
       // Ensure this stores axis in member variable, not static/global
       this->m_axis = *static_cast<const int32_t*>(axisWeights.values);
   }
   ```

3. **Kernel launch parameters**
   ```cpp
   // Verify each layer uses its own axis value
   void CumulativeLayer::enqueue(...) {
       // Should use this->m_axis, not a shared variable
       launchCumsumKernel(..., this->m_axis, ...);
   }
   ```

#### B. Graph Optimization Passes
File: `src/optimizer/GraphOptimizer.cpp` (or similar)

The CHANGELOG mentions "improved performance" for CumSum in 10.8. Check:

1. **Layer fusion logic**
   ```cpp
   // Check if cumulative layers are being incorrectly merged
   bool canFuseCumulativeLayers(Layer* a, Layer* b) {
       // Must check that axes match!
       if (a->getAxis() != b->getAxis()) {
           return false;  // Cannot fuse layers with different axes
       }
       // ... other checks
   }
   ```

2. **Axis tensor handling during optimization**
   ```cpp
   // Ensure axis tensors are not being shared/deduplicated incorrectly
   void optimizeCumulativeOps(Graph& graph) {
       // Each cumulative layer must maintain its own axis configuration
       // even if axis values are the same
   }
   ```

#### C. Dynamic Axes Support (Added in 10.8)
File: `src/layers/CumulativeLayer.cpp`

The dynamic axes feature may have broken static axes:

1. **Check axis value resolution**
   ```cpp
   int32_t CumulativeLayer::getAxisValue() {
       if (m_axisTensor->isConstant()) {
           // Static case - must return correct value per instance
           return m_axisValue;  // Not a shared variable!
       } else {
           // Dynamic case
           return resolveAxisAtRuntime();
       }
   }
   ```

2. **Verify build-time vs runtime axis handling**
   ```cpp
   // At build time, constant axis tensors should be evaluated
   // and stored per-layer
   void CumulativeLayer::build() {
       if (m_axisTensor->isConstant()) {
           m_axisValue = evaluateConstantTensor(m_axisTensor);
           // Store in member variable, not static!
       }
   }
   ```

### Step 3: Root Cause Patterns to Look For

#### Pattern 1: Static Variable Bug
```cpp
// WRONG - This is likely the bug
class CumulativeLayerImpl {
    static int32_t s_currentAxis;  // ❌ Shared across all instances!
    
    void setAxis(int32_t axis) {
        s_currentAxis = axis;  // Last layer wins!
    }
    
    void execute() {
        cumsum_kernel(..., s_currentAxis, ...);  // All layers use same axis
    }
};
```

#### Pattern 2: Incorrect Optimization
```cpp
// WRONG - Aggressive deduplication
void optimizeConstants(Graph& graph) {
    // Don't deduplicate axis tensors for different cumulative layers!
    for (auto* layer : graph.getCumulativeLayers()) {
        // Each layer needs its own axis tensor reference
        // even if values are identical
    }
}
```

#### Pattern 3: Cache Pollution
```cpp
// WRONG - Cached kernel configuration
class CumulativeKernelCache {
    static KernelConfig s_lastConfig;  // ❌ Shared cache!
    
    KernelConfig getConfig(int32_t axis) {
        if (s_lastConfig.isValid()) {
            return s_lastConfig;  // Returns wrong config!
        }
        // ...
    }
};
```

### Step 4: Implement the Fix

Based on the root cause, implement the appropriate fix:

#### Fix for Pattern 1: Remove Static Variables
```cpp
// CORRECT
class CumulativeLayerImpl {
    int32_t m_axis;  // ✓ Per-instance member variable
    
    void setAxis(int32_t axis) {
        m_axis = axis;  // Each instance has its own axis
    }
    
    void execute() {
        cumsum_kernel(..., m_axis, ...);  // Uses correct axis
    }
};
```

#### Fix for Pattern 2: Preserve Axis Tensors
```cpp
// CORRECT
void optimizeConstants(Graph& graph) {
    // Don't merge axis tensors for cumulative layers
    for (auto* layer : graph.getCumulativeLayers()) {
        layer->preserveAxisTensor();  // Keep separate
    }
}
```

#### Fix for Pattern 3: Per-Layer Caching
```cpp
// CORRECT
class CumulativeLayerImpl {
    KernelConfig m_kernelConfig;  // ✓ Per-instance cache
    
    void execute() {
        if (!m_kernelConfig.isValid()) {
            m_kernelConfig = buildKernelConfig(m_axis);
        }
        launchKernel(m_kernelConfig);
    }
};
```

### Step 5: Add Regression Tests

Add tests to prevent future regressions:

```cpp
// Test: Multiple cumulative layers with different axes
TEST(CumulativeLayerTest, MultipleAxesDifferentValues) {
    // Create network with cumsum on axis 0 and axis 1
    auto* input = network->addInput("input", DataType::kFLOAT, Dims{4, 2});
    
    auto* axis0 = network->addConstant(Dims{}, Weights{DataType::kINT32, &zero, 1});
    auto* cumsum0 = network->addCumulative(*input, *axis0->getOutput(0), 
                                           CumulativeOperation::kSUM, false, false);
    
    auto* axis1 = network->addConstant(Dims{}, Weights{DataType::kINT32, &one, 1});
    auto* cumsum1 = network->addCumulative(*input, *axis1->getOutput(0),
                                           CumulativeOperation::kSUM, false, false);
    
    // Build and run
    auto engine = buildEngine(network);
    auto outputs = runInference(engine, inputData);
    
    // Verify each output is correct
    EXPECT_TRUE(matchesReference(outputs[0], referenceCumsum(inputData, 0)));
    EXPECT_TRUE(matchesReference(outputs[1], referenceCumsum(inputData, 1)));
}

TEST(CumulativeLayerTest, ThreeAxes3DTensor) {
    // Test with 3D tensor and all three axes
    // ...
}

TEST(CumulativeLayerTest, ReverseOrderAxes) {
    // Test axes added in reverse order (1, 0)
    // ...
}
```

### Step 6: Verify the Fix

Run all test cases:
```bash
# Original reproduction case
python test_cumsum_issue.py

# Comprehensive test suite
python test_cumsum_comprehensive.py

# Internal TensorRT tests
./build/test_cumulative_layer
```

All tests should pass with correct outputs.

## For Code Reviewers: Checklist

When reviewing the fix, verify:

- [ ] No static or global variables used for axis storage
- [ ] Each `ICumulativeLayer` instance has its own axis member variable
- [ ] Axis tensor values are captured at build time and stored per-instance
- [ ] Graph optimization doesn't incorrectly merge layers with different axes
- [ ] Kernel launch uses per-instance axis value
- [ ] Dynamic axis support doesn't break static axis case
- [ ] Regression tests added for multiple axes scenarios
- [ ] All existing tests still pass
- [ ] Performance is not significantly degraded

## Timeline

1. **Immediate** (Day 1-2):
   - Reproduce and confirm the bug ✓
   - Identify root cause
   - Implement fix

2. **Short-term** (Week 1):
   - Code review and testing
   - Add regression tests
   - Prepare patch release

3. **Release** (Week 2-3):
   - Release TensorRT 10.13.4 (or 10.14.0) with fix
   - Update documentation
   - Notify affected users

## Communication

### Internal Bug Tracking
- NVIDIA Internal Bug ID: [To be assigned]
- Priority: P0 (Critical correctness bug)
- Assigned to: TensorRT Core Team

### External Communication
- GitHub Issue: #4551
- ONNX-TensorRT Issue: #1034
- Release notes: Document fix in next release

## Additional Resources

- Test script: `test_cumsum_issue.py`
- Comprehensive tests: `test_cumsum_comprehensive.py`
- Workaround: `cumsum_plugin_workaround.py`
- Analysis: `ISSUE_4551_ANALYSIS.md`
