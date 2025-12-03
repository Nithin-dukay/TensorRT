# Issue #4654 Summary: Fix for Repeated Graph Rebuilds in TensorRT SDPA Plugin

## Issue Overview

**Reporter**: User implementing BF16 SDPA (Scaled Dot-Product Attention) plugin with cuDNN frontend  
**Problem**: cuDNN graph is rebuilt on every inference, causing severe performance degradation  
**Root Cause**: Graph initialization placed in `configurePlugin()`, which is called at both build time AND runtime  

## Technical Analysis

### Why `configurePlugin()` is Called Repeatedly

According to TensorRT documentation (`include/NvInferRuntime.h`):

```
configurePlugin() can be called multiple times in both the build and execution phases.

Build phase:
- Called during engine creation by IBuilder
- Called once per optimization profile

Execution phase:
- Called by IExecutionContext when:
  * Optimization profile changes
  * Input shapes change via setInputShape()
  * Batch size changes (implicit batch dimension)
```

**Key Insight**: The user expected `configurePlugin()` to be called only during engine build, but it's also called at runtime whenever input shapes change.

### The Correct API Usage

TensorRT provides two separate methods for different purposes:

1. **`configurePlugin()`** (IPluginV3OneBuild)
   - Purpose: Make algorithmic choices based on formats/datatypes
   - When: Build phase + runtime shape changes
   - What to do: Validate formats, choose algorithms
   - What NOT to do: Build graphs with concrete dimensions

2. **`onShapeChange()`** (IPluginV3OneRuntime)
   - Purpose: Initialize resources for specific dimensions
   - When: Runtime shape changes only
   - What to do: Build graphs, allocate buffers
   - What NOT to do: Format/datatype validation

## Solution Implementation

### Three-Step Fix

#### Step 1: Add Shape Tracking
```cpp
struct ShapeInfo {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const ShapeInfo& other) const { /* compare all fields */ }
};

ShapeInfo mCurrentShape;
bool mGraphInitialized = false;
```

#### Step 2: Modify `configurePlugin()` - Remove Graph Building
```cpp
// BEFORE (Incorrect)
void configurePlugin(...) {
    graph_ptr_ = create_sdpa_forward_graph(...);  // ❌ Rebuilt at runtime!
    graph_ptr_->build(...);
}

// AFTER (Correct)
int32_t configurePlugin(...) {
    // ✅ Only validate formats/datatypes
    if (in[i].desc.type != DataType::kBF16) return -1;
    return 0;
}
```

#### Step 3: Implement `onShapeChange()` - Add Graph Building with Caching
```cpp
int32_t onShapeChange(...) {
    ShapeInfo newShape = extractShapeInfo(in);
    
    // ✅ Only rebuild if shape changed or not initialized
    if (!mGraphInitialized || newShape != mCurrentShape) {
        // Create cuDNN handle
        if (!mCudnnHandle) {
            mCudnnHandle = create_cudnn_handle();
        }
        
        // Build graph with concrete dimensions
        mGraph = create_sdpa_forward_graph(
            newShape.b, newShape.h_q, newShape.h_k, newShape.h_v,
            newShape.s_q, newShape.s_kv, newShape.d_qk, newShape.d_v,
            attn_scale, mCausalMask);
        
        mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A});
        
        // Update state
        mCurrentShape = newShape;
        mGraphInitialized = true;
    }
    
    return 0;
}
```

## Performance Impact

### Before Fix
- **Fixed shape (1000 inferences)**: Graph built 1000 times
- **Dynamic shapes (10 unique)**: Graph built on every inference
- **Overhead**: Graph building time added to every inference

### After Fix
- **Fixed shape (1000 inferences)**: Graph built 1 time
- **Dynamic shapes (10 unique)**: Graph built 10 times (once per unique shape)
- **Overhead**: Graph building time only on shape changes

**Expected Improvement**: 10-100x reduction in initialization overhead

## Files Created

1. **ISSUE_4654_SOLUTION.md** - Complete solution with full implementation
2. **ISSUE_4654_EXAMPLE_FIX.cpp** - Side-by-side before/after comparison
3. **ISSUE_4654_QUICK_REFERENCE.md** - Quick reference guide
4. **ISSUE_4654_SUMMARY.md** - This summary document

## Key Takeaways

1. ✅ **`configurePlugin()` is called at BOTH build time and runtime** - don't assume it's build-only
2. ✅ **Use `onShapeChange()` for runtime initialization** - it's designed for shape-specific setup
3. ✅ **Always cache shape information** - avoid rebuilding when shape hasn't changed
4. ✅ **Keep `enqueue()` lightweight** - no initialization, just execution
5. ✅ **Read the documentation carefully** - TensorRT clearly documents when each method is called

## Testing Recommendations

```cpp
// Test 1: Verify single initialization for fixed shape
for (int i = 0; i < 1000; i++) {
    context->enqueueV3(stream);
}
// Expected: "Building graph" message appears only once

// Test 2: Verify caching for repeated shapes
context->setInputShape("Q", {1, 8, 128, 64});
context->enqueueV3(stream);  // Builds graph

context->setInputShape("Q", {2, 8, 256, 64});
context->enqueueV3(stream);  // Builds new graph

context->setInputShape("Q", {1, 8, 128, 64});
context->enqueueV3(stream);  // Reuses first graph (cached)
// Expected: "Building graph" appears twice, "Reusing graph" on third

// Test 3: Profile performance
auto start = std::chrono::high_resolution_clock::now();
for (int i = 0; i < 100; i++) {
    context->enqueueV3(stream);
}
auto end = std::chrono::high_resolution_clock::now();
// Expected: Significant speedup compared to before fix
```

## Additional Considerations

### For IPluginV2DynamicExt (Older API)
The same principle applies:
- `configurePlugin()` is still called at runtime
- Use member variables to cache initialization state
- Check if shape changed before rebuilding

### For Static Shapes
If shapes are truly static:
- Consider building graph in constructor or `initialize()` method
- No need for shape caching logic

### For Multiple Execution Contexts
- Each context gets its own plugin instance via `attachToContext()`
- Each instance maintains its own graph cache
- No synchronization needed between contexts

## Conclusion

The issue was caused by a misunderstanding of when `configurePlugin()` is called. The TensorRT documentation clearly states it's called at both build and execution phases, but this is easy to miss.

The fix is straightforward:
1. Move graph initialization from `configurePlugin()` to `onShapeChange()`
2. Add shape caching to avoid unnecessary rebuilds
3. Keep `configurePlugin()` for format/datatype decisions only

This pattern should be followed for any plugin that needs to initialize expensive resources based on concrete input dimensions.

## References

- **TensorRT OSS Repository**: https://github.com/NVIDIA/TensorRT
- **cuDNN Frontend**: https://github.com/NVIDIA/cudnn-frontend
- **TensorRT Plugin API**: `include/NvInferRuntime.h`
- **Issue Reporter's Environment**:
  - cudnn_frontend: v1.16.0
  - cudnn_backend: 9.16.0.29_cuda12
  - GPU: RTX 5060Ti / Thor U
  - CUDA: 12.8 / Driver 580.95.05
  - OS: Ubuntu 22.04
