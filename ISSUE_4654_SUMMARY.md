# GitHub Issue #4654 - Quick Summary

## Problem
User's BF16 SDPA plugin rebuilds the cuDNN graph on **every inference call**, causing severe performance overhead.

## Root Cause
Graph initialization was placed in `configurePlugin()`, which is called at **both** build time and runtime (whenever shapes change).

## Solution
Move graph initialization from `configurePlugin()` to `onShapeChange()` with caching.

## Code Changes

### ❌ BEFORE (Incorrect)
```cpp
void configurePlugin(...) {
    // This gets called at runtime too!
    graph_ptr_ = create_sdpa_forward_graph(...);
    graph_ptr_->build(...);  // ❌ Rebuilt every time!
}
```

### ✅ AFTER (Correct)
```cpp
int32_t configurePlugin(...) {
    // Only validate formats/datatypes - NO graph building
    return 0;
}

int32_t onShapeChange(...) {
    // Extract current shape
    ShapeInfo newShape = extractShapeInfo(in);
    
    // Only rebuild if shape changed
    if (!mGraphInitialized || newShape != mCurrentShape) {
        initializeGraph(newShape);  // ✅ Build once per shape
        mCurrentShape = newShape;
        mGraphInitialized = true;
    }
    return 0;
}
```

## Key Points

1. **`configurePlugin()`** - Called at BUILD time and RUNTIME
   - Use ONLY for format/datatype validation
   - Do NOT initialize graphs here

2. **`onShapeChange()`** - Called at RUNTIME when shapes change
   - Build/rebuild graph here
   - Add caching to avoid unnecessary rebuilds

3. **`enqueue()`** - Called for every inference
   - Just execute the pre-built graph
   - No initialization

## Performance Impact
- **Before**: Graph rebuilt on every inference → **High overhead**
- **After**: Graph built once per unique shape → **Minimal overhead**

## Files Created
1. `ISSUE_4654_SOLUTION.md` - Complete solution with full implementation
2. `ISSUE_4654_EXAMPLE_FIX.cpp` - Side-by-side comparison with detailed comments
3. `ISSUE_4654_SUMMARY.md` - This quick reference

## Testing
1. Verify graph is built only once for fixed shapes
2. Verify graph is rebuilt only when shape actually changes
3. Profile inference time to confirm performance improvement

## References
- TensorRT Plugin API: `include/NvInferRuntime.h`
- Lines 481-515: `configurePlugin()` documentation
- Lines 1127-1145: `onShapeChange()` documentation
