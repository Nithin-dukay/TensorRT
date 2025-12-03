# Issue #4654 Summary: Fix for Repeated `configurePlugin` Calls

## Problem
User's BF16 SDPA plugin was rebuilding the cuDNN graph on every inference because graph initialization was placed in `configurePlugin()`, which gets called repeatedly at runtime.

## Root Cause
**Misunderstanding of TensorRT Plugin API lifecycle:**

- `configurePlugin()` is called in **BOTH** build phase AND execution phase
- It's called at runtime whenever:
  - Optimization profile changes
  - Input shapes change via `setInputShape()`
  - Batch size changes

## Solution
**Use the correct API method for runtime initialization:**

### ❌ WRONG (Original Code)
```cpp
void SdpaCudnn::configurePlugin(...) {
    // Building graph here causes it to rebuild on every shape change!
    graph_ptr_ = create_sdpa_forward_graph(...);
    graph_ptr_->build(*cudnn_handle_ptr_, ...).is_good();
}
```

### ✅ CORRECT (Fixed Code)
```cpp
// Build phase - only validate formats
int32_t SdpaCudnn::configurePlugin(...) {
    // Only validate format/datatype compatibility
    // Do NOT build graph here!
    return 0;
}

// Runtime phase - build graph with caching
int32_t SdpaCudnn::onShapeChange(...) {
    ShapeInfo newShape = extractShapeInfo(in);
    
    // Only rebuild if shape changed
    if (!mGraphBuilt || newShape != mCurrentShape) {
        buildGraph(newShape);
        mCurrentShape = newShape;
    }
    return 0;
}

// Execution - just run the pre-built graph
int32_t SdpaCudnn::enqueue(...) {
    // Graph is already built, just execute
    mGraph->execute(*mCudnnHandle, variantPack, workspace);
    return 0;
}
```

## Key Concepts

### Plugin API Lifecycle

| Method | Phase | When Called | Purpose |
|--------|-------|-------------|---------|
| `configurePlugin()` | Build + Execution | Multiple times during profiling and when shapes change | Format/datatype decisions |
| `onShapeChange()` | Execution | When shapes actually change at runtime | Shape-specific initialization |
| `enqueue()` | Execution | Every inference | Execute the operation |

### Best Practices

1. **`configurePlugin()`**: Use for format/datatype validation only
2. **`onShapeChange()`**: Use for shape-dependent initialization (graph building)
3. **Cache state**: Store current shape and only rebuild when it changes
4. **Lazy initialization**: Create resources on first use in `onShapeChange()`
5. **Per-context resources**: Use `attachToContext()` for execution context isolation

## Performance Impact

### Before (Incorrect)
```
Inference 1: Build graph (100ms) + Execute (5ms) = 105ms
Inference 2: Build graph (100ms) + Execute (5ms) = 105ms
Inference 3: Build graph (100ms) + Execute (5ms) = 105ms
Total: 315ms for 3 inferences
```

### After (Correct)
```
Inference 1: Build graph (100ms) + Execute (5ms) = 105ms
Inference 2: Execute (5ms) = 5ms  [cached graph]
Inference 3: Execute (5ms) = 5ms  [cached graph]
Total: 115ms for 3 inferences (2.7x faster!)
```

## Implementation Checklist

- [x] Move graph building from `configurePlugin()` to `onShapeChange()`
- [x] Add shape caching to avoid unnecessary rebuilds
- [x] Implement shape comparison logic
- [x] Add lazy initialization for cuDNN handle
- [x] Properly implement `attachToContext()` for multi-context support
- [x] Add comprehensive error handling
- [x] Clean up resources in destructor

## Testing Strategy

1. **Single inference**: Verify graph builds once
2. **Multiple inferences (same shape)**: Verify graph reused
3. **Shape changes**: Verify graph rebuilds only when needed
4. **Multiple contexts**: Verify each context has independent resources
5. **Performance profiling**: Measure actual speedup

## Related Documentation

- **TensorRT Plugin Guide**: Section on IPluginV3 lifecycle
- **NvInferRuntime.h**: Lines 481-515 (configurePlugin docs), Lines 1104-1203 (onShapeChange docs)
- **cuDNN Frontend**: Graph building and execution API

## Common Pitfalls to Avoid

1. ❌ Building graphs in `configurePlugin()`
2. ❌ Not caching shape information
3. ❌ Rebuilding graph on every `enqueue()` call
4. ❌ Sharing resources across execution contexts without proper isolation
5. ❌ Not handling shape changes properly

## Conclusion

The fix involves understanding the TensorRT plugin lifecycle and using the appropriate API methods:
- **Build-time decisions** → `configurePlugin()`
- **Runtime initialization** → `onShapeChange()`
- **Execution** → `enqueue()`

With proper caching, the plugin now builds the graph only once per unique shape, eliminating the performance bottleneck.
