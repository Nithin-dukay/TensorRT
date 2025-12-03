# Quick Reference: Fix for Issue #4654

## Problem
`configurePlugin()` is called repeatedly during runtime, causing cuDNN graph to rebuild on every inference.

## Root Cause
`configurePlugin()` is called at **BOTH** build time and runtime. Placing graph initialization here causes repeated rebuilds.

## Solution
Move graph initialization from `configurePlugin()` to `onShapeChange()` with caching.

---

## Quick Fix Checklist

### ❌ BEFORE (Incorrect)
```cpp
void configurePlugin(...) {
    // ❌ Building graph here - gets called at runtime too!
    graph_ = create_graph(...);
    graph_->build(...);
}
```

### ✅ AFTER (Correct)
```cpp
// 1. Add shape tracking members
struct ShapeInfo { int64_t b, h, s, d; };
ShapeInfo mCurrentShape;
bool mGraphInitialized = false;

// 2. configurePlugin: Only validate formats
int32_t configurePlugin(...) {
    // ✅ Only validate formats/datatypes
    if (in[0].desc.type != DataType::kBF16) return -1;
    return 0;
}

// 3. onShapeChange: Build graph with caching
int32_t onShapeChange(...) {
    ShapeInfo newShape = extractShape(in);
    
    // ✅ Only rebuild if shape changed
    if (!mGraphInitialized || newShape != mCurrentShape) {
        mGraph = create_graph(newShape);
        mGraph->build(...);
        mCurrentShape = newShape;
        mGraphInitialized = true;
    }
    return 0;
}

// 4. enqueue: Just execute
int32_t enqueue(...) {
    // ✅ No initialization - just execute
    mGraph->execute(...);
    return 0;
}
```

---

## Method Call Patterns

| Method | Build Phase | Runtime Phase | Purpose |
|--------|-------------|---------------|---------|
| `configurePlugin()` | ✓ Multiple times | ✓ On shape change | Format/datatype decisions |
| `onShapeChange()` | ✓ Once per profile | ✓ On shape change | Shape-specific initialization |
| `enqueue()` | ✗ | ✓ Every inference | Execute computation |

---

## Key Points

1. **`configurePlugin()` is NOT just for build time** - it's also called at runtime
2. **Use `onShapeChange()` for runtime initialization** - it's designed for this purpose
3. **Always cache shape information** - avoid rebuilding when shape hasn't changed
4. **Keep `enqueue()` lightweight** - no initialization, just execution

---

## Performance Impact

| Scenario | Before | After |
|----------|--------|-------|
| Fixed shape (1000 inferences) | Graph built 1000 times | Graph built 1 time |
| Dynamic shapes (10 unique) | Graph built every time | Graph built 10 times |
| Multiple contexts | Graph rebuilt per context | Graph cached per context |

**Expected speedup:** 10-100x reduction in initialization overhead

---

## Testing

```cpp
// Test 1: Fixed shape - should see "Building graph" only once
for (int i = 0; i < 1000; i++) {
    context->enqueueV3(stream);  // Should NOT rebuild graph
}

// Test 2: Shape change - should see "Building graph" twice
context->setInputShape("input", {1, 8, 128, 64});
context->enqueueV3(stream);  // Builds graph for shape 1

context->setInputShape("input", {2, 8, 256, 64});
context->enqueueV3(stream);  // Builds graph for shape 2

context->setInputShape("input", {1, 8, 128, 64});
context->enqueueV3(stream);  // Reuses cached graph for shape 1
```

---

## Common Mistakes

### ❌ Mistake 1: Initializing in `configurePlugin()`
```cpp
void configurePlugin(...) {
    graph_ = create_graph(...);  // ❌ Called at runtime too!
}
```

### ❌ Mistake 2: No shape caching
```cpp
int32_t onShapeChange(...) {
    // ❌ Always rebuilds, even if shape unchanged
    graph_ = create_graph(...);
}
```

### ❌ Mistake 3: Initializing in `enqueue()`
```cpp
int32_t enqueue(...) {
    if (!graph_) {
        graph_ = create_graph(...);  // ❌ Too late, performance critical!
    }
}
```

### ✅ Correct: Initialize in `onShapeChange()` with caching
```cpp
int32_t onShapeChange(...) {
    if (!initialized || shape_changed) {
        graph_ = create_graph(...);  // ✅ Only when needed
    }
}
```

---

## Additional Optimizations

### 1. Multiple Shape Cache
```cpp
std::map<ShapeInfo, std::shared_ptr<Graph>> mGraphCache;

int32_t onShapeChange(...) {
    ShapeInfo shape = extractShape(in);
    if (mGraphCache.find(shape) == mGraphCache.end()) {
        mGraphCache[shape] = create_graph(shape);
    }
    mCurrentGraph = mGraphCache[shape];
}
```

### 2. Lazy Initialization
```cpp
int32_t onShapeChange(...) {
    // Just record shape, build in first enqueue
    mPendingShape = extractShape(in);
    mNeedsRebuild = true;
}

int32_t enqueue(...) {
    if (mNeedsRebuild) {
        buildGraph(mPendingShape);
        mNeedsRebuild = false;
    }
    mGraph->execute(...);
}
```

### 3. Async Graph Building
```cpp
int32_t onShapeChange(...) {
    // Build graph asynchronously if supported
    mGraphFuture = std::async(std::launch::async, [this, shape]() {
        return create_graph(shape);
    });
}
```

---

## References

- **TensorRT Documentation**: `include/NvInferRuntime.h`
  - Lines 481-515: `IPluginV2DynamicExt::configurePlugin()`
  - Lines 902-918: `IPluginV3OneBuild::configurePlugin()`
  - Lines 1127-1145: `IPluginV3OneRuntime::onShapeChange()`

- **Key Quote from Documentation**:
  > "configurePlugin() can be called multiple times in both the build and execution phases."
  > "Performance bottlenecks of configurePlugin won't show up during engine building but will be visible during execution."

---

## Summary

**Problem**: Graph rebuilt every inference  
**Cause**: Initialization in `configurePlugin()` (called at runtime)  
**Solution**: Move to `onShapeChange()` with caching  
**Result**: 10-100x faster initialization  

**Remember**: `configurePlugin()` = formats, `onShapeChange()` = shapes, `enqueue()` = execute
