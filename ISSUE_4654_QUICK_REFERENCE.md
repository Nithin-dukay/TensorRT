# Quick Reference: TensorRT Plugin Lifecycle for Issue #4654

## Problem Summary

**Issue**: `configurePlugin()` is called repeatedly during execution, causing cuDNN graph to be rebuilt on every inference, leading to significant performance overhead.

**Root Cause**: Misunderstanding of TensorRT plugin lifecycle - placing one-time initialization in `configurePlugin()` instead of `initialize()`.

## Solution: Use the Correct Lifecycle Methods

### ❌ WRONG: Current Implementation

```cpp
void SdpaCudnn::configurePlugin(...) {
    // ❌ BAD: Creating resources in configurePlugin
    cudnn_handle_ptr_ = create_cudnn_handle();
    graph_ptr_ = create_sdpa_forward_graph(...);
    graph_ptr_->build(*cudnn_handle_ptr_, ...);  // Expensive!
    cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);
}

int32_t SdpaCudnn::enqueue(...) {
    // Execute graph
    graph_ptr_->execute(...);
}
```

**Problem**: `configurePlugin()` is called every time input shapes change at runtime, causing expensive graph rebuilds.

---

### ✅ CORRECT: Fixed Implementation

```cpp
void SdpaCudnn::configurePlugin(...) {
    // ✅ GOOD: Only store configuration parameters
    mBatch = q_shape[0];
    mHeadQ = q_shape[1];
    mSeqQ = q_shape[2];
    mDimQK = q_shape[3];
    // ... store other dimensions
    
    // Pre-calculate sizes for later use
    o_tensor_sz_ = mBatch * mHeadQ * mSeqQ * mDimV * sizeof(half);
}

int32_t SdpaCudnn::initialize() {
    // ✅ GOOD: One-time initialization
    if (mInitialized) return 0;
    
    cudnn_handle_ptr_ = create_cudnn_handle();
    graph_ptr_ = create_sdpa_forward_graph(...);
    graph_ptr_->build(*cudnn_handle_ptr_, ...);  // Called only once!
    cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);
    
    mInitialized = true;
    return 0;
}

void SdpaCudnn::terminate() {
    // ✅ GOOD: Clean up resources
    cudaFree(o_tensor_ptr_);
    graph_ptr_.reset();
    cudnn_handle_ptr_.reset();
}

int32_t SdpaCudnn::enqueue(...) {
    // ✅ GOOD: Just execute pre-built graph
    graph_ptr_->execute(...);
}
```

---

## TensorRT Plugin Lifecycle Cheat Sheet

| Method | When Called | Purpose | What to Do |
|--------|-------------|---------|------------|
| **configurePlugin()** | Multiple times during build AND runtime | Configure plugin for specific tensor shapes | ✅ Store configuration parameters<br>❌ Do NOT create resources<br>❌ Do NOT build graphs |
| **initialize()** | Once when engine is created | One-time initialization | ✅ Create handles<br>✅ Build graphs<br>✅ Allocate persistent buffers |
| **enqueue()** | Every inference | Execute the plugin | ✅ Execute pre-built graph<br>❌ Do NOT rebuild graph |
| **terminate()** | Once when engine is destroyed | Clean up resources | ✅ Free allocated memory<br>✅ Destroy handles |

---

## When is configurePlugin() Called?

### Build Phase (before initialize())
- Once per optimization profile with kOPT dimensions
- Dimensions may contain wildcards

### Execution Phase (after initialize())
- When batch size changes (implicit batch mode)
- When optimization profile changes via `setOptimizationProfileAsync()`
- **When input shape changes via `setInputShape()`** ⚠️ This is the key issue!

---

## Code Migration Checklist

- [ ] Move cuDNN handle creation from `configurePlugin()` to `initialize()`
- [ ] Move graph construction from `configurePlugin()` to `initialize()`
- [ ] Move graph building from `configurePlugin()` to `initialize()`
- [ ] Move buffer allocation from `configurePlugin()` to `initialize()`
- [ ] Keep only parameter storage in `configurePlugin()`
- [ ] Add initialization guard (`if (mInitialized) return;`)
- [ ] Implement proper cleanup in `terminate()`
- [ ] Add initialization check in `enqueue()`
- [ ] Test with fixed shapes
- [ ] Test with dynamic shapes (if applicable)

---

## Member Variables Organization

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration (set in configurePlugin)
    int64_t mBatch{0};
    int64_t mHeadQ{0};
    int64_t mSeqQ{0};
    int64_t mDimQK{0};
    // ... other dimensions
    
    // State
    bool mInitialized{false};
    
    // Resources (created in initialize, destroyed in terminate)
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_{nullptr};
    size_t o_tensor_sz_{0};
};
```

---

## Performance Impact

### Before Fix
```
configurePlugin() → Build graph (100ms)
enqueue() → Execute (5ms)
[Input shape changes]
configurePlugin() → Build graph (100ms)  ← Repeated!
enqueue() → Execute (5ms)
[Input shape changes]
configurePlugin() → Build graph (100ms)  ← Repeated!
enqueue() → Execute (5ms)
```

### After Fix
```
configurePlugin() → Store params (0.01ms)
initialize() → Build graph (100ms)  ← Only once!
enqueue() → Execute (5ms)
[Input shape changes]
configurePlugin() → Store params (0.01ms)
enqueue() → Execute (5ms)  ← No rebuild!
[Input shape changes]
configurePlugin() → Store params (0.01ms)
enqueue() → Execute (5ms)  ← No rebuild!
```

**Result**: Eliminates 100ms overhead on every shape change!

---

## Dynamic Shape Handling

If you need to support dynamic shapes, you have two options:

### Option 1: Build for Maximum Dimensions
```cpp
int32_t initialize() {
    // Build graph with maximum dimensions from profile
    // Graph can handle any size within range
    graph_ptr_ = create_sdpa_forward_graph(
        maxBatch, mHeadQ, mHeadK, mHeadV,
        maxSeq, maxSeq, mDimQK, mDimV, ...
    );
}
```

### Option 2: Rebuild on Shape Change (if necessary)
```cpp
void configurePlugin(...) {
    bool shapeChanged = (mBatch != newBatch || mSeqQ != newSeq);
    if (shapeChanged && mInitialized) {
        mNeedsRebuild = true;
    }
    mBatch = newBatch;
    mSeqQ = newSeq;
}

int32_t enqueue(...) {
    if (mNeedsRebuild) {
        terminate();
        initialize();
        mNeedsRebuild = false;
    }
    // Execute...
}
```

---

## Common Mistakes to Avoid

1. ❌ Creating resources in `configurePlugin()`
2. ❌ Building graphs in `configurePlugin()`
3. ❌ Forgetting to implement `terminate()`
4. ❌ Not checking initialization in `enqueue()`
5. ❌ Copying initialized resources in copy constructor
6. ❌ Not handling dynamic shapes properly

---

## Testing Checklist

- [ ] Profile to verify graph is built only once
- [ ] Test with fixed input shapes
- [ ] Test with dynamic input shapes
- [ ] Test with multiple execution contexts
- [ ] Verify no memory leaks (use cuda-memcheck)
- [ ] Measure inference latency improvement
- [ ] Test serialization/deserialization

---

## Expected Performance Improvement

For typical SDPA plugin with BF16:
- **Graph build time**: 50-200ms (one-time cost)
- **Execution time**: 1-10ms per inference
- **Overhead eliminated**: 50-200ms per shape change

**Impact**: 10-100x speedup when input shapes change frequently!

---

## References

- TensorRT Plugin API: `include/NvInferRuntime.h` lines 481-515
- Plugin Lifecycle: `include/NvInferRuntimePlugin.h` lines 280-310
- Full solution: `ISSUE_4654_SOLUTION.md`
- Example code: `ISSUE_4654_EXAMPLE_IMPLEMENTATION.cpp`
