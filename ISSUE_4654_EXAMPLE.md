# Issue #4654: Before and After Comparison

## Problem: Graph Rebuilt on Every Inference

### ❌ INCORRECT Implementation (Original Code)

```cpp
// WRONG: Initializing graph in configurePlugin()
void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    // Extract shapes
    std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
    int64_t b = q_shape[0];
    int64_t h_q = q_shape[1];
    // ... extract other dimensions
    
    float attn_scale = 1 / sqrt(d_qk);
    
    // ❌ PROBLEM: Creating handle every time configurePlugin is called
    cudnn_handle_ptr_ = create_cudnn_handle();
    
    // ❌ PROBLEM: Building graph every time configurePlugin is called
    graph_ptr_ = create_sdpa_forward_graph(b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v, attn_scale, true);
    if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
        LFATAL("graph is not good.");
    }
    
    // ❌ PROBLEM: Allocating output tensor every time
    o_tensor_sz_ = b * h_q * s_q * d_v * sizeof(half);
    CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
}

int32_t SdpaCudnn::enqueue(...) noexcept {
    // Execute graph
    if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
        LFATAL("SDPA CUDNN graph execution failed.");
    }
    return 0;
}
```

**Why This is Wrong:**

According to TensorRT documentation, `configurePlugin()` is called:
- During engine building (multiple times for profiling)
- **During runtime when shapes change** (optimization profile changes, `setInputShape()` calls)

This means the graph gets rebuilt unnecessarily, causing:
- ⚠️ High latency on every inference
- ⚠️ Memory leaks (old handles/graphs not freed)
- ⚠️ Wasted GPU resources

---

## ✅ CORRECT Implementation (Fixed Code)

### Step 1: Use `configurePlugin()` for Build-Time Validation Only

```cpp
// ✅ CORRECT: Only validate formats during build phase
int32_t SdpaCudnn::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                                   DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    // Validate inputs
    if (nbInputs != 3 || nbOutputs != 1) {
        return -1;
    }
    
    // ✅ Only validate data types and formats - NO resource initialization
    for (int32_t i = 0; i < nbInputs; ++i) {
        if (in[i].desc.type != DataType::kBF16) {
            return -1;
        }
    }
    
    std::cout << "[BUILD PHASE] configurePlugin - validation only" << std::endl;
    return 0;
}
```

### Step 2: Use `onShapeChange()` for Runtime Initialization with Caching

```cpp
// ✅ CORRECT: Initialize resources in onShapeChange() with caching
int32_t SdpaCudnn::onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                                 PluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    // Extract current shape
    ShapeInfo newShape = extractShapeInfo(in);
    
    // ✅ KEY OPTIMIZATION: Check if shape changed
    if (mGraphInitialized && newShape == mCurrentShape) {
        std::cout << "[RUNTIME] Shape unchanged - reusing graph" << std::endl;
        return 0;  // Reuse existing graph!
    }
    
    std::cout << "[RUNTIME] Shape changed - rebuilding graph" << std::endl;
    
    // ✅ Only rebuild when necessary
    initializeGraph(newShape);
    mCurrentShape = newShape;
    mGraphInitialized = true;
    
    return 0;
}
```

### Step 3: Add Shape Caching Structure

```cpp
// Helper structure to track shape changes
struct ShapeInfo {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    
    bool operator==(const ShapeInfo& other) const {
        return b == other.b && h_q == other.h_q && h_k == other.h_k &&
               h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
               d_qk == other.d_qk && d_v == other.d_v;
    }
};

// Member variables
ShapeInfo mCurrentShape;
bool mGraphInitialized{false};
std::shared_ptr<cudnnHandle_t> mCudnnHandle;
std::shared_ptr<fe::graph::Graph> mGraph;
```

### Step 4: Efficient Graph Initialization

```cpp
void SdpaCudnn::initializeGraph(const ShapeInfo& shape) {
    // ✅ Create handle once
    if (!mCudnnHandle) {
        mCudnnHandle = createCudnnHandle();
    }
    
    // ✅ Build graph for new shape
    mGraph = createSdpaGraph(shape);
    if (!mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A}).is_good()) {
        throw std::runtime_error("Failed to build graph");
    }
    
    // ✅ Allocate output buffer (reuse if size unchanged)
    size_t newSize = shape.b * shape.h_q * shape.s_q * shape.d_v * sizeof(uint16_t);
    if (mOutputTensorPtr == nullptr || newSize != mOutputTensorSize) {
        if (mOutputTensorPtr) cudaFree(mOutputTensorPtr);
        cudaMalloc(&mOutputTensorPtr, newSize);
        mOutputTensorSize = newSize;
    }
}
```

---

## Performance Comparison

### Before (Incorrect):
```
Inference 1: configurePlugin() → Build graph (100ms) → enqueue() (5ms)
Inference 2: configurePlugin() → Build graph (100ms) → enqueue() (5ms)
Inference 3: configurePlugin() → Build graph (100ms) → enqueue() (5ms)
...
Total time for 100 inferences: ~10,500ms
```

### After (Correct):
```
Inference 1: onShapeChange() → Build graph (100ms) → enqueue() (5ms)
Inference 2: onShapeChange() → Cache hit! (0ms) → enqueue() (5ms)
Inference 3: onShapeChange() → Cache hit! (0ms) → enqueue() (5ms)
...
Total time for 100 inferences: ~600ms (17.5x faster!)
```

---

## Execution Flow Diagram

### Build Time (Engine Creation)
```
IBuilder
  ├─→ configurePlugin() [Profile 1 - kMIN/kOPT/kMAX]
  │     └─→ Validate formats only ✅
  ├─→ configurePlugin() [Profile 2 - kMIN/kOPT/kMAX]
  │     └─→ Validate formats only ✅
  └─→ onShapeChange() [Profile 1 - kOPT dimensions]
        └─→ Build graph for optimal shape ✅
```

### Runtime (Inference)
```
IExecutionContext
  ├─→ First inference
  │     ├─→ onShapeChange() [actual input shape]
  │     │     └─→ Build graph (shape differs from build time)
  │     └─→ enqueue() → Execute ✅
  │
  ├─→ Second inference (same shape)
  │     └─→ enqueue() → Execute ✅ (no onShapeChange call!)
  │
  └─→ Third inference (different shape)
        ├─→ onShapeChange() [new shape]
        │     └─→ Rebuild graph (shape changed)
        └─→ enqueue() → Execute ✅
```

---

## Key Takeaways

### 1. **Understand Plugin Lifecycle**
- `configurePlugin()` = Build phase (format decisions)
- `onShapeChange()` = Runtime phase (resource initialization)

### 2. **Implement Caching**
- Track current shape
- Only rebuild when shapes actually change
- Reuse handles and buffers

### 3. **Proper Resource Management**
- Create cuDNN handle once
- Free resources in destructor
- Handle shape changes efficiently

### 4. **When `onShapeChange()` is Called**
- First inference after engine creation
- When `setOptimizationProfile()` is called
- When `setInputShape()` is called
- **NOT called** if shapes remain constant

---

## Quick Reference: Which Method to Use?

| Task | Method | Phase |
|------|--------|-------|
| Validate data types/formats | `configurePlugin()` | Build |
| Make algorithmic choices | `configurePlugin()` | Build |
| Create cuDNN handles | `onShapeChange()` | Runtime |
| Build execution graphs | `onShapeChange()` | Runtime |
| Allocate buffers | `onShapeChange()` | Runtime |
| Execute inference | `enqueue()` | Runtime |
| Clone for new context | `attachToContext()` | Runtime |

---

## Testing Your Fix

```cpp
// Test 1: Fixed shapes (most common case)
for (int i = 0; i < 100; i++) {
    context->enqueueV3(stream);
    // Expected: onShapeChange() called only once (first iteration)
}

// Test 2: Dynamic shapes
for (int i = 0; i < 100; i++) {
    if (i % 10 == 0) {
        context->setInputShape("input", newShape);
        // Expected: onShapeChange() called every 10 iterations
    }
    context->enqueueV3(stream);
}

// Test 3: Multiple contexts
auto ctx1 = engine->createExecutionContext();
auto ctx2 = engine->createExecutionContext();
// Expected: Each context has its own graph (via attachToContext/clone)
```

---

## Summary

The fix is simple but critical:

1. ❌ **Don't** initialize resources in `configurePlugin()`
2. ✅ **Do** initialize resources in `onShapeChange()`
3. ✅ **Do** cache shapes and reuse graphs when possible
4. ✅ **Do** understand the TensorRT plugin lifecycle

This change transforms your plugin from rebuilding the graph on every inference to building it only once (or when shapes change), resulting in **10-20x performance improvement** for typical workloads!
