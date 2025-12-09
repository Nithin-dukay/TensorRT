# Quick Fix Guide for Issue #4654

## Problem Summary
`configurePlugin()` is called repeatedly during execution, causing expensive cuDNN graph rebuilds on every inference.

## Root Cause
TensorRT calls `configurePlugin()` not only during engine build, but also at runtime when:
- Input shapes change
- Batch size changes
- Optimization profile changes

## Solution: Add Dimension Caching

### Step 1: Add Cache Members to Your Plugin Class

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Add these members:
    struct GraphConfig {
        int64_t b = -1, h_q = -1, h_k = -1, h_v = -1;
        int64_t s_q = -1, s_kv = -1, d_qk = -1, d_v = -1;
        
        bool operator==(const GraphConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool isValid() const {
            return b > 0 && h_q > 0 && h_k > 0 && h_v > 0 && 
                   s_q > 0 && s_kv > 0 && d_qk > 0 && d_v > 0;
        }
    };
    
    GraphConfig cached_config_;
    bool graph_built_ = false;
};
```

### Step 2: Modify `configurePlugin()` to Check Cache

```cpp
void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    // Extract dimensions
    GraphConfig current_config;
    current_config.b = get_dim(inputDesc[0], 0);
    current_config.h_q = get_dim(inputDesc[0], 1);
    // ... extract all dimensions
    
    // Check if dimensions are valid
    if (!current_config.isValid()) {
        return;  // Skip if dimensions not concrete yet
    }
    
    // *** KEY FIX: Check cache before rebuilding ***
    if (graph_built_ && current_config == cached_config_) {
        return;  // Skip rebuild - dimensions unchanged!
    }
    
    // Dimensions changed - rebuild graph
    graph_ptr_ = create_sdpa_forward_graph(/* params */);
    graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A});
    
    // Update cache
    cached_config_ = current_config;
    graph_built_ = true;
}
```

### Step 3: Move One-Time Setup to `initialize()`

```cpp
int32_t SdpaCudnn::initialize() noexcept {
    // Create cuDNN handle here (called once)
    if (cudnn_handle_ptr_ == nullptr) {
        cudnn_handle_ptr_ = create_cudnn_handle();
    }
    return 0;
}
```

### Step 4: Clean Up in `terminate()`

```cpp
void SdpaCudnn::terminate() noexcept {
    graph_ptr_.reset();
    cudnn_handle_ptr_.reset();
    if (o_tensor_ptr_) cudaFree(o_tensor_ptr_);
    cached_config_ = GraphConfig{};
    graph_built_ = false;
}
```

### Step 5: Update `clone()` to Copy Cache

```cpp
nvinfer1::IPluginV2DynamicExt* SdpaCudnn::clone() const noexcept {
    auto* plugin = new SdpaCudnn(/* params */);
    plugin->cached_config_ = cached_config_;
    plugin->graph_built_ = graph_built_;
    return plugin;
}
```

## Before vs After

### Before (Broken)
```
Inference 1: configurePlugin() → build graph (100ms) → enqueue (10ms)
Inference 2: configurePlugin() → build graph (100ms) → enqueue (10ms)
Inference 3: configurePlugin() → build graph (100ms) → enqueue (10ms)
Total: 330ms for 3 inferences
```

### After (Fixed)
```
Inference 1: configurePlugin() → build graph (100ms) → enqueue (10ms)
Inference 2: configurePlugin() → skip rebuild → enqueue (10ms)
Inference 3: configurePlugin() → skip rebuild → enqueue (10ms)
Total: 130ms for 3 inferences (2.5x faster!)
```

## Testing

```cpp
// Test 1: Same dimensions - should not rebuild
plugin->configurePlugin(desc1, ...);  // Builds graph
plugin->configurePlugin(desc1, ...);  // Should skip (add logging to verify)

// Test 2: Different dimensions - should rebuild
plugin->configurePlugin(desc1, ...);  // Builds graph
plugin->configurePlugin(desc2, ...);  // Should rebuild
```

## Common Mistakes to Avoid

❌ **Don't** rebuild graph in `enqueue()` - it's called every inference
❌ **Don't** assume `configurePlugin()` is called only once
❌ **Don't** forget to update cache after rebuilding
✅ **Do** check cache before expensive operations
✅ **Do** handle wildcard dimensions (return early if not valid)
✅ **Do** copy cache state in `clone()`

## Performance Expectations

- **Fixed shapes**: 10-100x speedup (graph built once)
- **Dynamic shapes**: Speedup depends on how often shapes change
- **Multiple profiles**: Graph rebuilt per profile (expected)

## Additional Resources

- Full analysis: `ISSUE_4654_ANALYSIS_AND_SOLUTION.md`
- Complete example: `ISSUE_4654_EXAMPLE_IMPLEMENTATION.cpp`
- TensorRT docs: `include/NvInferRuntime.h` lines 481-515
