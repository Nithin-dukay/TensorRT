# Issue #4654: Fix for `configurePlugin` Being Called Repeatedly

## Problem Analysis

### Root Cause
According to the TensorRT documentation (`include/NvInferRuntime.h` lines 481-515), `configurePlugin()` is called in **both build and execution phases**:

1. **Build Phase** (during engine creation by IBuilder):
   - Called once per profile with kOPT dimensions
   - Used for algorithmic choices based on formats and dimension bounds

2. **Execution Phase** (during runtime by IExecutionContext):
   - Called when batch size changes (if `hasImplicitBatchDimension()` returns true)
   - Called when optimization profile changes via `setOptimizationProfileAsync()`
   - Called when input shape changes via `setInputShape()`

**The issue**: The user is placing expensive graph construction logic in `configurePlugin()`, which gets called repeatedly during execution phase, causing significant overhead.

### Why This Happens
From the documentation:
> "IExecutionContext will call this during the next subsequent instance enqueue[V2]() or execute[V2]() if:
> - The batch size is changed from previous call of execute()/enqueue()
> - The optimization profile is changed via setOptimizationProfileAsync()
> - An input execution binding is changed via setInputShape()"

This means every time the input shape changes (common in dynamic shape scenarios), `configurePlugin()` is invoked, rebuilding the entire cuDNN graph.

## Solution

The solution is to implement **lazy initialization with caching** based on input dimensions. Only rebuild the graph when dimensions actually change.

### Implementation Strategy

1. **Cache the graph configuration**: Store the dimensions used to build the current graph
2. **Check before rebuilding**: Compare current dimensions with cached dimensions
3. **Only rebuild when necessary**: Reconstruct the graph only if dimensions have changed
4. **Use `initialize()` for one-time setup**: Place truly one-time initialization in `initialize()`

## Code Solution

Here's the corrected implementation:

```cpp
// In the header file (e.g., SdpaCudnn.h)
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Existing members
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    
    // NEW: Cache for tracking when to rebuild graph
    struct GraphConfig {
        int64_t b = -1;
        int64_t h_q = -1;
        int64_t h_k = -1;
        int64_t h_v = -1;
        int64_t s_q = -1;
        int64_t s_kv = -1;
        int64_t d_qk = -1;
        int64_t d_v = -1;
        
        bool operator==(const GraphConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const GraphConfig& other) const {
            return !(*this == other);
        }
        
        bool isValid() const {
            return b > 0 && h_q > 0 && h_k > 0 && h_v > 0 && 
                   s_q > 0 && s_kv > 0 && d_qk > 0 && d_v > 0;
        }
    };
    
    GraphConfig cached_config_;
    bool graph_built_ = false;
};

// In the implementation file (e.g., SdpaCudnn.cpp)

int32_t SdpaCudnn::initialize() noexcept {
    try {
        // One-time initialization: Create cuDNN handle
        // This is called once after engine deserialization
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }
        return 0;
    } catch (const std::exception& e) {
        LFATAL("Failed to initialize SDPA plugin: " << e.what());
        return -1;
    }
}

void SdpaCudnn::terminate() noexcept {
    // Clean up resources
    if (o_tensor_ptr_ != nullptr) {
        cudaFree(o_tensor_ptr_);
        o_tensor_ptr_ = nullptr;
    }
    o_tensor_sz_ = 0;
    
    // Reset graph and handle
    graph_ptr_.reset();
    cudnn_handle_ptr_.reset();
    
    // Reset cache
    cached_config_ = GraphConfig{};
    graph_built_ = false;
}

void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    try {
        // Extract current dimensions
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

        GraphConfig current_config;
        current_config.b = q_shape[0];
        current_config.h_q = q_shape[1];
        current_config.h_k = k_shape[1];
        current_config.h_v = v_shape[1];
        current_config.s_q = q_shape[2];
        current_config.s_kv = k_shape[2];
        current_config.d_qk = q_shape[3];
        current_config.d_v = v_shape[3];

        // Check if dimensions are valid
        if (!current_config.isValid()) {
            // Dimensions not yet known, skip configuration
            return;
        }

        // OPTIMIZATION: Only rebuild graph if dimensions have changed
        if (graph_built_ && current_config == cached_config_) {
            // Graph already built for these dimensions, skip rebuild
            return;
        }

        // Dimensions changed or first time - rebuild graph
        float attn_scale = 1.0f / sqrt(current_config.d_qk);
        
        // Ensure cuDNN handle is initialized
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }

        // Build the graph
        graph_ptr_ = create_sdpa_forward_graph(
            current_config.b, current_config.h_q, current_config.h_k, current_config.h_v,
            current_config.s_q, current_config.s_kv, current_config.d_qk, current_config.d_v,
            attn_scale, true
        );

        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("Failed to build cuDNN graph.");
            return;
        }

        // Allocate/reallocate output tensor if size changed
        size_t new_o_tensor_sz = current_config.b * current_config.h_q * 
                                 current_config.s_q * current_config.d_v * sizeof(half);
        
        if (new_o_tensor_sz != o_tensor_sz_ || o_tensor_ptr_ == nullptr) {
            if (o_tensor_ptr_ != nullptr) {
                cudaFree(o_tensor_ptr_);
            }
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, new_o_tensor_sz));
            o_tensor_sz_ = new_o_tensor_sz;
        }

        // Update cache
        cached_config_ = current_config;
        graph_built_ = true;

    } catch (const std::exception& e) {
        LFATAL("configurePlugin failed: " << e.what());
    }
}

int32_t SdpaCudnn::enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                           const nvinfer1::PluginTensorDesc* outputDesc,
                           const void* const* inputs,
                           void* const* outputs,
                           void* workspace,
                           cudaStream_t stream) noexcept {
    if (cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
        LFATAL("CUDNN handle or graph is not initialized.");
        return -1;
    }

    const void* q_ptr = inputs[INOUT_POS::q];
    const void* k_ptr = inputs[INOUT_POS::k];
    const void* v_ptr = inputs[INOUT_POS::v];

    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
        {Q_UID, const_cast<void*>(q_ptr)},
        {K_UID, const_cast<void*>(k_ptr)},
        {V_UID, const_cast<void*>(v_ptr)},
        {O_UID, o_tensor_ptr_}
    };

    auto handle = *cudnn_handle_ptr_;
    cudnnSetStream(handle, stream);

    if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
        LFATAL("SDPA CUDNN graph execution failed.");
        return -1;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                               o_tensor_ptr_,
                               o_tensor_sz_,
                               cudaMemcpyDeviceToDevice,
                               stream));
    return 0;
}

// Don't forget to update clone() to copy the cache state
nvinfer1::IPluginV2DynamicExt* SdpaCudnn::clone() const noexcept {
    try {
        auto* plugin = new SdpaCudnn(/* constructor params */);
        plugin->cached_config_ = cached_config_;
        plugin->graph_built_ = graph_built_;
        // Copy other members as needed
        return plugin;
    } catch (const std::exception& e) {
        LFATAL("clone failed: " << e.what());
        return nullptr;
    }
}
```

## Key Changes Explained

### 1. **GraphConfig Structure**
- Stores all dimensions that affect graph construction
- Provides comparison operators to detect changes
- Includes validation to handle uninitialized dimensions

### 2. **Caching Logic in `configurePlugin()`**
```cpp
// Only rebuild if dimensions changed
if (graph_built_ && current_config == cached_config_) {
    return;  // Skip expensive rebuild
}
```

### 3. **One-Time Initialization in `initialize()`**
- cuDNN handle creation moved to `initialize()`
- Called once after engine deserialization
- Not called during execution phase

### 4. **Proper Resource Management**
- `terminate()` cleans up all resources
- Output tensor reallocated only when size changes
- Graph rebuilt only when dimensions change

## Performance Impact

**Before**: Graph rebuilt on every execution (or every shape change)
- Cost: ~10-100ms per rebuild (depending on graph complexity)
- Frequency: Every inference call with shape changes

**After**: Graph rebuilt only when dimensions actually change
- Cost: ~10-100ms per rebuild (same)
- Frequency: Only when input shapes change (typically once or few times)

**Expected Speedup**: 10-1000x reduction in overhead for repeated inferences with same shapes

## Additional Recommendations

### 1. **Consider Using `attachToContext()` for Handle Creation**
```cpp
void SdpaCudnn::attachToContext(
    cudnnContext* cudnnContext, cublasContext* cublasContext, 
    nvinfer1::IGpuAllocator* allocator) noexcept {
    // Use the provided cudnnContext if available
    if (cudnnContext != nullptr) {
        cudnn_handle_ptr_ = std::make_shared<cudnnHandle_t>(cudnnContext);
    }
}
```

### 2. **Add Logging for Debugging**
```cpp
void SdpaCudnn::configurePlugin(...) {
    if (graph_built_ && current_config == cached_config_) {
        LDEBUG("Skipping graph rebuild - dimensions unchanged");
        return;
    }
    LINFO("Rebuilding graph for new dimensions: b=" << current_config.b 
          << " h_q=" << current_config.h_q << " ...");
    // ... rest of rebuild logic
}
```

### 3. **Handle Edge Cases**
- Wildcard dimensions during build phase (check `isValid()`)
- Multiple optimization profiles
- Thread safety if plugin is used concurrently

## Testing Recommendations

1. **Test with Fixed Shapes**: Verify graph is built only once
2. **Test with Dynamic Shapes**: Verify graph rebuilds when shapes change
3. **Test with Multiple Profiles**: Ensure correct behavior with profile switching
4. **Performance Benchmark**: Measure overhead reduction

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h` lines 481-515
- Example Implementation: `plugin/groupNormalizationPlugin/groupNormalizationPlugin.cpp`
- Similar pattern used in: `plugin/bertQKVToContextPlugin/qkvToContextPlugin.cpp` (line 328 comment)

## Conclusion

The solution implements **lazy initialization with dimension-based caching** to ensure the expensive cuDNN graph construction happens only when necessary, not on every execution. This is the recommended pattern for TensorRT plugins with expensive initialization logic.
