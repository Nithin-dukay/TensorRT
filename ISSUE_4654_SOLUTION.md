# Solution for GitHub Issue #4654: Prevent Repeated Graph Initialization in BF16 SDPA Plugin

## Problem Summary

The `configurePlugin()` method is being called repeatedly during both build and execution phases, causing the CUDNN graph to be rebuilt on every inference, leading to significant performance overhead.

## Root Cause

According to TensorRT documentation (`NvInferRuntime.h`), `configurePlugin()` is called in two phases:

1. **Build Phase** (during engine creation by IBuilder):
   - Called once per profile with kOPT dimensions
   - Happens before `initialize()` is called

2. **Execution Phase** (during runtime by IExecutionContext):
   - Called after `initialize()` when:
     - Batch size changes
     - Optimization profile changes via `setOptimizationProfileAsync()`
     - Input shape changes via `setInputShape()`

This is **by design** - TensorRT expects plugins to handle dynamic shape changes at runtime.

## Solution Strategy

The solution involves separating one-time initialization from runtime reconfiguration:

1. **Use a flag to track initialization state**
2. **Build the graph only once** (first time `configurePlugin()` is called)
3. **Use `onShapeChange()` for runtime shape updates** (if needed)
4. **Cache graph parameters** to detect when rebuild is actually necessary

## Implementation

### Option 1: Simple Flag-Based Approach (Recommended for Static Shapes)

```cpp
class SdpaCudnn {
private:
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    
    // Add initialization flag
    bool is_graph_initialized_ = false;
    
    // Cache shape parameters to detect changes
    struct ShapeConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
    };
    
    ShapeConfig current_shape_config_;

public:
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept {
        try {
            // Extract shape information
            std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
            std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
            std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

            ShapeConfig new_config;
            new_config.b = q_shape[0];
            new_config.h_q = q_shape[1];
            new_config.h_k = k_shape[1];
            new_config.h_v = v_shape[1];
            new_config.s_q = q_shape[2];
            new_config.s_kv = k_shape[2];
            new_config.d_qk = q_shape[3];
            new_config.d_v = v_shape[3];

            // Only initialize graph once, or when shape actually changes
            if (!is_graph_initialized_ || new_config != current_shape_config_) {
                initializeGraph(new_config);
                current_shape_config_ = new_config;
                is_graph_initialized_ = true;
            }
        } catch (const std::exception& e) {
            LFATAL("configurePlugin failed: " << e.what());
        }
    }

private:
    void initializeGraph(const ShapeConfig& config) {
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(config.d_qk));
        
        // Create CUDNN handle if not exists
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }

        // Build the graph
        graph_ptr_ = create_sdpa_forward_graph(
            config.b, config.h_q, config.h_k, config.h_v, 
            config.s_q, config.s_kv, config.d_qk, config.d_v, 
            attn_scale, true
        );
        
        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("Graph build failed.");
        }

        // Allocate output tensor
        size_t new_o_tensor_sz = config.b * config.h_q * config.s_q * config.d_v * sizeof(half);
        if (o_tensor_ptr_ != nullptr && new_o_tensor_sz != o_tensor_sz_) {
            CUDA_CHECK(cudaFree(o_tensor_ptr_));
            o_tensor_ptr_ = nullptr;
        }
        
        if (o_tensor_ptr_ == nullptr) {
            o_tensor_sz_ = new_o_tensor_sz;
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
        }
    }

public:
    // Destructor to clean up resources
    ~SdpaCudnn() {
        if (o_tensor_ptr_ != nullptr) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
    }

    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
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

        // Remove synchronization - let TensorRT handle stream synchronization
        // CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        return 0;
    }
};
```

### Option 2: Using IPluginV3 with onShapeChange() (For IPluginV3 Interface)

If you're using the newer IPluginV3 interface, leverage `onShapeChange()`:

```cpp
class SdpaCudnnV3 : public IPluginV3,
                    public IPluginV3OneCore,
                    public IPluginV3OneBuild,
                    public IPluginV3OneRuntime {
private:
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    bool is_graph_built_ = false;
    
    struct ShapeConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        // ... equality operators as above
    };
    
    ShapeConfig cached_config_;

public:
    // configurePlugin is called during build phase
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                           DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        // Only do lightweight validation here
        // Heavy initialization moved to onShapeChange or first enqueue
        return 0; // STATUS_SUCCESS
    }

    // onShapeChange is called when shapes actually change at runtime
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                         PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        try {
            std::vector<int64_t> q_shape = get_shape_from_dims(in[INOUT_POS::q].dims);
            std::vector<int64_t> k_shape = get_shape_from_dims(in[INOUT_POS::k].dims);
            std::vector<int64_t> v_shape = get_shape_from_dims(in[INOUT_POS::v].dims);

            ShapeConfig new_config;
            new_config.b = q_shape[0];
            new_config.h_q = q_shape[1];
            new_config.h_k = k_shape[1];
            new_config.h_v = v_shape[1];
            new_config.s_q = q_shape[2];
            new_config.s_kv = k_shape[2];
            new_config.d_qk = q_shape[3];
            new_config.d_v = v_shape[3];

            // Only rebuild if shape changed or first time
            if (!is_graph_built_ || new_config != cached_config_) {
                initializeGraph(new_config);
                cached_config_ = new_config;
                is_graph_built_ = true;
            }
            
            return 0; // STATUS_SUCCESS
        } catch (const std::exception& e) {
            LFATAL("onShapeChange failed: " << e.what());
            return -1;
        }
    }

private:
    void initializeGraph(const ShapeConfig& config) {
        // Same implementation as Option 1
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(config.d_qk));
        
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }

        graph_ptr_ = create_sdpa_forward_graph(
            config.b, config.h_q, config.h_k, config.h_v, 
            config.s_q, config.s_kv, config.d_qk, config.d_v, 
            attn_scale, true
        );
        
        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("Graph build failed.");
        }

        size_t new_o_tensor_sz = config.b * config.h_q * config.s_q * config.d_v * sizeof(half);
        if (o_tensor_ptr_ != nullptr && new_o_tensor_sz != o_tensor_sz_) {
            CUDA_CHECK(cudaFree(o_tensor_ptr_));
            o_tensor_ptr_ = nullptr;
        }
        
        if (o_tensor_ptr_ == nullptr) {
            o_tensor_sz_ = new_o_tensor_sz;
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
        }
    }

public:
    int32_t enqueue(PluginTensorDesc const* inputDesc,
                   PluginTensorDesc const* outputDesc,
                   void const* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        // Lazy initialization on first enqueue if not done yet
        if (!is_graph_built_) {
            if (onShapeChange(inputDesc, 3, outputDesc, 1) != 0) {
                return -1;
            }
        }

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

        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        return 0;
    }
};
```

## Key Changes Explained

### 1. **Initialization Flag**
```cpp
bool is_graph_initialized_ = false;
```
Tracks whether the graph has been built to avoid redundant initialization.

### 2. **Shape Configuration Cache**
```cpp
struct ShapeConfig {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const ShapeConfig& other) const { /* ... */ }
};
ShapeConfig current_shape_config_;
```
Caches the current shape configuration to detect when shapes actually change, allowing rebuild only when necessary.

### 3. **Conditional Initialization**
```cpp
if (!is_graph_initialized_ || new_config != current_shape_config_) {
    initializeGraph(new_config);
    current_shape_config_ = new_config;
    is_graph_initialized_ = true;
}
```
Only rebuilds the graph when:
- First time initialization (`!is_graph_initialized_`)
- Shape configuration changes (`new_config != current_shape_config_`)

### 4. **Separate Initialization Method**
```cpp
void initializeGraph(const ShapeConfig& config) {
    // Heavy graph building logic here
}
```
Encapsulates the expensive graph building logic in a separate method for clarity and reusability.

### 5. **Remove Unnecessary Synchronization**
```cpp
// Remove this from enqueue():
// CUDA_CHECK(cudaStreamSynchronize(stream));
```
TensorRT manages stream synchronization; explicit sync in `enqueue()` can hurt performance.

## Additional Optimizations

### 1. **Thread Safety** (if needed)
```cpp
#include <mutex>

class SdpaCudnn {
private:
    std::mutex init_mutex_;
    
    void configurePlugin(...) {
        std::lock_guard<std::mutex> lock(init_mutex_);
        // ... initialization code
    }
};
```

### 2. **Support for Multiple Optimization Profiles**
```cpp
// Store multiple graphs for different shape configurations
std::unordered_map<ShapeConfig, std::shared_ptr<fe::graph::Graph>, ShapeConfigHash> graph_cache_;
```

### 3. **Logging for Debugging**
```cpp
void initializeGraph(const ShapeConfig& config) {
    LINFO("Building SDPA graph for shape: b=" << config.b 
          << " h_q=" << config.h_q << " s_q=" << config.s_q 
          << " d_qk=" << config.d_qk);
    // ... rest of initialization
}
```

## Testing Recommendations

1. **Verify Single Initialization**:
   - Add logging to `initializeGraph()` to confirm it's called only once
   - Run inference multiple times with same input shapes
   - Expected: Graph built only on first inference

2. **Test Shape Changes**:
   - Run inference with different batch sizes
   - Run inference with different sequence lengths (if dynamic)
   - Expected: Graph rebuilt only when shapes change

3. **Performance Benchmarking**:
   - Measure latency before and after the fix
   - Expected: Significant reduction in per-inference overhead

4. **Memory Leak Check**:
   - Use `cuda-memcheck` or similar tools
   - Ensure proper cleanup in destructor

## Summary

The solution prevents repeated graph initialization by:

1. ✅ **Tracking initialization state** with a boolean flag
2. ✅ **Caching shape configuration** to detect actual changes
3. ✅ **Rebuilding only when necessary** (first time or shape change)
4. ✅ **Separating concerns** between configuration and initialization
5. ✅ **Using appropriate plugin lifecycle methods** (`onShapeChange` for IPluginV3)

This approach aligns with TensorRT's design philosophy where `configurePlugin()` may be called multiple times, but expensive operations should be guarded and performed only when truly needed.
