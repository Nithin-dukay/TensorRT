# Solution for GitHub Issue #4654: `configurePlugin` Called Repeatedly

## Issue Summary

The user is implementing a TensorRT plugin for SDPA (Scaled Dot-Product Attention) with BF16 input/output using cuDNN frontend. They placed graph construction logic inside `configurePlugin()` expecting it to be called only once during engine build time, but found it's invoked repeatedly during both build and runtime phases, causing significant overhead.

## Root Cause Analysis

According to the TensorRT documentation in `NvInferRuntime.h` (lines 481-515), `configurePlugin()` is **intentionally designed** to be called multiple times:

### Build Phase:
- Called when a plugin is being prepared for profiling
- Called once per profile with dimensions resolved to kOPT values
- Provides opportunity to make algorithmic choices based on input/output formats and dimension bounds

### Execution Phase (Runtime):
- Called during `IExecutionContext` when:
  - Batch size changes (for implicit batch dimension)
  - Optimization profile changes via `setOptimizationProfileAsync()`
  - Input execution binding changes via `setInputShape()`

**Key Quote from Documentation:**
> "configurePlugin() can be called multiple times in both the build and execution phases... IExecutionContext will call this during the next subsequent instance enqueue[V2]() or execute[V2]() if input shapes change."

## Solution: Use `initialize()` for One-Time Setup

The correct approach is to use the **`initialize()`** method for one-time initialization logic, not `configurePlugin()`.

### Plugin Lifecycle Methods:

1. **`configurePlugin()`** - Called multiple times for configuration based on input shapes
2. **`initialize()`** - Called **once** after configuration, before first execution
3. **`enqueue()`** - Called for each inference execution
4. **`terminate()`** - Called once during cleanup

## Recommended Implementation

Here's the corrected implementation for the SDPA plugin:

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Graph and handle should be member variables
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    
    // Store configuration parameters
    int64_t b_, h_q_, h_k_, h_v_, s_q_, s_kv_, d_qk_, d_v_;
    float attn_scale_;
    bool is_initialized_;
    
    // Output tensor management
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    
public:
    SdpaCudnn() 
        : is_initialized_(false)
        , o_tensor_ptr_(nullptr)
        , o_tensor_sz_(0) {
    }
    
    ~SdpaCudnn() override {
        // Cleanup in destructor or terminate()
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
    }
    
    // configurePlugin: Store configuration, don't build graph here
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
        // Extract and store shape information
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        b_ = q_shape[0];
        h_q_ = q_shape[1];
        h_k_ = k_shape[1];
        h_v_ = v_shape[1];
        s_q_ = q_shape[2];
        s_kv_ = k_shape[2];
        d_qk_ = q_shape[3];
        d_v_ = v_shape[3];
        
        attn_scale_ = 1.0f / sqrt(d_qk_);
        
        // Calculate output tensor size
        o_tensor_sz_ = b_ * h_q_ * s_q_ * d_v_ * sizeof(__nv_bfloat16);
        
        // Mark that we need to reinitialize if shapes changed
        is_initialized_ = false;
    }
    
    // initialize: ONE-TIME graph construction and resource allocation
    int32_t initialize() noexcept override {
        if (is_initialized_) {
            return 0; // Already initialized
        }
        
        try {
            // Create cuDNN handle once
            if (!cudnn_handle_ptr_) {
                cudnn_handle_ptr_ = create_cudnn_handle();
            }
            
            // Build the graph ONCE
            graph_ptr_ = create_sdpa_forward_graph(
                b_, h_q_, h_k_, h_v_, s_q_, s_kv_, d_qk_, d_v_, 
                attn_scale_, true);
            
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                LFATAL("graph is not good.");
                return -1;
            }
            
            // Allocate output tensor once
            if (o_tensor_ptr_) {
                cudaFree(o_tensor_ptr_);
            }
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
            
            is_initialized_ = true;
            return 0;
        }
        catch (const std::exception& e) {
            LFATAL("Initialization failed: " << e.what());
            return -1;
        }
    }
    
    // terminate: Cleanup resources
    void terminate() noexcept override {
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        graph_ptr_.reset();
        cudnn_handle_ptr_.reset();
        is_initialized_ = false;
    }
    
    // enqueue: Execute the graph
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        if (!is_initialized_ || !cudnn_handle_ptr_ || !graph_ptr_) {
            LFATAL("Plugin not initialized properly.");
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
        
        // Copy result to output
        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        
        return 0;
    }
};
```

## Alternative Approach: Lazy Initialization with Guard

If you need to handle dynamic shapes that change at runtime, use a lazy initialization pattern:

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    
    // Track current configuration
    struct GraphConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        float attn_scale;
        
        bool operator==(const GraphConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v &&
                   std::abs(attn_scale - other.attn_scale) < 1e-6f;
        }
        
        bool operator!=(const GraphConfig& other) const {
            return !(*this == other);
        }
    };
    
    GraphConfig current_config_;
    GraphConfig last_built_config_;
    bool graph_built_;
    
public:
    SdpaCudnn() : graph_built_(false) {
        std::memset(&current_config_, 0, sizeof(GraphConfig));
        std::memset(&last_built_config_, 0, sizeof(GraphConfig));
    }
    
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
        // Extract shape information
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        current_config_.b = q_shape[0];
        current_config_.h_q = q_shape[1];
        current_config_.h_k = k_shape[1];
        current_config_.h_v = v_shape[1];
        current_config_.s_q = q_shape[2];
        current_config_.s_kv = k_shape[2];
        current_config_.d_qk = q_shape[3];
        current_config_.d_v = v_shape[3];
        current_config_.attn_scale = 1.0f / sqrt(current_config_.d_qk);
    }
    
    int32_t initialize() noexcept override {
        // Create cuDNN handle once
        if (!cudnn_handle_ptr_) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }
        
        // Build graph only if configuration changed
        if (!graph_built_ || current_config_ != last_built_config_) {
            graph_ptr_ = create_sdpa_forward_graph(
                current_config_.b, current_config_.h_q, current_config_.h_k,
                current_config_.h_v, current_config_.s_q, current_config_.s_kv,
                current_config_.d_qk, current_config_.d_v,
                current_config_.attn_scale, true);
            
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                LFATAL("graph is not good.");
                return -1;
            }
            
            last_built_config_ = current_config_;
            graph_built_ = true;
        }
        
        return 0;
    }
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        // Use the pre-built graph
        if (!graph_built_ || !graph_ptr_) {
            LFATAL("Graph not built.");
            return -1;
        }
        
        // Execute graph...
        // (same as before)
        
        return 0;
    }
};
```

## Key Recommendations

### 1. **Use `initialize()` for One-Time Setup**
   - Graph construction
   - Resource allocation that doesn't depend on dynamic shapes
   - cuDNN handle creation

### 2. **Use `configurePlugin()` for Configuration Only**
   - Store shape information
   - Validate input/output formats
   - Calculate workspace sizes
   - **Do NOT build graphs or allocate resources here**

### 3. **Handle Dynamic Shapes Properly**
   - If shapes can change at runtime, implement lazy initialization with guards
   - Cache built graphs for different shape configurations
   - Use a configuration hash or comparison to detect changes

### 4. **Memory Management**
   - Allocate persistent buffers in `initialize()`
   - Free resources in `terminate()` or destructor
   - For dynamic shapes, consider using workspace memory instead of persistent allocations

### 5. **Thread Safety**
   - If the same plugin instance can be used across multiple contexts, add mutex protection
   - Consider using thread-local storage for cuDNN handles

## Performance Considerations

### Before (Incorrect - Rebuilding Every Time):
```
configurePlugin() -> Build Graph (expensive!)
enqueue() -> Execute
configurePlugin() -> Build Graph (expensive!)
enqueue() -> Execute
...
```

### After (Correct - Build Once):
```
configurePlugin() -> Store config
initialize() -> Build Graph (once!)
enqueue() -> Execute
enqueue() -> Execute
enqueue() -> Execute
...
```

## Additional Notes

1. **IPluginV3 Interface**: If using the newer IPluginV3 interface, the same principle applies - use appropriate lifecycle methods for initialization.

2. **Serialization**: Remember to serialize/deserialize configuration parameters, not runtime resources like graphs or handles.

3. **Clone Method**: When implementing `clone()`, the cloned plugin should start uninitialized and build its own graph during `initialize()`.

4. **Error Handling**: Always check return values and handle errors gracefully in `initialize()`.

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h`
- IPluginV2DynamicExt interface (lines 475-570)
- IPluginV3OneBuild interface (lines 895-1070)
- Example plugins in `plugin/` directory (e.g., `efficientNMSPlugin`, `bertQKVToContextPlugin`)

## Conclusion

The issue is not a bug but a misunderstanding of the TensorRT plugin lifecycle. The `configurePlugin()` method is designed to be called multiple times for configuration purposes. One-time initialization logic should be placed in the `initialize()` method, which is guaranteed to be called once after configuration and before execution.
