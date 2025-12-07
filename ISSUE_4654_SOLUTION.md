# Solution for GitHub Issue #4654: `configurePlugin` Called Repeatedly

## Problem Analysis

The issue stems from a misunderstanding of the TensorRT plugin lifecycle. According to the TensorRT documentation:

### `configurePlugin()` Behavior
- **Called multiple times** in both build and execution phases
- **Build phase**: Called before `initialize()` during engine creation by IBuilder
- **Execution phase**: Called after `initialize()` during:
  - Engine creation by IBuilder (once per profile with kOPT dimensions)
  - **Runtime execution** by IExecutionContext when:
    - Batch size changes (if using implicit batch dimension)
    - Optimization profile changes via `setOptimizationProfileAsync()`
    - Input shape changes via `setInputShape()`

### `initialize()` Behavior
- **Called once** when the engine is created
- This is the proper place for one-time initialization logic
- Resources allocated here should be released in `terminate()`

## Root Cause

The user placed the cuDNN graph construction logic inside `configurePlugin()`, expecting it to run only during engine build time. However, `configurePlugin()` is also called at runtime whenever input shapes change, causing the graph to be rebuilt repeatedly and introducing significant overhead.

## Solution

Move the one-time initialization logic (cuDNN handle creation and graph construction) from `configurePlugin()` to `initialize()`. Use `configurePlugin()` only to store configuration parameters that will be used later during initialization or execution.

### Implementation Strategy

1. **In `configurePlugin()`**: Store only the tensor dimensions and configuration parameters
2. **In `initialize()`**: Create the cuDNN handle and build the graph once
3. **In `enqueue()`**: Execute the pre-built graph
4. **In `terminate()`**: Clean up resources

### Code Changes

#### Header File (SdpaCudnn.h)

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration parameters (set in configurePlugin)
    int64_t mBatch{0};
    int64_t mHeadQ{0};
    int64_t mHeadK{0};
    int64_t mHeadV{0};
    int64_t mSeqQ{0};
    int64_t mSeqKV{0};
    int64_t mDimQK{0};
    int64_t mDimV{0};
    float mAttnScale{1.0f};
    bool mCausalMask{true};
    
    // Initialization state
    bool mInitialized{false};
    
    // Resources (created in initialize)
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_{nullptr};
    size_t o_tensor_sz_{0};
    
public:
    // Plugin lifecycle methods
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override;
    
    int32_t initialize() noexcept override;
    
    void terminate() noexcept override;
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override;
};
```

#### Implementation File (SdpaCudnn.cpp)

```cpp
void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    // Only store configuration parameters here
    // Do NOT create resources or build graphs
    
    // [batch, head, seq, dim]
    std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
    std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
    std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

    mBatch = q_shape[0];
    mHeadQ = q_shape[1];
    mHeadK = k_shape[1];
    mHeadV = v_shape[1];
    mSeqQ = q_shape[2];
    mSeqKV = k_shape[2];
    mDimQK = q_shape[3];
    mDimV = v_shape[3];
    
    mAttnScale = 1.0f / sqrt(static_cast<float>(mDimQK));
    mCausalMask = true;
    
    // Calculate output tensor size for later allocation
    o_tensor_sz_ = mBatch * mHeadQ * mSeqQ * mDimV * sizeof(half);
}

int32_t SdpaCudnn::initialize() noexcept {
    try {
        // Prevent re-initialization
        if (mInitialized) {
            return 0;
        }
        
        // Validate configuration
        if (mBatch <= 0 || mHeadQ <= 0 || mSeqQ <= 0 || mDimQK <= 0) {
            LFATAL("Invalid configuration parameters. configurePlugin must be called before initialize.");
            return -1;
        }
        
        // Create cuDNN handle (one-time initialization)
        cudnn_handle_ptr_ = create_cudnn_handle();
        if (!cudnn_handle_ptr_) {
            LFATAL("Failed to create cuDNN handle.");
            return -1;
        }
        
        // Build the graph (one-time initialization)
        graph_ptr_ = create_sdpa_forward_graph(
            mBatch, mHeadQ, mHeadK, mHeadV, 
            mSeqQ, mSeqKV, mDimQK, mDimV, 
            mAttnScale, mCausalMask
        );
        
        if (!graph_ptr_) {
            LFATAL("Failed to create SDPA graph.");
            return -1;
        }
        
        // Build the graph
        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("Graph build failed.");
            return -1;
        }
        
        // Allocate output tensor (one-time allocation)
        if (o_tensor_sz_ > 0) {
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
        }
        
        mInitialized = true;
        return 0;
    }
    catch (const std::exception& e) {
        LFATAL("Exception in initialize: " << e.what());
        return -1;
    }
}

void SdpaCudnn::terminate() noexcept {
    // Clean up resources allocated in initialize()
    if (o_tensor_ptr_ != nullptr) {
        cudaFree(o_tensor_ptr_);
        o_tensor_ptr_ = nullptr;
    }
    
    // Reset shared pointers (will automatically destroy resources)
    graph_ptr_.reset();
    cudnn_handle_ptr_.reset();
    
    mInitialized = false;
}

int32_t SdpaCudnn::enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                           const nvinfer1::PluginTensorDesc* outputDesc,
                           const void* const* inputs,
                           void* const* outputs,
                           void* workspace,
                           cudaStream_t stream) noexcept {
    // Verify initialization
    if (!mInitialized || cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
        LFATAL("Plugin not initialized. Call initialize() before enqueue().");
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

    // Execute the pre-built graph
    if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
        LFATAL("SDPA CUDNN graph execution failed.");
        return -1;
    }

    // Copy output (async copy, no need for synchronization here)
    CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                               o_tensor_ptr_,
                               o_tensor_sz_,
                               cudaMemcpyDeviceToDevice,
                               stream));
    
    return 0;
}
```

## Key Changes

1. **Removed from `configurePlugin()`**:
   - cuDNN handle creation
   - Graph construction and building
   - Output tensor allocation

2. **Added to `configurePlugin()`**:
   - Store configuration parameters as member variables
   - Calculate sizes for later use

3. **Added to `initialize()`**:
   - One-time cuDNN handle creation
   - One-time graph construction and building
   - One-time output tensor allocation
   - Initialization guard to prevent re-initialization

4. **Added to `terminate()`**:
   - Proper cleanup of all allocated resources

5. **Modified `enqueue()`**:
   - Added initialization check
   - Removed unnecessary `cudaStreamSynchronize()` (async copy is sufficient)

## Additional Considerations

### Dynamic Shape Support

If your plugin needs to support dynamic shapes (where dimensions can change between executions), you have two options:

#### Option 1: Rebuild on Shape Change
```cpp
void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
    
    // Check if shape has changed
    bool shapeChanged = (mBatch != q_shape[0] || mSeqQ != q_shape[2]);
    
    if (shapeChanged && mInitialized) {
        // Mark for re-initialization
        mNeedsRebuild = true;
    }
    
    // Store new configuration
    mBatch = q_shape[0];
    // ... store other dimensions
}

int32_t SdpaCudnn::enqueue(...) {
    if (mNeedsRebuild) {
        // Rebuild graph with new dimensions
        terminate();
        initialize();
        mNeedsRebuild = false;
    }
    
    // Execute graph
    // ...
}
```

#### Option 2: Build for Maximum Dimensions
```cpp
int32_t SdpaCudnn::initialize() noexcept {
    // Use maximum dimensions from the optimization profile
    // This allows the graph to handle any size within the profile range
    int64_t maxBatch = /* get from profile */;
    int64_t maxSeq = /* get from profile */;
    
    graph_ptr_ = create_sdpa_forward_graph(
        maxBatch, mHeadQ, mHeadK, mHeadV,
        maxSeq, maxSeq, mDimQK, mDimV,
        mAttnScale, mCausalMask
    );
    // ...
}
```

### Thread Safety

If your plugin will be used with multiple execution contexts:
- Ensure `initialize()` is thread-safe (use mutex if needed)
- Consider using separate graph instances per execution context
- Or ensure the cuDNN graph execution is thread-safe

### Serialization

Don't forget to implement serialization methods to save/restore configuration:

```cpp
size_t SdpaCudnn::getSerializationSize() const noexcept {
    return sizeof(mBatch) + sizeof(mHeadQ) + sizeof(mHeadK) + 
           sizeof(mHeadV) + sizeof(mSeqQ) + sizeof(mSeqKV) + 
           sizeof(mDimQK) + sizeof(mDimV) + sizeof(mAttnScale) + 
           sizeof(mCausalMask);
}

void SdpaCudnn::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    write(d, mBatch);
    write(d, mHeadQ);
    // ... write other members
}
```

## Performance Benefits

By moving initialization to `initialize()`:
1. **Eliminates repeated graph construction** during runtime
2. **Reduces execution overhead** significantly
3. **Improves inference latency** by avoiding unnecessary rebuilds
4. **Follows TensorRT best practices** for plugin implementation

## Testing Recommendations

1. Test with fixed input shapes
2. Test with dynamic input shapes (if supported)
3. Test with multiple execution contexts
4. Profile to verify graph is built only once
5. Verify no memory leaks with proper cleanup

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h` lines 481-515
- TensorRT Plugin Lifecycle: `include/NvInferRuntimePlugin.h` lines 280-310
