// Example Fix for Issue #4654: Preventing Repeated Graph Rebuilds in TensorRT Plugin
// 
// PROBLEM: configurePlugin() is called at both BUILD time and RUNTIME, causing
//          the cuDNN graph to be rebuilt on every inference.
//
// SOLUTION: Move graph initialization from configurePlugin() to onShapeChange()
//           and add caching to avoid rebuilding when shape hasn't changed.

// ============================================================================
// BEFORE (INCORRECT) - Graph rebuilt every time
// ============================================================================

class SdpaCudnnBefore {
public:
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept {
        
        // ❌ PROBLEM: This is called at BOTH build time AND runtime!
        // Every time input shapes change at runtime, this rebuilds the graph
        
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[0].desc.dims);
        int64_t b = q_shape[0];
        int64_t h_q = q_shape[1];
        int64_t s_q = q_shape[2];
        int64_t d_qk = q_shape[3];
        // ... extract other dimensions
        
        cudnn_handle_ptr_ = create_cudnn_handle();
        
        // ❌ Graph is rebuilt EVERY TIME this is called (including at runtime!)
        graph_ptr_ = create_sdpa_forward_graph(b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v, attn_scale, true);
        graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A});
        
        // Allocate output buffer
        o_tensor_sz_ = b * h_q * s_q * d_v * sizeof(half);
        cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);
    }
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept {
        // Execute the graph
        graph_ptr_->execute(handle, variant_pack, workspace);
        return 0;
    }
};

// ============================================================================
// AFTER (CORRECT) - Graph built only once per unique shape
// ============================================================================

class SdpaCudnnAfter {
private:
    // Structure to track shape information
    struct ShapeInfo {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const ShapeInfo& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeInfo& other) const {
            return !(*this == other);
        }
    };
    
    std::shared_ptr<cudnnHandle_t> mCudnnHandle;
    std::shared_ptr<fe::graph::Graph> mGraph;
    ShapeInfo mCurrentShape;
    bool mGraphInitialized;
    void* mOutputTensorPtr;
    size_t mOutputTensorSize;
    bool mCausalMask;

public:
    SdpaCudnnAfter() 
        : mGraphInitialized(false)
        , mOutputTensorPtr(nullptr)
        , mOutputTensorSize(0)
        , mCausalMask(true)
        , mCurrentShape{0, 0, 0, 0, 0, 0, 0, 0} {
    }
    
    // ✅ configurePlugin: Only for BUILD-TIME format/datatype decisions
    int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in,
                           int32_t nbInputs,
                           const nvinfer1::DynamicPluginTensorDesc* out,
                           int32_t nbOutputs) noexcept {
        
        // ✅ CORRECT: Only validate formats and datatypes here
        // Do NOT build the graph here!
        
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1) {
            return -1;
        }
        
        // Validate data types
        for (int i = 0; i < nbInputs; i++) {
            if (in[i].desc.type != nvinfer1::DataType::kBF16) {
                return -1;
            }
        }
        
        // This is the place for algorithmic choices based on format/datatype
        // but NOT for graph initialization with concrete dimensions
        
        return 0;
    }
    
    // ✅ onShapeChange: Called at RUNTIME when shapes change
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in,
                         int32_t nbInputs,
                         nvinfer1::PluginTensorDesc const* out,
                         int32_t nbOutputs) noexcept {
        
        // ✅ CORRECT: Build graph here, with caching to avoid rebuilds
        
        // Extract shape information
        ShapeInfo newShape;
        newShape.b = in[0].dims.d[0];
        newShape.h_q = in[0].dims.d[1];
        newShape.s_q = in[0].dims.d[2];
        newShape.d_qk = in[0].dims.d[3];
        newShape.h_k = in[1].dims.d[1];
        newShape.s_kv = in[1].dims.d[2];
        newShape.h_v = in[2].dims.d[1];
        newShape.d_v = in[2].dims.d[3];
        
        // ✅ KEY OPTIMIZATION: Only rebuild if shape changed or not initialized
        if (!mGraphInitialized || newShape != mCurrentShape) {
            std::cout << "Building graph for new shape: "
                      << "b=" << newShape.b << ", h_q=" << newShape.h_q 
                      << ", s_q=" << newShape.s_q << std::endl;
            
            // Create cuDNN handle if needed
            if (!mCudnnHandle) {
                mCudnnHandle = create_cudnn_handle();
            }
            
            // Build the graph with concrete dimensions
            float attn_scale = 1.0f / std::sqrt(static_cast<float>(newShape.d_qk));
            mGraph = create_sdpa_forward_graph(
                newShape.b, newShape.h_q, newShape.h_k, newShape.h_v,
                newShape.s_q, newShape.s_kv, newShape.d_qk, newShape.d_v,
                attn_scale, mCausalMask);
            
            if (!mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A}).is_good()) {
                return -1;
            }
            
            // Allocate/reallocate output buffer if size changed
            size_t new_size = newShape.b * newShape.h_q * newShape.s_q * newShape.d_v * sizeof(__half);
            if (new_size != mOutputTensorSize) {
                if (mOutputTensorPtr) {
                    cudaFree(mOutputTensorPtr);
                }
                cudaMalloc(&mOutputTensorPtr, new_size);
                mOutputTensorSize = new_size;
            }
            
            // Update cached shape
            mCurrentShape = newShape;
            mGraphInitialized = true;
            
            std::cout << "Graph built successfully!" << std::endl;
        } else {
            std::cout << "Shape unchanged - reusing existing graph" << std::endl;
        }
        
        return 0;
    }
    
    // ✅ enqueue: Just execute, no initialization
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept {
        
        if (!mCudnnHandle || !mGraph || !mGraphInitialized) {
            return -1;
        }
        
        // Set up variant pack
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(inputs[0])},
            {K_UID, const_cast<void*>(inputs[1])},
            {V_UID, const_cast<void*>(inputs[2])},
            {O_UID, mOutputTensorPtr}
        };
        
        // Execute the graph
        auto handle = *mCudnnHandle;
        cudnnSetStream(handle, stream);
        
        if (!mGraph->execute(handle, variant_pack, workspace).is_good()) {
            return -1;
        }
        
        // Copy result to output
        cudaMemcpyAsync(outputs[0], mOutputTensorPtr, mOutputTensorSize,
                       cudaMemcpyDeviceToDevice, stream);
        
        return 0;
    }
    
    ~SdpaCudnnAfter() {
        if (mOutputTensorPtr) {
            cudaFree(mOutputTensorPtr);
        }
        if (mCudnnHandle) {
            cudnnDestroy(*mCudnnHandle);
        }
    }
};

// ============================================================================
// SUMMARY OF KEY CHANGES
// ============================================================================

/*
1. ✅ configurePlugin() - BUILD TIME ONLY
   - Only validate formats/datatypes
   - Make algorithmic choices based on format
   - Do NOT build graphs with concrete dimensions
   - Do NOT allocate runtime resources

2. ✅ onShapeChange() - RUNTIME SHAPE CHANGES
   - Build graph with concrete dimensions
   - Allocate runtime resources
   - Cache shape information
   - Only rebuild when shape actually changes

3. ✅ enqueue() - EXECUTION ONLY
   - Just execute the pre-built graph
   - No initialization logic

4. ✅ Shape Caching
   - Track current shape in member variable
   - Compare new shape with cached shape
   - Skip rebuild if shape unchanged

PERFORMANCE IMPACT:
- Before: Graph rebuilt on EVERY inference → High overhead
- After: Graph built ONCE per unique shape → Minimal overhead
*/

// ============================================================================
// WHEN IS EACH METHOD CALLED?
// ============================================================================

/*
configurePlugin() is called:
  ✓ During engine build (IBuilder) - once per profile
  ✓ During execution (IExecutionContext) when:
    - Optimization profile changes
    - Input shape changes via setInputShape()
    - Batch size changes (implicit batch dimension)

onShapeChange() is called:
  ✓ During engine build (IBuilder) - once per profile with kOPT dimensions
  ✓ During execution (IExecutionContext) when:
    - Optimization profile changes
    - Input shape changes via setInputShape()
    - Input binding changes via setInputTensorAddress()

enqueue() is called:
  ✓ Every inference execution

KEY INSIGHT:
- configurePlugin() can be called at BOTH build and runtime
- onShapeChange() is specifically for runtime shape changes
- Use onShapeChange() for shape-dependent initialization!
*/
