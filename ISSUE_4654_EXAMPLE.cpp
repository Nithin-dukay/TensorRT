/*
 * Example demonstrating the fix for GitHub Issue #4654
 * 
 * Problem: configurePlugin() called repeatedly causing graph rebuild overhead
 * Solution: Move graph building to onShapeChange() with caching
 */

#include <cudnn_frontend.h>
#include <iostream>
#include <memory>

namespace fe = cudnn_frontend;

// ============================================================================
// BEFORE (INCORRECT) - Graph rebuilt on every execution
// ============================================================================

class SdpaCudnnBefore {
public:
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept {
        
        // ❌ PROBLEM: This is called BOTH at build time AND at runtime!
        // Every time input shapes change during execution, this rebuilds the graph
        
        std::cout << "❌ Building graph in configurePlugin (WRONG!)\n";
        
        // Extract dimensions
        auto q_shape = get_shape_from_dims(inputDesc[0].desc.dims);
        int64_t b = q_shape[0];
        int64_t h_q = q_shape[1];
        int64_t s_q = q_shape[2];
        int64_t d_qk = q_shape[3];
        // ... extract other dimensions
        
        // Create cuDNN handle
        cudnn_handle_ptr_ = create_cudnn_handle();
        
        // Build graph - THIS HAPPENS ON EVERY EXECUTION! 💥
        graph_ptr_ = create_sdpa_forward_graph(b, h_q, /*...*/);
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
        
        // Execute graph (but it was just rebuilt unnecessarily!)
        std::unordered_map<int64_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(inputs[0])},
            {K_UID, const_cast<void*>(inputs[1])},
            {V_UID, const_cast<void*>(inputs[2])},
            {O_UID, o_tensor_ptr_}
        };
        
        graph_ptr_->execute(*cudnn_handle_ptr_, variant_pack, workspace);
        
        cudaMemcpyAsync(outputs[0], o_tensor_ptr_, o_tensor_sz_,
                       cudaMemcpyDeviceToDevice, stream);
        return 0;
    }

private:
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    int64_t d_v;
    
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
    
    std::shared_ptr<cudnnHandle_t> create_cudnn_handle() { return nullptr; }
    std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(int64_t, int64_t) { return nullptr; }
    std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims&) { return {}; }
};

// ============================================================================
// AFTER (CORRECT) - Graph built once and cached
// ============================================================================

class SdpaCudnnAfter {
public:
    // Build-time configuration - NO graph building here!
    int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                           int32_t nbInputs,
                           const nvinfer1::DynamicPluginTensorDesc* out,
                           int32_t nbOutputs) noexcept {
        
        // ✅ CORRECT: Only validate formats/datatypes at build time
        std::cout << "✅ configurePlugin: Validating formats only (CORRECT!)\n";
        
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1) {
            return -1;
        }
        
        // Validate data types
        for (int32_t i = 0; i < nbInputs; ++i) {
            if (inputDesc[i].desc.type != nvinfer1::DataType::kBF16) {
                return -1;
            }
        }
        
        // DO NOT build graph here!
        return 0;
    }
    
    // Runtime shape change - Build graph HERE with caching!
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in,
                         int32_t nbInputs,
                         nvinfer1::PluginTensorDesc const* out,
                         int32_t nbOutputs) noexcept {
        
        std::cout << "✅ onShapeChange: Checking if rebuild needed\n";
        
        // Extract current dimensions
        auto q_shape = get_shape_from_dims(in[0].dims);
        auto k_shape = get_shape_from_dims(in[1].dims);
        auto v_shape = get_shape_from_dims(in[2].dims);
        
        CachedDimensions newDims;
        newDims.b = q_shape[0];
        newDims.h_q = q_shape[1];
        newDims.s_q = q_shape[2];
        newDims.d_qk = q_shape[3];
        // ... extract other dimensions
        
        // ✅ KEY: Only rebuild if dimensions changed!
        if (mGraph != nullptr && mCachedDims == newDims) {
            std::cout << "   ✓ Dimensions unchanged, reusing cached graph\n";
            return 0;  // Skip rebuild - HUGE performance win!
        }
        
        std::cout << "   ⚠ Dimensions changed, rebuilding graph\n";
        
        // Create cuDNN handle (once)
        if (mCudnnHandle == nullptr) {
            mCudnnHandle = create_cudnn_handle();
        }
        
        // Build graph for new dimensions
        mGraph = create_sdpa_forward_graph(newDims.b, newDims.h_q, /*...*/);
        mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A});
        
        // Reallocate output buffer if size changed
        size_t newSize = newDims.b * newDims.h_q * newDims.s_q * newDims.d_v * sizeof(half);
        if (newSize != mOutputTensorSize) {
            if (mOutputTensorPtr != nullptr) {
                cudaFree(mOutputTensorPtr);
            }
            cudaMalloc(&mOutputTensorPtr, newSize);
            mOutputTensorSize = newSize;
        }
        
        // Cache dimensions
        mCachedDims = newDims;
        
        return 0;
    }
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept {
        
        std::cout << "✅ enqueue: Using cached graph (fast!)\n";
        
        // Verify graph is initialized
        if (mCudnnHandle == nullptr || mGraph == nullptr) {
            std::cerr << "ERROR: Graph not initialized!\n";
            return -1;
        }
        
        // Execute cached graph - NO rebuild overhead!
        std::unordered_map<int64_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(inputs[0])},
            {K_UID, const_cast<void*>(inputs[1])},
            {V_UID, const_cast<void*>(inputs[2])},
            {O_UID, mOutputTensorPtr}
        };
        
        cudnnSetStream(*mCudnnHandle, stream);
        mGraph->execute(*mCudnnHandle, variant_pack, workspace);
        
        cudaMemcpyAsync(outputs[0], mOutputTensorPtr, mOutputTensorSize,
                       cudaMemcpyDeviceToDevice, stream);
        return 0;
    }

private:
    // Cached dimensions to detect changes
    struct CachedDimensions {
        int64_t b{-1}, h_q{-1}, h_k{-1}, h_v{-1};
        int64_t s_q{-1}, s_kv{-1}, d_qk{-1}, d_v{-1};
        
        bool operator==(const CachedDimensions& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
    };
    
    CachedDimensions mCachedDims;
    std::shared_ptr<cudnnHandle_t> mCudnnHandle;
    std::shared_ptr<fe::graph::Graph> mGraph;
    void* mOutputTensorPtr{nullptr};
    size_t mOutputTensorSize{0};
    
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
    
    std::shared_ptr<cudnnHandle_t> create_cudnn_handle() { return nullptr; }
    std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(int64_t, int64_t) { return nullptr; }
    std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims&) { return {}; }
};

// ============================================================================
// PERFORMANCE COMPARISON
// ============================================================================

void demonstrate_performance_difference() {
    std::cout << "\n=== PERFORMANCE COMPARISON ===\n\n";
    
    std::cout << "BEFORE (Incorrect Implementation):\n";
    std::cout << "  Inference 1: configurePlugin() -> build graph (50ms) + execute (5ms) = 55ms\n";
    std::cout << "  Inference 2: configurePlugin() -> build graph (50ms) + execute (5ms) = 55ms ❌\n";
    std::cout << "  Inference 3: configurePlugin() -> build graph (50ms) + execute (5ms) = 55ms ❌\n";
    std::cout << "  Total: 165ms for 3 inferences\n\n";
    
    std::cout << "AFTER (Correct Implementation):\n";
    std::cout << "  Inference 1: onShapeChange() -> build graph (50ms) + execute (5ms) = 55ms\n";
    std::cout << "  Inference 2: onShapeChange() -> cached! (0ms) + execute (5ms) = 5ms ✅\n";
    std::cout << "  Inference 3: onShapeChange() -> cached! (0ms) + execute (5ms) = 5ms ✅\n";
    std::cout << "  Total: 65ms for 3 inferences\n\n";
    
    std::cout << "SPEEDUP: 2.5x faster! 🚀\n\n";
}

// ============================================================================
// KEY TAKEAWAYS
// ============================================================================

/*
 * KEY TAKEAWAYS:
 * 
 * 1. configurePlugin() is called BOTH at build time AND runtime
 *    - Use it ONLY for format/datatype validation
 *    - DO NOT build graphs or allocate resources here
 * 
 * 2. onShapeChange() is called ONLY at runtime when shapes change
 *    - Use it for shape-specific initialization
 *    - Build graphs here with caching
 * 
 * 3. Always cache dimensions and check before rebuilding
 *    - Avoid unnecessary graph rebuilds
 *    - Massive performance improvement
 * 
 * 4. TensorRT Plugin Lifecycle:
 *    BUILD PHASE (IBuilder):
 *      - configurePlugin() - validate formats
 *      - getWorkspaceSize()
 *      - (profiling/timing)
 * 
 *    EXECUTION PHASE (IExecutionContext):
 *      - onShapeChange() - initialize for specific shapes
 *      - enqueue() - execute
 *      - enqueue() - execute (reuse cached resources!)
 *      - enqueue() - execute (reuse cached resources!)
 * 
 * 5. When onShapeChange() is triggered:
 *    - Optimization profile changes
 *    - Input shape changes via setInputShape()
 *    - First execution after engine creation
 */

int main() {
    demonstrate_performance_difference();
    return 0;
}
