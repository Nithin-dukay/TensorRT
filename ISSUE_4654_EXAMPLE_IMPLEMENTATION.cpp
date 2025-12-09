/*
 * Example Implementation for Issue #4654
 * Demonstrates proper handling of configurePlugin() to avoid repeated graph rebuilds
 * 
 * This file shows the corrected implementation pattern for a TensorRT plugin
 * that uses cuDNN frontend graph API with expensive initialization.
 */

#include <cuda_runtime.h>
#include <cudnn.h>
#include <memory>
#include <vector>
#include <unordered_map>
#include <cmath>

// Assuming these are defined elsewhere in your codebase
// #include "cudnn_frontend.h"
// namespace fe = cudnn_frontend;

// ============================================================================
// HEADER SECTION (SdpaCudnn.h)
// ============================================================================

class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
public:
    // Constructor
    SdpaCudnn(bool causal_mask = true);
    
    // Deserialization constructor
    SdpaCudnn(const void* data, size_t length);
    
    // IPluginV2 methods
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    
    // IPluginV2DynamicExt methods
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override;
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override;
    
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    
    // Other required methods...
    
private:
    // Configuration cache structure
    struct GraphConfig {
        int64_t b = -1;      // batch size
        int64_t h_q = -1;    // query heads
        int64_t h_k = -1;    // key heads
        int64_t h_v = -1;    // value heads
        int64_t s_q = -1;    // query sequence length
        int64_t s_kv = -1;   // key/value sequence length
        int64_t d_qk = -1;   // query/key dimension
        int64_t d_v = -1;    // value dimension
        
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
    
    // Helper method to build the graph
    void buildGraphForConfig(const GraphConfig& config);
    
    // Member variables
    bool causal_mask_;
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    
    // Output tensor buffer
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    
    // Cache for avoiding unnecessary rebuilds
    GraphConfig cached_config_;
    bool graph_built_ = false;
    
    // UIDs for tensor mapping
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
    
    // Input/output positions
    struct INOUT_POS {
        static constexpr int q = 0;
        static constexpr int k = 1;
        static constexpr int v = 2;
        static constexpr int output = 0;
    };
};

// ============================================================================
// IMPLEMENTATION SECTION (SdpaCudnn.cpp)
// ============================================================================

SdpaCudnn::SdpaCudnn(bool causal_mask)
    : causal_mask_(causal_mask)
    , cudnn_handle_ptr_(nullptr)
    , graph_ptr_(nullptr)
    , o_tensor_ptr_(nullptr)
    , o_tensor_sz_(0)
    , cached_config_()
    , graph_built_(false) {
}

SdpaCudnn::SdpaCudnn(const void* data, size_t length) {
    // Deserialize plugin state
    const char* d = static_cast<const char*>(data);
    
    // Read causal_mask flag
    causal_mask_ = *reinterpret_cast<const bool*>(d);
    d += sizeof(bool);
    
    // Initialize other members
    cudnn_handle_ptr_ = nullptr;
    graph_ptr_ = nullptr;
    o_tensor_ptr_ = nullptr;
    o_tensor_sz_ = 0;
    cached_config_ = GraphConfig{};
    graph_built_ = false;
}

int32_t SdpaCudnn::initialize() noexcept {
    try {
        // ONE-TIME INITIALIZATION
        // This is called once after engine deserialization
        // Perfect place for creating handles and other one-time setup
        
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
            if (cudnn_handle_ptr_ == nullptr) {
                LFATAL("Failed to create cuDNN handle");
                return -1;
            }
        }
        
        return 0;
    } catch (const std::exception& e) {
        LFATAL("Initialize failed: " << e.what());
        return -1;
    }
}

void SdpaCudnn::terminate() noexcept {
    try {
        // Clean up all resources
        
        // Free output tensor
        if (o_tensor_ptr_ != nullptr) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        o_tensor_sz_ = 0;
        
        // Reset graph
        graph_ptr_.reset();
        
        // Reset handle
        cudnn_handle_ptr_.reset();
        
        // Reset cache
        cached_config_ = GraphConfig{};
        graph_built_ = false;
        
    } catch (const std::exception& e) {
        LFATAL("Terminate failed: " << e.what());
    }
}

void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    try {
        // Validate inputs
        if (inputDesc == nullptr || out == nullptr) {
            LFATAL("Invalid input/output descriptors");
            return;
        }
        
        if (nbInputs != 3 || nbOutputs != 1) {
            LFATAL("Expected 3 inputs and 1 output");
            return;
        }
        
        // Extract current dimensions from input descriptors
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        // Build current configuration
        GraphConfig current_config;
        current_config.b = q_shape[0];
        current_config.h_q = q_shape[1];
        current_config.h_k = k_shape[1];
        current_config.h_v = v_shape[1];
        current_config.s_q = q_shape[2];
        current_config.s_kv = k_shape[2];
        current_config.d_qk = q_shape[3];
        current_config.d_v = v_shape[3];
        
        // Check if dimensions are valid (not wildcards or uninitialized)
        if (!current_config.isValid()) {
            // This can happen during build phase with wildcard dimensions
            // Skip configuration until we have concrete dimensions
            LDEBUG("Skipping configuration - dimensions not yet concrete");
            return;
        }
        
        // *** KEY OPTIMIZATION: Check if we need to rebuild ***
        if (graph_built_ && current_config == cached_config_) {
            // Graph already built for these exact dimensions
            // No need to rebuild - this saves significant time!
            LDEBUG("Skipping graph rebuild - dimensions unchanged");
            return;
        }
        
        // Dimensions changed or first time building - proceed with rebuild
        LINFO("Building/rebuilding cuDNN graph for dimensions: "
              << "b=" << current_config.b 
              << " h_q=" << current_config.h_q 
              << " s_q=" << current_config.s_q 
              << " d_qk=" << current_config.d_qk);
        
        // Build the graph for new configuration
        buildGraphForConfig(current_config);
        
        // Update cache to reflect current configuration
        cached_config_ = current_config;
        graph_built_ = true;
        
    } catch (const std::exception& e) {
        LFATAL("configurePlugin failed: " << e.what());
    }
}

void SdpaCudnn::buildGraphForConfig(const GraphConfig& config) {
    // Ensure cuDNN handle exists
    if (cudnn_handle_ptr_ == nullptr) {
        cudnn_handle_ptr_ = create_cudnn_handle();
        if (cudnn_handle_ptr_ == nullptr) {
            throw std::runtime_error("Failed to create cuDNN handle");
        }
    }
    
    // Calculate attention scale
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(config.d_qk));
    
    // Create the cuDNN graph
    graph_ptr_ = create_sdpa_forward_graph(
        config.b, config.h_q, config.h_k, config.h_v,
        config.s_q, config.s_kv, config.d_qk, config.d_v,
        attn_scale, causal_mask_
    );
    
    if (graph_ptr_ == nullptr) {
        throw std::runtime_error("Failed to create cuDNN graph");
    }
    
    // Build the graph
    if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
        throw std::runtime_error("Failed to build cuDNN graph");
    }
    
    // Calculate output tensor size
    size_t new_o_tensor_sz = config.b * config.h_q * config.s_q * config.d_v * sizeof(__half);
    
    // Allocate or reallocate output tensor if size changed
    if (new_o_tensor_sz != o_tensor_sz_ || o_tensor_ptr_ == nullptr) {
        // Free old buffer if it exists
        if (o_tensor_ptr_ != nullptr) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        
        // Allocate new buffer
        cudaError_t err = cudaMalloc(&o_tensor_ptr_, new_o_tensor_sz);
        if (err != cudaSuccess) {
            throw std::runtime_error("Failed to allocate output tensor: " + 
                                   std::string(cudaGetErrorString(err)));
        }
        
        o_tensor_sz_ = new_o_tensor_sz;
    }
}

int32_t SdpaCudnn::enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                           const nvinfer1::PluginTensorDesc* outputDesc,
                           const void* const* inputs,
                           void* const* outputs,
                           void* workspace,
                           cudaStream_t stream) noexcept {
    try {
        // Validate that plugin is properly configured
        if (cudnn_handle_ptr_ == nullptr) {
            LFATAL("cuDNN handle not initialized");
            return -1;
        }
        
        if (graph_ptr_ == nullptr) {
            LFATAL("cuDNN graph not built");
            return -1;
        }
        
        if (o_tensor_ptr_ == nullptr) {
            LFATAL("Output tensor not allocated");
            return -1;
        }
        
        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];
        
        // Build variant pack for cuDNN graph execution
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };
        
        // Set stream for cuDNN operations
        auto handle = *cudnn_handle_ptr_;
        cudnnSetStream(handle, stream);
        
        // Execute the cuDNN graph
        if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("cuDNN graph execution failed");
            return -1;
        }
        
        // Copy result to output
        cudaError_t err = cudaMemcpyAsync(
            outputs[INOUT_POS::output],
            o_tensor_ptr_,
            o_tensor_sz_,
            cudaMemcpyDeviceToDevice,
            stream
        );
        
        if (err != cudaSuccess) {
            LFATAL("Failed to copy output: " << cudaGetErrorString(err));
            return -1;
        }
        
        return 0;
        
    } catch (const std::exception& e) {
        LFATAL("enqueue failed: " << e.what());
        return -1;
    }
}

nvinfer1::IPluginV2DynamicExt* SdpaCudnn::clone() const noexcept {
    try {
        // Create new plugin instance
        auto* plugin = new SdpaCudnn(causal_mask_);
        
        // Copy cache state (important for avoiding unnecessary rebuilds in cloned plugin)
        plugin->cached_config_ = cached_config_;
        plugin->graph_built_ = graph_built_;
        
        // Note: Don't copy cudnn_handle_ptr_, graph_ptr_, or device pointers
        // These will be initialized when the cloned plugin is attached to a context
        
        return plugin;
        
    } catch (const std::exception& e) {
        LFATAL("clone failed: " << e.what());
        return nullptr;
    }
}

// ============================================================================
// HELPER FUNCTION: Create SDPA Forward Graph
// ============================================================================

std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(
    int64_t const b,
    int64_t const h_q,
    int64_t const h_k,
    int64_t const h_v,
    int64_t const s_q,
    int64_t const s_kv,
    int64_t const d_qk,
    int64_t const d_v,
    float const attn_scale,
    bool const causal_mask) {
    
    // Create a graph and set common global properties
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::BFLOAT16)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    
    // Define Q tensor
    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("Q")
                              .set_uid(SdpaCudnn::Q_UID)
                              .set_dim({b, h_q, s_q, d_qk})
                              .set_stride({h_q * s_q * d_qk, s_q * d_qk, d_qk, 1}));
    
    // Define K tensor
    auto K = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("K")
                              .set_uid(SdpaCudnn::K_UID)
                              .set_dim({b, h_k, s_kv, d_qk})
                              .set_stride({h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1}));
    
    // Define V tensor
    auto V = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("V")
                              .set_uid(SdpaCudnn::V_UID)
                              .set_dim({b, h_v, s_kv, d_v})
                              .set_stride({h_v * s_kv * d_v, s_kv * d_v, d_v, 1}));
    
    // Configure SDPA options
    auto sdpa_options = fe::graph::SDPA_attributes()
                           .set_name("flash_attention")
                           .set_attn_scale(attn_scale);
    
    if (causal_mask) {
        sdpa_options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
                   .set_diagonal_band_right_bound(0);
    }
    
    // Create SDPA operation
    auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_options);
    
    // Configure output tensor
    O->set_output(true)
     .set_dim({b, h_q, s_q, d_v})
     .set_stride({h_q * s_q * d_v, s_q * d_v, d_v, 1})
     .set_uid(SdpaCudnn::O_UID);
    
    return graph;
}

// ============================================================================
// USAGE NOTES
// ============================================================================

/*
 * Key Points:
 * 
 * 1. ONE-TIME INITIALIZATION in initialize():
 *    - Create cuDNN handle
 *    - Allocate persistent resources
 *    - Called once after engine deserialization
 * 
 * 2. CONDITIONAL REBUILD in configurePlugin():
 *    - Check if dimensions changed
 *    - Only rebuild graph when necessary
 *    - Cache current configuration
 *    - Called during build phase and when shapes change at runtime
 * 
 * 3. FAST EXECUTION in enqueue():
 *    - Use pre-built graph
 *    - No expensive initialization
 *    - Called for every inference
 * 
 * 4. CLEANUP in terminate():
 *    - Free all resources
 *    - Reset cache
 *    - Called before plugin destruction
 * 
 * Performance Impact:
 * - Before: Graph rebuilt every execution (~10-100ms overhead)
 * - After: Graph rebuilt only on shape changes (typically once)
 * - Speedup: 10-1000x for repeated inferences with same shapes
 */
