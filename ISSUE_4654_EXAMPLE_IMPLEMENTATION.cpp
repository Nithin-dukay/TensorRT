/*
 * Example Implementation for GitHub Issue #4654
 * 
 * This file demonstrates the correct way to implement a TensorRT plugin
 * with cuDNN frontend graph that should be built only once.
 * 
 * Key Points:
 * - configurePlugin() is called multiple times (build + runtime)
 * - initialize() is called once for one-time setup
 * - Use member variables to track initialization state
 */

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cudnn_frontend.h>
#include <memory>
#include <unordered_map>
#include <cmath>
#include <cstring>

namespace fe = cudnn_frontend;

// UIDs for tensor identification
constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;

// Input/Output positions
struct INOUT_POS {
    static constexpr int q = 0;
    static constexpr int k = 1;
    static constexpr int v = 2;
    static constexpr int output = 0;
};

// Helper function to create SDPA forward graph
std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(
    int64_t const b,
    int64_t const h_q,
    int64_t const h_k,
    int64_t const h_v,
    int64_t const s_q,
    int64_t const s_kv,
    int64_t const d_qk,
    int64_t const d_v,
    float const attn_scale = 1.0f,
    bool const causal_mask = true) {
    
    // Create a graph and set common global properties
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::BFLOAT16)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("Q")
                              .set_uid(Q_UID)
                              .set_dim({b, h_q, s_q, d_qk})
                              .set_stride({h_q * s_q * d_qk, s_q * d_qk, d_qk, 1}));

    auto K = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("K")
                              .set_uid(K_UID)
                              .set_dim({b, h_k, s_kv, d_qk})
                              .set_stride({h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1}));

    auto V = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("V")
                              .set_uid(V_UID)
                              .set_dim({b, h_v, s_kv, d_v})
                              .set_stride({h_v * s_kv * d_v, s_kv * d_v, d_v, 1}));

    auto sdpa_options = fe::graph::SDPA_attributes()
                           .set_name("flash_attention")
                           .set_attn_scale(attn_scale);

    if (causal_mask) {
        sdpa_options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
                   .set_diagonal_band_right_bound(0);
    }

    auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_options);

    O->set_output(true)
     .set_dim({b, h_q, s_q, d_v})
     .set_stride({h_q * s_q * d_v, s_q * d_v, d_v, 1})
     .set_uid(O_UID);

    return graph;
}

// Helper function to create cuDNN handle
std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
    cudnnHandle_t handle;
    cudnnCreate(&handle);
    return std::shared_ptr<cudnnHandle_t>(
        new cudnnHandle_t(handle),
        [](cudnnHandle_t* h) {
            if (h && *h) {
                cudnnDestroy(*h);
            }
            delete h;
        }
    );
}

// Helper to convert nvinfer1::Dims to vector
std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims& dims) {
    std::vector<int64_t> shape;
    for (int i = 0; i < dims.nbDims; ++i) {
        shape.push_back(dims.d[i]);
    }
    return shape;
}

/**
 * CORRECT IMPLEMENTATION: SdpaCudnn Plugin
 * 
 * This implementation demonstrates the proper use of plugin lifecycle methods:
 * - configurePlugin(): Store configuration parameters (called multiple times)
 * - initialize(): Build graph and allocate resources (called once)
 * - enqueue(): Execute the graph (called for each inference)
 * - terminate(): Cleanup resources (called once)
 */
class SdpaCudnnPlugin : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration parameters (set in configurePlugin)
    struct Config {
        int64_t b{0};
        int64_t h_q{0};
        int64_t h_k{0};
        int64_t h_v{0};
        int64_t s_q{0};
        int64_t s_kv{0};
        int64_t d_qk{0};
        int64_t d_v{0};
        float attn_scale{1.0f};
        
        bool operator==(const Config& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v &&
                   std::abs(attn_scale - other.attn_scale) < 1e-6f;
        }
        
        bool operator!=(const Config& other) const {
            return !(*this == other);
        }
    };
    
    Config config_;
    Config last_initialized_config_;
    
    // Runtime resources (created in initialize)
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    
    // State tracking
    bool is_initialized_;
    bool graph_built_;
    
    std::string plugin_namespace_;
    std::string plugin_name_;

public:
    SdpaCudnnPlugin(const std::string& name = "SdpaCudnn")
        : plugin_name_(name)
        , o_tensor_ptr_(nullptr)
        , o_tensor_sz_(0)
        , is_initialized_(false)
        , graph_built_(false) {
        std::memset(&config_, 0, sizeof(Config));
        std::memset(&last_initialized_config_, 0, sizeof(Config));
    }
    
    ~SdpaCudnnPlugin() override {
        terminate();
    }
    
    // ========================================================================
    // IPluginV2DynamicExt Methods
    // ========================================================================
    
    /**
     * configurePlugin: Called multiple times during build and runtime
     * 
     * Purpose: Store configuration parameters, validate inputs
     * DO NOT: Build graphs, allocate GPU memory, or perform expensive operations
     */
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* inputDesc,
        int32_t nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* outputDesc,
        int32_t nbOutputs) noexcept override {
        
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1) {
            // Log error
            return;
        }
        
        // Extract shape information from input descriptors
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        // Store configuration
        config_.b = q_shape[0];
        config_.h_q = q_shape[1];
        config_.h_k = k_shape[1];
        config_.h_v = v_shape[1];
        config_.s_q = q_shape[2];
        config_.s_kv = k_shape[2];
        config_.d_qk = q_shape[3];
        config_.d_v = v_shape[3];
        config_.attn_scale = 1.0f / std::sqrt(static_cast<float>(config_.d_qk));
        
        // Calculate output tensor size
        o_tensor_sz_ = config_.b * config_.h_q * config_.s_q * config_.d_v * sizeof(__nv_bfloat16);
        
        // If configuration changed, mark for reinitialization
        if (config_ != last_initialized_config_) {
            graph_built_ = false;
        }
    }
    
    /**
     * initialize: Called ONCE after configuration
     * 
     * Purpose: Build graphs, allocate resources, perform one-time setup
     * This is where expensive operations should happen
     */
    int32_t initialize() noexcept override {
        try {
            // Create cuDNN handle once (if not already created)
            if (!cudnn_handle_ptr_) {
                cudnn_handle_ptr_ = create_cudnn_handle();
                if (!cudnn_handle_ptr_) {
                    // Log error: Failed to create cuDNN handle
                    return -1;
                }
            }
            
            // Build graph only if configuration changed or not yet built
            if (!graph_built_ || config_ != last_initialized_config_) {
                // Build the cuDNN graph (expensive operation - done once!)
                graph_ptr_ = create_sdpa_forward_graph(
                    config_.b, config_.h_q, config_.h_k, config_.h_v,
                    config_.s_q, config_.s_kv, config_.d_qk, config_.d_v,
                    config_.attn_scale, true);
                
                if (!graph_ptr_) {
                    // Log error: Failed to create graph
                    return -1;
                }
                
                // Build the graph with cuDNN
                auto build_status = graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A});
                if (!build_status.is_good()) {
                    // Log error: Graph build failed
                    return -1;
                }
                
                // Allocate output tensor
                if (o_tensor_ptr_) {
                    cudaFree(o_tensor_ptr_);
                    o_tensor_ptr_ = nullptr;
                }
                
                cudaError_t err = cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);
                if (err != cudaSuccess) {
                    // Log error: Failed to allocate output tensor
                    return -1;
                }
                
                // Update state
                last_initialized_config_ = config_;
                graph_built_ = true;
            }
            
            is_initialized_ = true;
            return 0;
        }
        catch (const std::exception& e) {
            // Log error: Exception during initialization
            return -1;
        }
    }
    
    /**
     * enqueue: Called for each inference execution
     * 
     * Purpose: Execute the pre-built graph
     * Should be fast - no graph building or resource allocation
     */
    int32_t enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc,
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream) noexcept override {
        
        // Verify initialization
        if (!is_initialized_ || !graph_built_ || !cudnn_handle_ptr_ || !graph_ptr_) {
            // Log error: Plugin not properly initialized
            return -1;
        }
        
        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];
        
        // Prepare variant pack for graph execution
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };
        
        // Set stream for cuDNN operations
        auto handle = *cudnn_handle_ptr_;
        cudnnSetStream(handle, stream);
        
        // Execute the pre-built graph
        auto exec_status = graph_ptr_->execute(handle, variant_pack, workspace);
        if (!exec_status.is_good()) {
            // Log error: Graph execution failed
            return -1;
        }
        
        // Copy result to output buffer
        cudaError_t err = cudaMemcpyAsync(
            outputs[INOUT_POS::output],
            o_tensor_ptr_,
            o_tensor_sz_,
            cudaMemcpyDeviceToDevice,
            stream);
        
        if (err != cudaSuccess) {
            // Log error: Failed to copy output
            return -1;
        }
        
        return 0;
    }
    
    /**
     * terminate: Called once during cleanup
     * 
     * Purpose: Free resources, cleanup
     */
    void terminate() noexcept override {
        // Free output tensor
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        
        // Reset shared pointers (will destroy resources when ref count reaches 0)
        graph_ptr_.reset();
        cudnn_handle_ptr_.reset();
        
        // Reset state
        is_initialized_ = false;
        graph_built_ = false;
    }
    
    // ========================================================================
    // Other Required IPluginV2 Methods
    // ========================================================================
    
    const char* getPluginType() const noexcept override {
        return "SdpaCudnn";
    }
    
    const char* getPluginVersion() const noexcept override {
        return "1";
    }
    
    int32_t getNbOutputs() const noexcept override {
        return 1;
    }
    
    nvinfer1::DimsExprs getOutputDimensions(
        int32_t outputIndex,
        const nvinfer1::DimsExprs* inputs,
        int32_t nbInputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override {
        
        // Output shape: [batch, h_q, s_q, d_v]
        nvinfer1::DimsExprs output;
        output.nbDims = 4;
        output.d[0] = inputs[INOUT_POS::q].d[0]; // batch
        output.d[1] = inputs[INOUT_POS::q].d[1]; // h_q
        output.d[2] = inputs[INOUT_POS::q].d[2]; // s_q
        output.d[3] = inputs[INOUT_POS::v].d[3]; // d_v
        return output;
    }
    
    bool supportsFormatCombination(
        int32_t pos,
        const nvinfer1::PluginTensorDesc* inOut,
        int32_t nbInputs,
        int32_t nbOutputs) noexcept override {
        
        // All inputs and outputs should be BF16
        return inOut[pos].type == nvinfer1::DataType::kBF16 &&
               inOut[pos].format == nvinfer1::TensorFormat::kLINEAR;
    }
    
    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs,
        int32_t nbInputs,
        const nvinfer1::PluginTensorDesc* outputs,
        int32_t nbOutputs) const noexcept override {
        
        // Return workspace size required by cuDNN graph
        // This can be queried from the graph after building
        return 0; // Placeholder
    }
    
    nvinfer1::DataType getOutputDataType(
        int32_t index,
        const nvinfer1::DataType* inputTypes,
        int32_t nbInputs) const noexcept override {
        
        return nvinfer1::DataType::kBF16;
    }
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        plugin_namespace_ = pluginNamespace;
    }
    
    const char* getPluginNamespace() const noexcept override {
        return plugin_namespace_.c_str();
    }
    
    size_t getSerializationSize() const noexcept override {
        return sizeof(Config);
    }
    
    void serialize(void* buffer) const noexcept override {
        std::memcpy(buffer, &config_, sizeof(Config));
    }
    
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {
        auto* plugin = new SdpaCudnnPlugin(plugin_name_);
        plugin->config_ = config_;
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
    }
    
    void destroy() noexcept override {
        delete this;
    }
};

/**
 * Key Takeaways:
 * 
 * 1. configurePlugin() is called multiple times - use it only for configuration
 * 2. initialize() is called once - use it for expensive one-time setup
 * 3. Track initialization state to avoid rebuilding graphs unnecessarily
 * 4. For dynamic shapes, compare configurations and rebuild only when needed
 * 5. Clean up resources properly in terminate() and destructor
 * 
 * Performance Impact:
 * - Before: Graph rebuilt on every shape change (expensive!)
 * - After: Graph built once in initialize() (optimal!)
 */
