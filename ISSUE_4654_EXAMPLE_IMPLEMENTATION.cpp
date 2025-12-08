/*
 * Example Implementation for GitHub Issue #4654
 * SDPA Plugin with Proper configurePlugin() Caching
 * 
 * This file demonstrates the correct pattern for handling repeated
 * configurePlugin() calls in TensorRT plugins.
 */

#include <cuda_runtime.h>
#include <cudnn.h>
#include <memory>
#include <vector>
#include <unordered_map>
#include <cmath>

// Assuming these are defined elsewhere in your codebase
namespace fe {
    namespace graph {
        class Graph;
        class Tensor_attributes {
        public:
            using uid_t = int64_t;
        };
    }
    enum class DataType_t { BFLOAT16, FLOAT };
    enum class HeurMode_t { A };
}

// Plugin class definition
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
public:
    // Constructor
    SdpaCudnn(float attn_scale_override = -1.0f, bool causal_mask = true)
        : attn_scale_override_(attn_scale_override)
        , causal_mask_(causal_mask)
        , is_configured_(false)
        , o_tensor_ptr_(nullptr)
        , o_tensor_sz_(0) {
        // Initialize config to invalid values
        current_config_ = {-1, -1, -1, -1, -1, -1, -1, -1};
    }

    // Deserialization constructor
    SdpaCudnn(void const* data, size_t length) {
        // Deserialize plugin state
        const char* d = static_cast<const char*>(data);
        
        // Read configuration
        std::memcpy(&attn_scale_override_, d, sizeof(float));
        d += sizeof(float);
        std::memcpy(&causal_mask_, d, sizeof(bool));
        d += sizeof(bool);
        
        // Initialize runtime state
        is_configured_ = false;
        o_tensor_ptr_ = nullptr;
        o_tensor_sz_ = 0;
        current_config_ = {-1, -1, -1, -1, -1, -1, -1, -1};
    }

    ~SdpaCudnn() override {
        terminate();
    }

    // IPluginV2 methods
    int32_t getNbOutputs() const noexcept override {
        return 1;
    }

    // IPluginV2Ext methods
    nvinfer1::DataType getOutputDataType(
        int32_t index, 
        nvinfer1::DataType const* inputTypes, 
        int32_t nbInputs) const noexcept override {
        return nvinfer1::DataType::kHALF; // BF16 output
    }

    // IPluginV2DynamicExt methods
    nvinfer1::DimsExprs getOutputDimensions(
        int32_t outputIndex,
        nvinfer1::DimsExprs const* inputs,
        int32_t nbInputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override {
        
        // Output shape: [batch, h_q, s_q, d_v]
        // Same as Q except last dimension comes from V
        nvinfer1::DimsExprs output;
        output.nbDims = 4;
        output.d[0] = inputs[0].d[0]; // batch
        output.d[1] = inputs[0].d[1]; // h_q
        output.d[2] = inputs[0].d[2]; // s_q
        output.d[3] = inputs[2].d[3]; // d_v from V
        return output;
    }

    bool supportsFormatCombination(
        int32_t pos,
        nvinfer1::PluginTensorDesc const* inOut,
        int32_t nbInputs,
        int32_t nbOutputs) noexcept override {
        
        // All inputs and outputs should be BF16 (HALF) with linear format
        return (inOut[pos].type == nvinfer1::DataType::kHALF &&
                inOut[pos].format == nvinfer1::TensorFormat::kLINEAR);
    }

    /**
     * CRITICAL: This is called once during engine creation
     * Use this for one-time initialization that doesn't depend on dynamic dimensions
     */
    int32_t initialize() noexcept override {
        try {
            // Create cuDNN handle (one-time initialization)
            cudnn_handle_ptr_ = create_cudnn_handle();
            
            if (cudnn_handle_ptr_ == nullptr) {
                logError("Failed to create CUDNN handle in initialize()");
                return -1;
            }
            
            logInfo("SdpaCudnn plugin initialized successfully");
            return 0;
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in initialize(): ") + e.what());
            return -1;
        }
    }

    /**
     * CRITICAL: This is called multiple times in both build and execution phases
     * Implement caching to avoid rebuilding the graph unnecessarily
     */
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* inputDesc,
        int32_t nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out,
        int32_t nbOutputs) noexcept override {
        
        try {
            // Validate inputs
            if (nbInputs != 3 || nbOutputs != 1) {
                logError("Invalid number of inputs/outputs");
                return;
            }

            // Extract current dimensions
            GraphConfig new_config = extractConfig(inputDesc);

            // Check if dimensions are known (not wildcards)
            if (!isConfigValid(new_config)) {
                logInfo("configurePlugin called with unknown dimensions (build phase), skipping");
                return;
            }

            // Check if configuration changed
            if (is_configured_ && current_config_ == new_config) {
                logInfo("configurePlugin called with same dimensions, reusing existing graph");
                return; // No need to reconfigure
            }

            // Log configuration change
            if (is_configured_) {
                logInfo("Dimensions changed, rebuilding graph");
            } else {
                logInfo("First configuration, building graph");
            }

            // Build the graph with new configuration
            if (!buildGraph(new_config)) {
                logError("Failed to build graph");
                return;
            }

            // Allocate/reallocate output buffer if needed
            if (!allocateOutputBuffer(new_config)) {
                logError("Failed to allocate output buffer");
                return;
            }

            // Update cached configuration
            current_config_ = new_config;
            is_configured_ = true;
            
            logInfo("Graph configured successfully");
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in configurePlugin(): ") + e.what());
        }
    }

    size_t getWorkspaceSize(
        nvinfer1::PluginTensorDesc const* inputs,
        int32_t nbInputs,
        nvinfer1::PluginTensorDesc const* outputs,
        int32_t nbOutputs) const noexcept override {
        
        // Return workspace size needed by cuDNN graph
        // This should be queried from the graph after it's built
        if (graph_ptr_) {
            // Query actual workspace size from graph
            // return graph_ptr_->get_workspace_size();
        }
        return 0; // Or return a conservative estimate
    }

    int32_t enqueue(
        nvinfer1::PluginTensorDesc const* inputDesc,
        nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream) noexcept override {
        
        try {
            // Validate state
            if (!is_configured_) {
                logError("Plugin not configured before enqueue");
                return -1;
            }

            if (cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
                logError("CUDNN handle or graph not initialized");
                return -1;
            }

            // Get input pointers
            const void* q_ptr = inputs[0]; // Q
            const void* k_ptr = inputs[1]; // K
            const void* v_ptr = inputs[2]; // V

            // Prepare variant pack for cuDNN graph execution
            std::unordered_map<int64_t, void*> variant_pack = {
                {Q_UID, const_cast<void*>(q_ptr)},
                {K_UID, const_cast<void*>(k_ptr)},
                {V_UID, const_cast<void*>(v_ptr)},
                {O_UID, o_tensor_ptr_}
            };

            // Set stream for cuDNN
            auto handle = *cudnn_handle_ptr_;
            cudnnSetStream(handle, stream);

            // Execute the graph
            if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
                logError("Graph execution failed");
                return -1;
            }

            // Copy output to final destination
            // Note: Removed cudaStreamSynchronize - TensorRT manages synchronization
            cudaError_t err = cudaMemcpyAsync(
                outputs[0],
                o_tensor_ptr_,
                o_tensor_sz_,
                cudaMemcpyDeviceToDevice,
                stream);

            if (err != cudaSuccess) {
                logError(std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
                return -1;
            }

            return 0;
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in enqueue(): ") + e.what());
            return -1;
        }
    }

    void terminate() noexcept override {
        try {
            // Free output buffer
            if (o_tensor_ptr_ != nullptr) {
                cudaFree(o_tensor_ptr_);
                o_tensor_ptr_ = nullptr;
            }
            o_tensor_sz_ = 0;

            // Reset graph and handle
            graph_ptr_.reset();
            cudnn_handle_ptr_.reset();
            
            // Reset state
            is_configured_ = false;
            current_config_ = {-1, -1, -1, -1, -1, -1, -1, -1};
            
            logInfo("Plugin terminated successfully");
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in terminate(): ") + e.what());
        }
    }

    size_t getSerializationSize() const noexcept override {
        return sizeof(float) + sizeof(bool); // attn_scale_override + causal_mask
    }

    void serialize(void* buffer) const noexcept override {
        char* d = static_cast<char*>(buffer);
        
        std::memcpy(d, &attn_scale_override_, sizeof(float));
        d += sizeof(float);
        std::memcpy(d, &causal_mask_, sizeof(bool));
    }

    void destroy() noexcept override {
        delete this;
    }

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {
        try {
            auto* plugin = new SdpaCudnn(attn_scale_override_, causal_mask_);
            plugin->setPluginNamespace(namespace_.c_str());
            
            // Note: Don't copy runtime state (graph_ptr_, cudnn_handle_ptr_, etc.)
            // These will be recreated in initialize() and configurePlugin()
            
            return plugin;
        } catch (const std::exception& e) {
            logError(std::string("Exception in clone(): ") + e.what());
            return nullptr;
        }
    }

    void setPluginNamespace(char const* pluginNamespace) noexcept override {
        namespace_ = pluginNamespace;
    }

    char const* getPluginNamespace() const noexcept override {
        return namespace_.c_str();
    }

    char const* getPluginType() const noexcept override {
        return "SdpaCudnn";
    }

    char const* getPluginVersion() const noexcept override {
        return "1";
    }

    void attachToContext(
        cudnnContext* cudnnContext,
        cublasContext* cublasContext,
        nvinfer1::IGpuAllocator* gpuAllocator) noexcept override {
        // Optional: can be used for context-specific initialization
    }

    void detachFromContext() noexcept override {
        // Optional: cleanup context-specific resources
    }

private:
    // Configuration structure for caching
    struct GraphConfig {
        int64_t b;      // batch size
        int64_t h_q;    // query heads
        int64_t h_k;    // key heads
        int64_t h_v;    // value heads
        int64_t s_q;    // query sequence length
        int64_t s_kv;   // key/value sequence length
        int64_t d_qk;   // query/key dimension
        int64_t d_v;    // value dimension

        bool operator==(const GraphConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }

        bool operator!=(const GraphConfig& other) const {
            return !(*this == other);
        }
    };

    // Helper: Extract configuration from input descriptors
    GraphConfig extractConfig(const nvinfer1::DynamicPluginTensorDesc* inputDesc) const {
        GraphConfig config;
        
        // Q: [batch, h_q, s_q, d_qk]
        config.b = inputDesc[0].desc.dims.d[0];
        config.h_q = inputDesc[0].desc.dims.d[1];
        config.s_q = inputDesc[0].desc.dims.d[2];
        config.d_qk = inputDesc[0].desc.dims.d[3];
        
        // K: [batch, h_k, s_kv, d_qk]
        config.h_k = inputDesc[1].desc.dims.d[1];
        config.s_kv = inputDesc[1].desc.dims.d[2];
        
        // V: [batch, h_v, s_kv, d_v]
        config.h_v = inputDesc[2].desc.dims.d[1];
        config.d_v = inputDesc[2].desc.dims.d[3];
        
        return config;
    }

    // Helper: Check if configuration is valid (no wildcards)
    bool isConfigValid(const GraphConfig& config) const {
        return config.b > 0 && config.h_q > 0 && config.h_k > 0 &&
               config.h_v > 0 && config.s_q > 0 && config.s_kv > 0 &&
               config.d_qk > 0 && config.d_v > 0;
    }

    // Helper: Build cuDNN graph
    bool buildGraph(const GraphConfig& config) {
        try {
            if (cudnn_handle_ptr_ == nullptr) {
                logError("CUDNN handle not initialized");
                return false;
            }

            // Calculate attention scale
            float attn_scale = (attn_scale_override_ > 0.0f) 
                ? attn_scale_override_ 
                : 1.0f / std::sqrt(static_cast<float>(config.d_qk));

            // Create the graph
            graph_ptr_ = create_sdpa_forward_graph(
                config.b, config.h_q, config.h_k, config.h_v,
                config.s_q, config.s_kv, config.d_qk, config.d_v,
                attn_scale, causal_mask_);

            if (!graph_ptr_) {
                logError("Failed to create graph");
                return false;
            }

            // Build the graph
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                logError("Graph build failed");
                return false;
            }

            return true;
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in buildGraph(): ") + e.what());
            return false;
        }
    }

    // Helper: Allocate output buffer
    bool allocateOutputBuffer(const GraphConfig& config) {
        try {
            size_t new_size = config.b * config.h_q * config.s_q * config.d_v * sizeof(uint16_t); // BF16
            
            if (o_tensor_sz_ != new_size) {
                // Free old buffer
                if (o_tensor_ptr_ != nullptr) {
                    cudaFree(o_tensor_ptr_);
                    o_tensor_ptr_ = nullptr;
                }
                
                // Allocate new buffer
                cudaError_t err = cudaMalloc(&o_tensor_ptr_, new_size);
                if (err != cudaSuccess) {
                    logError(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
                    return false;
                }
                
                o_tensor_sz_ = new_size;
            }
            
            return true;
            
        } catch (const std::exception& e) {
            logError(std::string("Exception in allocateOutputBuffer(): ") + e.what());
            return false;
        }
    }

    // Helper: Create cuDNN handle (implement based on your codebase)
    std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
        cudnnHandle_t handle;
        cudnnStatus_t status = cudnnCreate(&handle);
        if (status != CUDNN_SUCCESS) {
            return nullptr;
        }
        return std::shared_ptr<cudnnHandle_t>(
            new cudnnHandle_t(handle),
            [](cudnnHandle_t* h) {
                if (h && *h) {
                    cudnnDestroy(*h);
                }
                delete h;
            });
    }

    // Helper: Create SDPA graph (implement based on your codebase)
    std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(
        int64_t b, int64_t h_q, int64_t h_k, int64_t h_v,
        int64_t s_q, int64_t s_kv, int64_t d_qk, int64_t d_v,
        float attn_scale, bool causal_mask) {
        
        // Your existing implementation here
        // This is just a placeholder
        return std::make_shared<fe::graph::Graph>();
    }

    // Logging helpers
    void logInfo(const std::string& msg) const {
        // Implement logging
    }

    void logError(const std::string& msg) const {
        // Implement error logging
    }

    // Member variables
    std::string namespace_;
    
    // Plugin configuration (serialized)
    float attn_scale_override_;
    bool causal_mask_;
    
    // Runtime state (not serialized)
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    
    // Caching state
    GraphConfig current_config_;
    bool is_configured_;
    
    // Tensor UIDs (define these based on your implementation)
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
};

// Plugin creator implementation would go here...
