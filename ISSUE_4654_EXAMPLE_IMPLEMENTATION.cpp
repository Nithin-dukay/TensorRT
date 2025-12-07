/**
 * Example Implementation for GitHub Issue #4654
 * 
 * This file demonstrates the correct way to implement a TensorRT plugin
 * with cuDNN graph construction, ensuring one-time initialization.
 * 
 * Key Points:
 * - configurePlugin(): Store configuration parameters only
 * - initialize(): Build graph and allocate resources (called once)
 * - enqueue(): Execute pre-built graph
 * - terminate(): Clean up resources
 */

#include <NvInfer.h>
#include <cudnn_frontend.h>
#include <memory>
#include <vector>
#include <cmath>
#include <unordered_map>

namespace fe = cudnn_frontend;

// UID constants for tensor identification
constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;

// Input/Output position enum
enum INOUT_POS {
    q = 0,
    k = 1,
    v = 2,
    output = 0
};

/**
 * Helper function to create cuDNN handle
 */
std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        return nullptr;
    }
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

/**
 * Helper function to convert nvinfer1::Dims to std::vector<int64_t>
 */
std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims& dims) {
    std::vector<int64_t> shape;
    shape.reserve(dims.nbDims);
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        shape.push_back(dims.d[i]);
    }
    return shape;
}

/**
 * Create SDPA forward graph
 * This function constructs the cuDNN graph for scaled dot-product attention
 */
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

    // Define Q tensor
    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("Q")
                              .set_uid(Q_UID)
                              .set_dim({b, h_q, s_q, d_qk})
                              .set_stride({h_q * s_q * d_qk, s_q * d_qk, d_qk, 1}));

    // Define K tensor
    auto K = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("K")
                              .set_uid(K_UID)
                              .set_dim({b, h_k, s_kv, d_qk})
                              .set_stride({h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1}));

    // Define V tensor
    auto V = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("V")
                              .set_uid(V_UID)
                              .set_dim({b, h_v, s_kv, d_v})
                              .set_stride({h_v * s_kv * d_v, s_kv * d_v, d_v, 1}));

    // Configure SDPA operation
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
     .set_uid(O_UID);

    return graph;
}

/**
 * SDPA cuDNN Plugin Implementation
 * 
 * This plugin demonstrates the correct lifecycle management for
 * TensorRT plugins with cuDNN graph construction.
 */
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // ========================================================================
    // Configuration Parameters (set in configurePlugin)
    // ========================================================================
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
    
    // ========================================================================
    // Initialization State
    // ========================================================================
    bool mInitialized{false};
    
    // ========================================================================
    // Resources (created in initialize, destroyed in terminate)
    // ========================================================================
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_{nullptr};
    size_t o_tensor_sz_{0};
    
    // Plugin metadata
    std::string mPluginNamespace;
    
public:
    SdpaCudnn() = default;
    
    SdpaCudnn(const SdpaCudnn& other)
        : mBatch(other.mBatch)
        , mHeadQ(other.mHeadQ)
        , mHeadK(other.mHeadK)
        , mHeadV(other.mHeadV)
        , mSeqQ(other.mSeqQ)
        , mSeqKV(other.mSeqKV)
        , mDimQK(other.mDimQK)
        , mDimV(other.mDimV)
        , mAttnScale(other.mAttnScale)
        , mCausalMask(other.mCausalMask)
        , mPluginNamespace(other.mPluginNamespace) {
        // Note: Do NOT copy initialized resources
        // Each clone will call initialize() separately
    }
    
    ~SdpaCudnn() override {
        terminate();
    }
    
    // ========================================================================
    // IPluginV2DynamicExt Methods
    // ========================================================================
    
    /**
     * configurePlugin - Called multiple times during build and execution
     * 
     * IMPORTANT: Only store configuration parameters here.
     * Do NOT create resources or build graphs.
     * 
     * This method is called:
     * - During engine build (with min/max/opt dimensions)
     * - At runtime when input shapes change
     */
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* inputDesc,
        int32_t nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out,
        int32_t nbOutputs) noexcept override {
        
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1) {
            // Log error
            return;
        }
        
        // Extract tensor shapes [batch, head, seq, dim]
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        // Store configuration parameters
        mBatch = q_shape[0];
        mHeadQ = q_shape[1];
        mHeadK = k_shape[1];
        mHeadV = v_shape[1];
        mSeqQ = q_shape[2];
        mSeqKV = k_shape[2];
        mDimQK = q_shape[3];
        mDimV = v_shape[3];
        
        // Calculate attention scale
        mAttnScale = 1.0f / std::sqrt(static_cast<float>(mDimQK));
        mCausalMask = true;
        
        // Pre-calculate output tensor size for later allocation
        o_tensor_sz_ = mBatch * mHeadQ * mSeqQ * mDimV * sizeof(__half);
        
        // NOTE: We do NOT create the cuDNN handle or build the graph here!
        // That will be done in initialize()
    }
    
    /**
     * initialize - Called once when the engine is created
     * 
     * This is the correct place for one-time initialization:
     * - Create cuDNN handle
     * - Build cuDNN graph
     * - Allocate persistent buffers
     */
    int32_t initialize() noexcept override {
        try {
            // Prevent re-initialization
            if (mInitialized) {
                return 0;
            }
            
            // Validate that configurePlugin was called
            if (mBatch <= 0 || mHeadQ <= 0 || mSeqQ <= 0 || mDimQK <= 0) {
                // Log error: configurePlugin must be called before initialize
                return -1;
            }
            
            // ================================================================
            // ONE-TIME INITIALIZATION: Create cuDNN handle
            // ================================================================
            cudnn_handle_ptr_ = create_cudnn_handle();
            if (!cudnn_handle_ptr_) {
                // Log error: Failed to create cuDNN handle
                return -1;
            }
            
            // ================================================================
            // ONE-TIME INITIALIZATION: Build cuDNN graph
            // ================================================================
            graph_ptr_ = create_sdpa_forward_graph(
                mBatch, mHeadQ, mHeadK, mHeadV,
                mSeqQ, mSeqKV, mDimQK, mDimV,
                mAttnScale, mCausalMask
            );
            
            if (!graph_ptr_) {
                // Log error: Failed to create SDPA graph
                return -1;
            }
            
            // Build the graph (this is the expensive operation)
            auto build_status = graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A});
            if (!build_status.is_good()) {
                // Log error: Graph build failed
                return -1;
            }
            
            // ================================================================
            // ONE-TIME INITIALIZATION: Allocate output buffer
            // ================================================================
            if (o_tensor_sz_ > 0) {
                cudaError_t err = cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);
                if (err != cudaSuccess) {
                    // Log error: Failed to allocate output tensor
                    return -1;
                }
            }
            
            mInitialized = true;
            return 0;
        }
        catch (const std::exception& e) {
            // Log exception
            return -1;
        }
    }
    
    /**
     * terminate - Called when the engine is destroyed
     * 
     * Clean up all resources allocated in initialize()
     */
    void terminate() noexcept override {
        // Free output tensor
        if (o_tensor_ptr_ != nullptr) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        
        // Reset shared pointers (automatically destroys resources)
        graph_ptr_.reset();
        cudnn_handle_ptr_.reset();
        
        mInitialized = false;
    }
    
    /**
     * enqueue - Execute the plugin
     * 
     * This method executes the pre-built cuDNN graph.
     * The graph should NOT be rebuilt here.
     */
    int32_t enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc,
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream) noexcept override {
        
        // Verify initialization
        if (!mInitialized || !cudnn_handle_ptr_ || !graph_ptr_) {
            // Log error: Plugin not initialized
            return -1;
        }
        
        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];
        
        // Create variant pack for graph execution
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
        
        // Copy output to final destination (async)
        cudaError_t err = cudaMemcpyAsync(
            outputs[INOUT_POS::output],
            o_tensor_ptr_,
            o_tensor_sz_,
            cudaMemcpyDeviceToDevice,
            stream
        );
        
        if (err != cudaSuccess) {
            // Log error: Output copy failed
            return -1;
        }
        
        return 0;
    }
    
    /**
     * getWorkspaceSize - Return workspace size needed
     */
    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs,
        int32_t nbInputs,
        const nvinfer1::PluginTensorDesc* outputs,
        int32_t nbOutputs) const noexcept override {
        
        // Query workspace size from cuDNN graph if available
        if (graph_ptr_) {
            return graph_ptr_->get_workspace_size();
        }
        return 0;
    }
    
    // ========================================================================
    // IPluginV2 Methods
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
    
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {
        try {
            auto* plugin = new SdpaCudnn(*this);
            plugin->setPluginNamespace(mPluginNamespace.c_str());
            return plugin;
        }
        catch (...) {
            return nullptr;
        }
    }
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        mPluginNamespace = pluginNamespace;
    }
    
    const char* getPluginNamespace() const noexcept override {
        return mPluginNamespace.c_str();
    }
    
    nvinfer1::DataType getOutputDataType(
        int32_t index,
        const nvinfer1::DataType* inputTypes,
        int32_t nbInputs) const noexcept override {
        return nvinfer1::DataType::kHALF;
    }
    
    nvinfer1::DimsExprs getOutputDimensions(
        int32_t outputIndex,
        const nvinfer1::DimsExprs* inputs,
        int32_t nbInputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override {
        
        // Output shape: [batch, head_q, seq_q, dim_v]
        nvinfer1::DimsExprs output;
        output.nbDims = 4;
        output.d[0] = inputs[0].d[0];  // batch
        output.d[1] = inputs[0].d[1];  // head_q
        output.d[2] = inputs[0].d[2];  // seq_q
        output.d[3] = inputs[2].d[3];  // dim_v (from V tensor)
        return output;
    }
    
    bool supportsFormatCombination(
        int32_t pos,
        const nvinfer1::PluginTensorDesc* inOut,
        int32_t nbInputs,
        int32_t nbOutputs) noexcept override {
        
        // All tensors should be BF16 and linear format
        return (inOut[pos].type == nvinfer1::DataType::kHALF &&
                inOut[pos].format == nvinfer1::TensorFormat::kLINEAR);
    }
    
    // ========================================================================
    // Serialization Methods
    // ========================================================================
    
    size_t getSerializationSize() const noexcept override {
        return sizeof(mBatch) + sizeof(mHeadQ) + sizeof(mHeadK) + 
               sizeof(mHeadV) + sizeof(mSeqQ) + sizeof(mSeqKV) + 
               sizeof(mDimQK) + sizeof(mDimV) + sizeof(mAttnScale) + 
               sizeof(mCausalMask);
    }
    
    void serialize(void* buffer) const noexcept override {
        char* d = static_cast<char*>(buffer);
        auto write = [&d](const auto& val) {
            std::memcpy(d, &val, sizeof(val));
            d += sizeof(val);
        };
        
        write(mBatch);
        write(mHeadQ);
        write(mHeadK);
        write(mHeadV);
        write(mSeqQ);
        write(mSeqKV);
        write(mDimQK);
        write(mDimV);
        write(mAttnScale);
        write(mCausalMask);
    }
    
    void destroy() noexcept override {
        delete this;
    }
};

/**
 * Plugin Creator
 */
class SdpaCudnnPluginCreator : public nvinfer1::IPluginCreator {
private:
    std::string mPluginNamespace;
    
public:
    const char* getPluginName() const noexcept override {
        return "SdpaCudnn";
    }
    
    const char* getPluginVersion() const noexcept override {
        return "1";
    }
    
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
        return nullptr;
    }
    
    nvinfer1::IPluginV2* createPlugin(
        const char* name,
        const nvinfer1::PluginFieldCollection* fc) noexcept override {
        try {
            auto* plugin = new SdpaCudnn();
            plugin->setPluginNamespace(mPluginNamespace.c_str());
            return plugin;
        }
        catch (...) {
            return nullptr;
        }
    }
    
    nvinfer1::IPluginV2* deserializePlugin(
        const char* name,
        const void* serialData,
        size_t serialLength) noexcept override {
        try {
            auto* plugin = new SdpaCudnn();
            plugin->setPluginNamespace(mPluginNamespace.c_str());
            
            // Deserialize configuration
            const char* d = static_cast<const char*>(serialData);
            auto read = [&d](auto& val) {
                std::memcpy(&val, d, sizeof(val));
                d += sizeof(val);
            };
            
            int64_t batch, headQ, headK, headV, seqQ, seqKV, dimQK, dimV;
            float attnScale;
            bool causalMask;
            
            read(batch);
            read(headQ);
            read(headK);
            read(headV);
            read(seqQ);
            read(seqKV);
            read(dimQK);
            read(dimV);
            read(attnScale);
            read(causalMask);
            
            return plugin;
        }
        catch (...) {
            return nullptr;
        }
    }
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        mPluginNamespace = pluginNamespace;
    }
    
    const char* getPluginNamespace() const noexcept override {
        return mPluginNamespace.c_str();
    }
};

// Register the plugin creator
REGISTER_TENSORRT_PLUGIN(SdpaCudnnPluginCreator);
