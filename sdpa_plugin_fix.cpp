#include <iostream>
#include <memory>
#include <vector>
#include <cudnn_frontend.h>
#include <cuda_runtime.h>
#include <nvinfer1/plugin.h>

// Assuming these are defined elsewhere
#define LFATAL(msg) std::cerr << "FATAL: " << msg << std::endl
#define CUDA_CHECK(call) call
#define PLUGIN_CHECK_CUDNN(call) call

namespace fe = cudnn_frontend;

enum INOUT_POS { q = 0, k = 1, v = 2, output = 0 };
const int32_t Q_UID = 1, K_UID = 2, V_UID = 3, O_UID = 4;

class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration parameters stored from configurePlugin
    int64_t b_, h_q_, h_k_, h_v_, s_q_, s_kv_, d_qk_, d_v_;
    float attn_scale_;
    bool causal_mask_;

    // Resources initialized in initialize()
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    bool initialized_;

    // Helper functions
    std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims& dims) {
        return {dims.d[0], dims.d[1], dims.d[2], dims.d[3]};
    }

    std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
        cudnnHandle_t handle;
        cudnnCreate(&handle);
        return std::shared_ptr<cudnnHandle_t>(new cudnnHandle_t(handle),
            [](cudnnHandle_t* p) { if (p && *p) cudnnDestroy(*p); delete p; });
    }

    std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(int64_t const b,
                                                                int64_t const h_q,
                                                                int64_t const h_k,
                                                                int64_t const h_v,
                                                                int64_t const s_q,
                                                                int64_t const s_kv,
                                                                int64_t const d_qk,
                                                                int64_t const d_v,
                                                                float const attn_scale = 1.0f,
                                                                bool const causal_mask = true) {
        // Create a graph and set common global properties.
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

        auto sdpa_options =
            fe::graph::SDPA_attributes().set_name("flash_attention").set_attn_scale(attn_scale);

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

public:
    SdpaCudnn() : initialized_(false), o_tensor_ptr_(nullptr), o_tensor_sz_(0) {}

    ~SdpaCudnn() {
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
        }
    }

    // Store configuration parameters, but don't do heavy initialization
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
        // [batch, head, seq, dim]
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

        b_ = q_shape[0];     // batch size
        h_q_ = q_shape[1];   // head dim
        h_k_ = k_shape[1];   // head dim
        h_v_ = v_shape[1];   // head dim
        s_q_ = q_shape[2];   // q tensor is padded to this seq length
        s_kv_ = k_shape[2];  // k and v tensor is padded to this seq length
        d_qk_ = q_shape[3];  // hidden dim
        d_v_ = v_shape[3];   // hidden dim

        attn_scale_ = 1.0f / sqrt(d_qk_);
        causal_mask_ = true; // Assuming causal mask as in original code

        // Note: Heavy initialization moved to initialize()
    }

    // Do the heavy initialization here - called once during engine initialization
    int32_t initialize() noexcept override {
        if (initialized_) {
            return 0; // Already initialized
        }

        try {
            cudnn_handle_ptr_ = create_cudnn_handle();

            graph_ptr_ = create_sdpa_forward_graph(b_, h_q_, h_k_, h_v_, s_q_, s_kv_, d_qk_, d_v_,
                                                  attn_scale_, causal_mask_);

            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                LFATAL("graph is not good.");
                return -1;
            }

            o_tensor_sz_ = b_ * h_q_ * s_q_ * d_v_ * sizeof(__half); // BF16 is __half
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));

            initialized_ = true;
            return 0;
        } catch (const std::exception& e) {
            LFATAL(std::string("Initialization failed: ") + e.what());
            return -1;
        }
    }

    // Cleanup resources
    void terminate() noexcept override {
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
        graph_ptr_.reset();
        cudnn_handle_ptr_.reset();
        initialized_ = false;
    }

    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        if (!initialized_ || cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
            LFATAL("Plugin not properly initialized.");
            return -1;
        }

        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}};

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

    // Other required IPluginV2DynamicExt methods would need to be implemented...
    // (getOutputDimensions, supportsFormatCombination, etc.)
    // For brevity, only the modified methods are shown
};

int main() {
    std::cout << "This is a demonstration of the fixed SdpaCudnn plugin implementation." << std::endl;
    std::cout << "Key changes:" << std::endl;
    std::cout << "1. Moved graph construction and CUDA allocation from configurePlugin() to initialize()" << std::endl;
    std::cout << "2. Added initialization flag to prevent redundant setup" << std::endl;
    std::cout << "3. configurePlugin() now only stores configuration parameters" << std::endl;
    std::cout << "4. Added proper cleanup in terminate()" << std::endl;
    return 0;
}