/*
 * Example SDPA Plugin Implementation - Solution for Issue #4654
 * Demonstrates how to prevent repeated graph initialization
 */

#include "sdpa_plugin_example.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

// Note: In actual implementation, include cudnn_frontend headers
// #include <cudnn_frontend.h>
// namespace fe = cudnn_frontend;

namespace nvinfer1 {
namespace plugin {

namespace {
    const char* SDPA_PLUGIN_VERSION = "1";
    const char* SDPA_PLUGIN_NAME = "SdpaCudnn";
}

// ============================================================================
// SdpaCudnnPlugin Implementation
// ============================================================================

SdpaCudnnPlugin::SdpaCudnnPlugin(const std::string& name, bool causal_mask)
    : plugin_name_(name)
    , plugin_namespace_("")
    , causal_mask_(causal_mask)
    , cudnn_handle_(nullptr)
    , graph_(nullptr)
    , output_tensor_ptr_(nullptr)
    , output_tensor_size_(0)
    , is_graph_initialized_(false)  // KEY: Initialize flag to false
    , current_shape_config_{}
{
    std::cout << "[SdpaCudnnPlugin] Constructor called for: " << name << std::endl;
}

SdpaCudnnPlugin::~SdpaCudnnPlugin() {
    std::cout << "[SdpaCudnnPlugin] Destructor called" << std::endl;
    
    // Clean up CUDA resources
    if (output_tensor_ptr_ != nullptr) {
        cudaFree(output_tensor_ptr_);
        output_tensor_ptr_ = nullptr;
    }
    
    // CUDNN handle cleanup would go here
    // if (cudnn_handle_) { cudnnDestroy(*cudnn_handle_); }
}

void SdpaCudnnPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in, 
    int32_t nbInputs,
    const DynamicPluginTensorDesc* out, 
    int32_t nbOutputs) noexcept 
{
    std::cout << "[SdpaCudnnPlugin] configurePlugin called" << std::endl;
    
    try {
        assert(nbInputs == 3);
        assert(nbOutputs == 1);
        
        // Extract shape information from input descriptors
        std::vector<int64_t> q_shape = getShapeFromDims(in[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = getShapeFromDims(in[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = getShapeFromDims(in[INOUT_POS::v].desc.dims);

        // Create new shape configuration
        ShapeConfig new_config;
        new_config.b = q_shape[0];      // batch size
        new_config.h_q = q_shape[1];    // query heads
        new_config.h_k = k_shape[1];    // key heads
        new_config.h_v = v_shape[1];    // value heads
        new_config.s_q = q_shape[2];    // query sequence length
        new_config.s_kv = k_shape[2];   // key/value sequence length
        new_config.d_qk = q_shape[3];   // query/key hidden dimension
        new_config.d_v = v_shape[3];    // value hidden dimension

        // ====================================================================
        // KEY OPTIMIZATION: Only initialize graph when necessary
        // ====================================================================
        if (!is_graph_initialized_) {
            std::cout << "[SdpaCudnnPlugin] First-time initialization - building graph" << std::endl;
            initializeGraph(new_config);
            current_shape_config_ = new_config;
            is_graph_initialized_ = true;
        } 
        else if (new_config != current_shape_config_) {
            std::cout << "[SdpaCudnnPlugin] Shape changed - rebuilding graph" << std::endl;
            std::cout << "  Old: b=" << current_shape_config_.b 
                      << " h_q=" << current_shape_config_.h_q 
                      << " s_q=" << current_shape_config_.s_q << std::endl;
            std::cout << "  New: b=" << new_config.b 
                      << " h_q=" << new_config.h_q 
                      << " s_q=" << new_config.s_q << std::endl;
            
            initializeGraph(new_config);
            current_shape_config_ = new_config;
        }
        else {
            std::cout << "[SdpaCudnnPlugin] Shape unchanged - skipping graph rebuild" << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "[SdpaCudnnPlugin] configurePlugin failed: " << e.what() << std::endl;
    }
}

void SdpaCudnnPlugin::initializeGraph(const ShapeConfig& config) {
    std::cout << "[SdpaCudnnPlugin] initializeGraph called with:" << std::endl;
    std::cout << "  batch=" << config.b << ", h_q=" << config.h_q 
              << ", h_k=" << config.h_k << ", h_v=" << config.h_v << std::endl;
    std::cout << "  s_q=" << config.s_q << ", s_kv=" << config.s_kv 
              << ", d_qk=" << config.d_qk << ", d_v=" << config.d_v << std::endl;

    // Calculate attention scale
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(config.d_qk));
    
    // Create CUDNN handle if not exists
    if (cudnn_handle_ == nullptr) {
        std::cout << "[SdpaCudnnPlugin] Creating CUDNN handle" << std::endl;
        // In actual implementation:
        // cudnnHandle_t handle;
        // cudnnCreate(&handle);
        // cudnn_handle_ = std::make_shared<cudnnHandle_t>(handle);
    }

    // Build the CUDNN graph
    std::cout << "[SdpaCudnnPlugin] Building CUDNN graph..." << std::endl;
    graph_ = createSdpaForwardGraph(config, attn_scale);
    
    // In actual implementation, build the graph:
    // if (!graph_->build(*cudnn_handle_, {fe::HeurMode_t::A}).is_good()) {
    //     throw std::runtime_error("Graph build failed");
    // }
    
    std::cout << "[SdpaCudnnPlugin] Graph built successfully" << std::endl;

    // Allocate or reallocate output tensor
    size_t new_output_size = config.b * config.h_q * config.s_q * config.d_v * sizeof(uint16_t); // BF16
    
    if (output_tensor_ptr_ != nullptr && new_output_size != output_tensor_size_) {
        std::cout << "[SdpaCudnnPlugin] Reallocating output tensor" << std::endl;
        cudaFree(output_tensor_ptr_);
        output_tensor_ptr_ = nullptr;
    }
    
    if (output_tensor_ptr_ == nullptr) {
        std::cout << "[SdpaCudnnPlugin] Allocating output tensor: " 
                  << new_output_size << " bytes" << std::endl;
        output_tensor_size_ = new_output_size;
        cudaError_t err = cudaMalloc(&output_tensor_ptr_, output_tensor_size_);
        if (err != cudaSuccess) {
            throw std::runtime_error("Failed to allocate output tensor");
        }
    }
}

std::shared_ptr<cudnn_frontend::graph::Graph> 
SdpaCudnnPlugin::createSdpaForwardGraph(const ShapeConfig& config, float attn_scale) {
    std::cout << "[SdpaCudnnPlugin] createSdpaForwardGraph called" << std::endl;
    
    // In actual implementation, create the CUDNN frontend graph:
    /*
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::BFLOAT16)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("Q")
                              .set_uid(Q_UID)
                              .set_dim({config.b, config.h_q, config.s_q, config.d_qk})
                              .set_stride({config.h_q * config.s_q * config.d_qk, 
                                          config.s_q * config.d_qk, 
                                          config.d_qk, 1}));

    auto K = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("K")
                              .set_uid(K_UID)
                              .set_dim({config.b, config.h_k, config.s_kv, config.d_qk})
                              .set_stride({config.h_k * config.s_kv * config.d_qk, 
                                          config.s_kv * config.d_qk, 
                                          config.d_qk, 1}));

    auto V = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("V")
                              .set_uid(V_UID)
                              .set_dim({config.b, config.h_v, config.s_kv, config.d_v})
                              .set_stride({config.h_v * config.s_kv * config.d_v, 
                                          config.s_kv * config.d_v, 
                                          config.d_v, 1}));

    auto sdpa_options = fe::graph::SDPA_attributes()
                           .set_name("flash_attention")
                           .set_attn_scale(attn_scale);

    if (causal_mask_) {
        sdpa_options.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_right_bound(0);
    }

    auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_options);

    O->set_output(true)
      .set_dim({config.b, config.h_q, config.s_q, config.d_v})
      .set_stride({config.h_q * config.s_q * config.d_v, 
                   config.s_q * config.d_v, 
                   config.d_v, 1})
      .set_uid(O_UID);

    return graph;
    */
    
    // Placeholder for example
    return nullptr;
}

int32_t SdpaCudnnPlugin::enqueue(
    const PluginTensorDesc* inputDesc,
    const PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept 
{
    std::cout << "[SdpaCudnnPlugin] enqueue called" << std::endl;
    
    try {
        // Verify initialization
        if (!is_graph_initialized_ || graph_ == nullptr) {
            std::cerr << "[SdpaCudnnPlugin] ERROR: Graph not initialized!" << std::endl;
            return -1;
        }

        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        // In actual implementation, execute the graph:
        /*
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, output_tensor_ptr_}
        };

        auto handle = *cudnn_handle_;
        cudnnSetStream(handle, stream);

        if (!graph_->execute(handle, variant_pack, workspace).is_good()) {
            std::cerr << "[SdpaCudnnPlugin] Graph execution failed" << std::endl;
            return -1;
        }
        */

        // Copy output to TensorRT output buffer
        // NOTE: Removed cudaStreamSynchronize - let TensorRT handle synchronization
        cudaError_t err = cudaMemcpyAsync(
            outputs[INOUT_POS::output],
            output_tensor_ptr_,
            output_tensor_size_,
            cudaMemcpyDeviceToDevice,
            stream
        );
        
        if (err != cudaSuccess) {
            std::cerr << "[SdpaCudnnPlugin] cudaMemcpyAsync failed: " 
                      << cudaGetErrorString(err) << std::endl;
            return -1;
        }

        std::cout << "[SdpaCudnnPlugin] enqueue completed successfully" << std::endl;
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "[SdpaCudnnPlugin] enqueue failed: " << e.what() << std::endl;
        return -1;
    }
}

// ============================================================================
// Helper Methods
// ============================================================================

std::vector<int64_t> SdpaCudnnPlugin::getShapeFromDims(const Dims& dims) const {
    std::vector<int64_t> shape;
    shape.reserve(dims.nbDims);
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        shape.push_back(dims.d[i]);
    }
    return shape;
}

// ============================================================================
// IPluginV2DynamicExt Methods
// ============================================================================

IPluginV2DynamicExt* SdpaCudnnPlugin::clone() const noexcept {
    try {
        auto* plugin = new SdpaCudnnPlugin(plugin_name_, causal_mask_);
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
    } catch (const std::exception& e) {
        std::cerr << "[SdpaCudnnPlugin] clone failed: " << e.what() << std::endl;
        return nullptr;
    }
}

DimsExprs SdpaCudnnPlugin::getOutputDimensions(
    int32_t outputIndex,
    const DimsExprs* inputs,
    int32_t nbInputs,
    IExprBuilder& exprBuilder) noexcept 
{
    assert(outputIndex == 0);
    assert(nbInputs == 3);
    
    // Output shape: [batch, h_q, s_q, d_v]
    DimsExprs output;
    output.nbDims = 4;
    output.d[0] = inputs[INOUT_POS::q].d[0];  // batch
    output.d[1] = inputs[INOUT_POS::q].d[1];  // h_q
    output.d[2] = inputs[INOUT_POS::q].d[2];  // s_q
    output.d[3] = inputs[INOUT_POS::v].d[3];  // d_v
    
    return output;
}

bool SdpaCudnnPlugin::supportsFormatCombination(
    int32_t pos,
    const PluginTensorDesc* inOut,
    int32_t nbInputs,
    int32_t nbOutputs) noexcept 
{
    assert(nbInputs == 3);
    assert(nbOutputs == 1);
    assert(pos < nbInputs + nbOutputs);
    
    // All tensors should be BF16 with linear format
    const PluginTensorDesc& desc = inOut[pos];
    return (desc.type == DataType::kBF16 && desc.format == TensorFormat::kLINEAR);
}

size_t SdpaCudnnPlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs,
    int32_t nbInputs,
    const PluginTensorDesc* outputs,
    int32_t nbOutputs) const noexcept 
{
    // In actual implementation, query the graph for workspace size
    // return graph_->get_workspace_size();
    return 0;
}

DataType SdpaCudnnPlugin::getOutputDataType(
    int32_t index,
    const DataType* inputTypes,
    int32_t nbInputs) const noexcept 
{
    assert(index == 0);
    return DataType::kBF16;
}

// ============================================================================
// IPluginV2 Methods
// ============================================================================

const char* SdpaCudnnPlugin::getPluginType() const noexcept {
    return SDPA_PLUGIN_NAME;
}

const char* SdpaCudnnPlugin::getPluginVersion() const noexcept {
    return SDPA_PLUGIN_VERSION;
}

int32_t SdpaCudnnPlugin::getNbOutputs() const noexcept {
    return 1;
}

int32_t SdpaCudnnPlugin::initialize() noexcept {
    std::cout << "[SdpaCudnnPlugin] initialize called" << std::endl;
    return 0;
}

void SdpaCudnnPlugin::terminate() noexcept {
    std::cout << "[SdpaCudnnPlugin] terminate called" << std::endl;
}

size_t SdpaCudnnPlugin::getSerializationSize() const noexcept {
    return sizeof(bool);  // causal_mask_
}

void SdpaCudnnPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    std::memcpy(d, &causal_mask_, sizeof(bool));
}

void SdpaCudnnPlugin::destroy() noexcept {
    delete this;
}

void SdpaCudnnPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
    plugin_namespace_ = pluginNamespace;
}

const char* SdpaCudnnPlugin::getPluginNamespace() const noexcept {
    return plugin_namespace_.c_str();
}

// ============================================================================
// SdpaCudnnPluginCreator Implementation
// ============================================================================

SdpaCudnnPluginCreator::SdpaCudnnPluginCreator()
    : plugin_namespace_("")
{
    plugin_attributes_.emplace_back(PluginField("causal_mask", nullptr, PluginFieldType::kINT32, 1));
    field_collection_.nbFields = plugin_attributes_.size();
    field_collection_.fields = plugin_attributes_.data();
}

const char* SdpaCudnnPluginCreator::getPluginName() const noexcept {
    return SDPA_PLUGIN_NAME;
}

const char* SdpaCudnnPluginCreator::getPluginVersion() const noexcept {
    return SDPA_PLUGIN_VERSION;
}

const PluginFieldCollection* SdpaCudnnPluginCreator::getFieldNames() noexcept {
    return &field_collection_;
}

IPluginV2* SdpaCudnnPluginCreator::createPlugin(
    const char* name,
    const PluginFieldCollection* fc) noexcept 
{
    try {
        bool causal_mask = true;
        
        for (int32_t i = 0; i < fc->nbFields; ++i) {
            const char* attrName = fc->fields[i].name;
            if (!strcmp(attrName, "causal_mask")) {
                causal_mask = *static_cast<const int32_t*>(fc->fields[i].data) != 0;
            }
        }
        
        auto* plugin = new SdpaCudnnPlugin(name, causal_mask);
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
        
    } catch (const std::exception& e) {
        std::cerr << "[SdpaCudnnPluginCreator] createPlugin failed: " << e.what() << std::endl;
        return nullptr;
    }
}

IPluginV2* SdpaCudnnPluginCreator::deserializePlugin(
    const char* name,
    const void* serialData,
    size_t serialLength) noexcept 
{
    try {
        const char* d = static_cast<const char*>(serialData);
        bool causal_mask;
        std::memcpy(&causal_mask, d, sizeof(bool));
        
        auto* plugin = new SdpaCudnnPlugin(name, causal_mask);
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
        
    } catch (const std::exception& e) {
        std::cerr << "[SdpaCudnnPluginCreator] deserializePlugin failed: " << e.what() << std::endl;
        return nullptr;
    }
}

void SdpaCudnnPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept {
    plugin_namespace_ = pluginNamespace;
}

const char* SdpaCudnnPluginCreator::getPluginNamespace() const noexcept {
    return plugin_namespace_.c_str();
}

} // namespace plugin
} // namespace nvinfer1
