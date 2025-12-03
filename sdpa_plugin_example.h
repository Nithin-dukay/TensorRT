/*
 * Example SDPA Plugin Header - Solution for Issue #4654
 * Demonstrates how to prevent repeated graph initialization
 */

#ifndef SDPA_CUDNN_PLUGIN_H
#define SDPA_CUDNN_PLUGIN_H

#include "NvInferPlugin.h"
#include <cuda_runtime.h>
#include <cudnn.h>
#include <memory>
#include <unordered_map>
#include <vector>

// Forward declarations for cudnn_frontend
namespace cudnn_frontend {
namespace graph {
class Graph;
}
}

namespace nvinfer1 {
namespace plugin {

// UIDs for tensor identification in CUDNN graph
constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;

// Input/Output positions
struct INOUT_POS {
    static constexpr int32_t q = 0;
    static constexpr int32_t k = 1;
    static constexpr int32_t v = 2;
    static constexpr int32_t output = 0;
};

/**
 * @brief SDPA Plugin using CUDNN Frontend with optimized initialization
 * 
 * This plugin demonstrates the solution to Issue #4654 by:
 * 1. Tracking initialization state to avoid repeated graph builds
 * 2. Caching shape configuration to detect actual changes
 * 3. Rebuilding graph only when necessary
 */
class SdpaCudnnPlugin : public IPluginV2DynamicExt {
public:
    /**
     * @brief Constructor for SDPA plugin
     * @param name Plugin instance name
     * @param causal_mask Whether to apply causal masking
     */
    SdpaCudnnPlugin(const std::string& name, bool causal_mask = true);
    
    /**
     * @brief Destructor - cleans up CUDA resources
     */
    ~SdpaCudnnPlugin() override;

    // IPluginV2DynamicExt methods
    IPluginV2DynamicExt* clone() const noexcept override;
    
    DimsExprs getOutputDimensions(int32_t outputIndex, 
                                  const DimsExprs* inputs, 
                                  int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    
    bool supportsFormatCombination(int32_t pos, 
                                   const PluginTensorDesc* inOut, 
                                   int32_t nbInputs,
                                   int32_t nbOutputs) noexcept override;
    
    /**
     * @brief Configure the plugin - OPTIMIZED to avoid repeated initialization
     * 
     * This method is called multiple times during both build and execution phases.
     * The implementation uses a flag and shape caching to ensure the expensive
     * graph building happens only once (or when shapes actually change).
     */
    void configurePlugin(const DynamicPluginTensorDesc* in, 
                        int32_t nbInputs,
                        const DynamicPluginTensorDesc* out, 
                        int32_t nbOutputs) noexcept override;
    
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, 
                           int32_t nbInputs,
                           const PluginTensorDesc* outputs, 
                           int32_t nbOutputs) const noexcept override;
    
    int32_t enqueue(const PluginTensorDesc* inputDesc, 
                   const PluginTensorDesc* outputDesc,
                   const void* const* inputs, 
                   void* const* outputs, 
                   void* workspace,
                   cudaStream_t stream) noexcept override;

    // IPluginV2Ext methods
    DataType getOutputDataType(int32_t index, 
                              const DataType* inputTypes, 
                              int32_t nbInputs) const noexcept override;

    // IPluginV2 methods
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    int32_t getNbOutputs() const noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void destroy() noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    /**
     * @brief Shape configuration structure for caching
     * 
     * Stores all shape parameters to detect when actual shape changes occur
     */
    struct ShapeConfig {
        int64_t b;      // batch size
        int64_t h_q;    // query heads
        int64_t h_k;    // key heads
        int64_t h_v;    // value heads
        int64_t s_q;    // query sequence length
        int64_t s_kv;   // key/value sequence length
        int64_t d_qk;   // query/key hidden dimension
        int64_t d_v;    // value hidden dimension
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
    };

    /**
     * @brief Initialize the CUDNN graph - called only when necessary
     * 
     * This method contains the expensive graph building logic and is called:
     * - On first configuration
     * - When shape configuration changes
     * 
     * @param config The shape configuration to build the graph for
     */
    void initializeGraph(const ShapeConfig& config);
    
    /**
     * @brief Create the SDPA forward graph
     * 
     * @return Shared pointer to the created graph
     */
    std::shared_ptr<cudnn_frontend::graph::Graph> createSdpaForwardGraph(
        const ShapeConfig& config, float attn_scale);
    
    /**
     * @brief Helper to extract shape from Dims
     */
    std::vector<int64_t> getShapeFromDims(const Dims& dims) const;

    // Plugin configuration
    std::string plugin_name_;
    std::string plugin_namespace_;
    bool causal_mask_;
    
    // CUDNN resources
    std::shared_ptr<cudnnHandle_t> cudnn_handle_;
    std::shared_ptr<cudnn_frontend::graph::Graph> graph_;
    
    // Output tensor management
    void* output_tensor_ptr_;
    size_t output_tensor_size_;
    
    // Initialization tracking - KEY TO SOLUTION
    bool is_graph_initialized_;
    ShapeConfig current_shape_config_;
};

/**
 * @brief Plugin creator for SDPA plugin
 */
class SdpaCudnnPluginCreator : public IPluginCreator {
public:
    SdpaCudnnPluginCreator();
    ~SdpaCudnnPluginCreator() override = default;

    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const PluginFieldCollection* getFieldNames() noexcept override;
    
    IPluginV2* createPlugin(const char* name, 
                           const PluginFieldCollection* fc) noexcept override;
    
    IPluginV2* deserializePlugin(const char* name, 
                                const void* serialData, 
                                size_t serialLength) noexcept override;
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    PluginFieldCollection field_collection_;
    std::vector<PluginField> plugin_attributes_;
    std::string plugin_namespace_;
};

} // namespace plugin
} // namespace nvinfer1

#endif // SDPA_CUDNN_PLUGIN_H
