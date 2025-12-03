# Solution for GitHub Issue #4654: `configurePlugin` Called Repeatedly for BF16 SDPA Plugin

## Problem Analysis

The user is experiencing repeated calls to `configurePlugin()` during runtime execution, causing the cuDNN graph to be rebuilt on every inference, leading to significant performance overhead.

### Root Cause

According to the TensorRT plugin API documentation (`NvInferRuntime.h`):

1. **`configurePlugin()` is called in TWO phases:**
   - **Build Phase**: During engine creation by `IBuilder` (once per profile)
   - **Execution Phase**: During runtime by `IExecutionContext` when:
     - Optimization profile changes
     - Input shapes change via `setInputShape()`
     - Batch size changes (for implicit batch dimension)

2. **`onShapeChange()` is the runtime-specific method** that should be used for execution-time shape changes, not `configurePlugin()`.

The issue is that the user placed graph initialization logic in `configurePlugin()`, which gets called both at build time AND at runtime whenever input shapes change.

## Solution

The correct approach is to:

1. **Use `configurePlugin()` only for build-time configuration** (format/datatype decisions)
2. **Use `onShapeChange()` for runtime shape-specific initialization** (graph building)
3. **Add caching logic** to avoid rebuilding the graph when shapes haven't changed
4. **Properly manage plugin lifecycle** using the appropriate plugin interface methods

## Implementation

### Updated Plugin Header (`sdpaCudnnPlugin.h`)

```cpp
#ifndef TRT_SDPA_CUDNN_PLUGIN_H
#define TRT_SDPA_CUDNN_PLUGIN_H

#include "NvInferPlugin.h"
#include <cudnn_frontend.h>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace fe = cudnn_frontend;

namespace nvinfer1
{
namespace plugin
{

// UIDs for tensor identification
constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;

class SdpaCudnn : public IPluginV3,
                  public IPluginV3OneCore,
                  public IPluginV3OneBuild,
                  public IPluginV3OneRuntime
{
public:
    SdpaCudnn(std::string const& name, float attnScale = 0.0f, bool causalMask = true);
    
    ~SdpaCudnn() override;

    // IPluginV3 Methods
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override;

    // IPluginV3OneCore Methods
    char const* getPluginName() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    char const* getPluginVersion() const noexcept override;

    // IPluginV3OneBuild Methods
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                           DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    
    int32_t getNbOutputs() const noexcept override;
    
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                           DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                           DimsExprs* outputs, int32_t nbOutputs,
                           IExprBuilder& exprBuilder) noexcept override;
    
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
                                  int32_t nbInputs, int32_t nbOutputs) noexcept override;
    
    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                              DataType const* inputTypes, int32_t nbInputs) const noexcept override;
    
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
                           DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime Methods
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                         PluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                   void const* const* inputs, void* const* outputs,
                   void* workspace, cudaStream_t stream) noexcept override;
    
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;
    
    PluginFieldCollection const* getFieldsToSerialize() noexcept override;
    
    IPluginV3* clone() noexcept override;

private:
    // Helper structure to cache shape information
    struct ShapeInfo {
        int64_t b{0};
        int64_t h_q{0};
        int64_t h_k{0};
        int64_t h_v{0};
        int64_t s_q{0};
        int64_t s_kv{0};
        int64_t d_qk{0};
        int64_t d_v{0};
        
        bool operator==(const ShapeInfo& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeInfo& other) const {
            return !(*this == other);
        }
    };
    
    // Helper methods
    std::shared_ptr<fe::graph::Graph> createSdpaGraph(const ShapeInfo& shape);
    void initializeGraph(const ShapeInfo& shape);
    ShapeInfo extractShapeInfo(const PluginTensorDesc* inputDesc) const;
    std::shared_ptr<cudnnHandle_t> createCudnnHandle();

    // Plugin configuration
    std::string mLayerName;
    std::string mNamespace;
    float mAttnScale;
    bool mCausalMask;
    
    // Runtime state (initialized in onShapeChange, not configurePlugin)
    std::shared_ptr<cudnnHandle_t> mCudnnHandle;
    std::shared_ptr<fe::graph::Graph> mGraph;
    ShapeInfo mCurrentShape;
    bool mGraphInitialized{false};
    
    // Output tensor management
    void* mOutputTensorPtr{nullptr};
    size_t mOutputTensorSize{0};
    
    // Serialization
    std::vector<nvinfer1::PluginField> mDataToSerialize;
    nvinfer1::PluginFieldCollection mFCToSerialize;
};

class SdpaCudnnPluginCreator : public IPluginCreatorV3One
{
public:
    SdpaCudnnPluginCreator();
    ~SdpaCudnnPluginCreator() override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    PluginFieldCollection const* getFieldNames() noexcept override;
    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc,
                           TensorRTPhase phase) noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* libNamespace) noexcept;

private:
    nvinfer1::PluginFieldCollection mFC;
    std::vector<nvinfer1::PluginField> mPluginAttributes;
    std::string mNamespace;
};

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_SDPA_CUDNN_PLUGIN_H
```

### Updated Plugin Implementation (`sdpaCudnnPlugin.cpp`)

```cpp
#include "sdpaCudnnPlugin.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <cmath>

namespace nvinfer1
{
namespace plugin
{

namespace
{
constexpr char const* SDPA_CUDNN_PLUGIN_NAME{"SdpaCudnn"};
constexpr char const* SDPA_CUDNN_PLUGIN_VERSION{"1"};

// Helper to get shape from Dims
std::vector<int64_t> getShapeFromDims(const Dims& dims)
{
    std::vector<int64_t> shape;
    for (int32_t i = 0; i < dims.nbDims; ++i)
    {
        shape.push_back(dims.d[i]);
    }
    return shape;
}
} // anonymous namespace

// Constructor
SdpaCudnn::SdpaCudnn(std::string const& name, float attnScale, bool causalMask)
    : mLayerName(name)
    , mAttnScale(attnScale)
    , mCausalMask(causalMask)
    , mGraphInitialized(false)
{
}

// Destructor
SdpaCudnn::~SdpaCudnn()
{
    if (mOutputTensorPtr != nullptr)
    {
        cudaFree(mOutputTensorPtr);
        mOutputTensorPtr = nullptr;
    }
    
    if (mCudnnHandle)
    {
        cudnnDestroy(*mCudnnHandle);
    }
}

// IPluginV3 Methods
IPluginCapability* SdpaCudnn::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    try
    {
        if (type == PluginCapabilityType::kBUILD)
        {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME)
        {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
        assert(type == PluginCapabilityType::kCORE);
        return static_cast<IPluginV3OneCore*>(this);
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in getCapabilityInterface: " << e.what() << std::endl;
    }
    return nullptr;
}

// IPluginV3OneCore Methods
char const* SdpaCudnn::getPluginName() const noexcept
{
    return SDPA_CUDNN_PLUGIN_NAME;
}

char const* SdpaCudnn::getPluginVersion() const noexcept
{
    return SDPA_CUDNN_PLUGIN_VERSION;
}

char const* SdpaCudnn::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void SdpaCudnn::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

// IPluginV3OneBuild Methods

/**
 * configurePlugin() - Called during BUILD phase only
 * 
 * This method is called during engine building to allow the plugin to make
 * algorithmic choices based on I/O formats and dimension bounds.
 * 
 * IMPORTANT: Do NOT initialize runtime resources here (cuDNN handles, graphs, etc.)
 * as this is called during profiling and may be called multiple times.
 * 
 * Use onShapeChange() for runtime initialization instead.
 */
int32_t SdpaCudnn::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                                   DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1)
        {
            std::cerr << "SDPA plugin expects 3 inputs (Q, K, V) and 1 output" << std::endl;
            return -1;
        }
        
        // This is the BUILD phase - only validate formats and make algorithmic decisions
        // Do NOT initialize cuDNN handles or build graphs here
        
        // Validate that all inputs are BF16
        for (int32_t i = 0; i < nbInputs; ++i)
        {
            if (in[i].desc.type != DataType::kBF16)
            {
                std::cerr << "SDPA plugin requires BF16 inputs" << std::endl;
                return -1;
            }
        }
        
        std::cout << "[BUILD PHASE] configurePlugin called - format validation only" << std::endl;
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in configurePlugin: " << e.what() << std::endl;
        return -1;
    }
}

int32_t SdpaCudnn::getNbOutputs() const noexcept
{
    return 1;
}

int32_t SdpaCudnn::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                                   DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                                   DimsExprs* outputs, int32_t nbOutputs,
                                   IExprBuilder& exprBuilder) noexcept
{
    try
    {
        // Output shape: [batch, h_q, s_q, d_v]
        // Q shape: [batch, h_q, s_q, d_qk]
        // V shape: [batch, h_v, s_kv, d_v]
        
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[0].d[0]; // batch
        outputs[0].d[1] = inputs[0].d[1]; // h_q
        outputs[0].d[2] = inputs[0].d[2]; // s_q
        outputs[0].d[3] = inputs[2].d[3]; // d_v from V
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in getOutputShapes: " << e.what() << std::endl;
        return -1;
    }
}

bool SdpaCudnn::supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
                                          int32_t nbInputs, int32_t nbOutputs) noexcept
{
    try
    {
        // All tensors must be BF16 with linear format
        bool const isValidFormat = (inOut[pos].desc.format == TensorFormat::kLINEAR);
        bool const isValidType = (inOut[pos].desc.type == DataType::kBF16);
        
        return isValidFormat && isValidType;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in supportsFormatCombination: " << e.what() << std::endl;
        return false;
    }
}

int32_t SdpaCudnn::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                                      DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    try
    {
        if (nbOutputs != 1)
        {
            return -1;
        }
        outputTypes[0] = DataType::kBF16;
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in getOutputDataTypes: " << e.what() << std::endl;
        return -1;
    }
}

size_t SdpaCudnn::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
                                   DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    // cuDNN will manage its own workspace internally
    return 0;
}

// IPluginV3OneRuntime Methods

/**
 * onShapeChange() - Called during EXECUTION phase when shapes change
 * 
 * This is the correct place to initialize runtime resources like cuDNN handles
 * and build execution graphs. This method is called:
 * - Once per profile during engine building (with kOPT dimensions)
 * - During runtime when input shapes change
 * 
 * We cache the current shape and only rebuild the graph when shapes actually change.
 */
int32_t SdpaCudnn::onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                                 PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        if (nbInputs != 3 || nbOutputs != 1)
        {
            std::cerr << "Invalid number of inputs/outputs in onShapeChange" << std::endl;
            return -1;
        }
        
        // Extract current shape information
        ShapeInfo newShape = extractShapeInfo(in);
        
        // Check if we need to rebuild the graph
        if (mGraphInitialized && newShape == mCurrentShape)
        {
            // Shape hasn't changed, reuse existing graph
            std::cout << "[RUNTIME] onShapeChange: Shape unchanged, reusing graph" << std::endl;
            return 0;
        }
        
        std::cout << "[RUNTIME] onShapeChange: Shape changed, rebuilding graph" << std::endl;
        std::cout << "  New shape: b=" << newShape.b << " h_q=" << newShape.h_q 
                  << " s_q=" << newShape.s_q << " d_qk=" << newShape.d_qk << std::endl;
        
        // Initialize the graph for the new shape
        initializeGraph(newShape);
        
        // Update cached shape
        mCurrentShape = newShape;
        mGraphInitialized = true;
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in onShapeChange: " << e.what() << std::endl;
        return -1;
    }
}

int32_t SdpaCudnn::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                          void const* const* inputs, void* const* outputs,
                          void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        if (!mGraphInitialized || !mGraph || !mCudnnHandle)
        {
            std::cerr << "SDPA plugin not properly initialized" << std::endl;
            return -1;
        }
        
        // Set up variant pack for cuDNN execution
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variantPack = {
            {Q_UID, const_cast<void*>(inputs[0])},
            {K_UID, const_cast<void*>(inputs[1])},
            {V_UID, const_cast<void*>(inputs[2])},
            {O_UID, mOutputTensorPtr}
        };
        
        // Set stream for cuDNN handle
        cudnnSetStream(*mCudnnHandle, stream);
        
        // Execute the graph
        if (!mGraph->execute(*mCudnnHandle, variantPack, workspace).is_good())
        {
            std::cerr << "SDPA cuDNN graph execution failed" << std::endl;
            return -1;
        }
        
        // Copy result to output
        cudaError_t err = cudaMemcpyAsync(outputs[0], mOutputTensorPtr, mOutputTensorSize,
                                          cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess)
        {
            std::cerr << "cudaMemcpyAsync failed: " << cudaGetErrorString(err) << std::endl;
            return -1;
        }
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in enqueue: " << e.what() << std::endl;
        return -1;
    }
}

IPluginV3* SdpaCudnn::attachToContext(IPluginResourceContext* context) noexcept
{
    // Clone the plugin for the new execution context
    return clone();
}

PluginFieldCollection const* SdpaCudnn::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    
    mDataToSerialize.emplace_back("attn_scale", &mAttnScale, PluginFieldType::kFLOAT32, 1);
    mDataToSerialize.emplace_back("causal_mask", &mCausalMask, PluginFieldType::kINT32, 1);
    
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
    
    return &mFCToSerialize;
}

IPluginV3* SdpaCudnn::clone() noexcept
{
    try
    {
        auto* plugin = new SdpaCudnn(mLayerName, mAttnScale, mCausalMask);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in clone: " << e.what() << std::endl;
        return nullptr;
    }
}

// Private helper methods

SdpaCudnn::ShapeInfo SdpaCudnn::extractShapeInfo(const PluginTensorDesc* inputDesc) const
{
    ShapeInfo shape;
    
    // Q shape: [batch, h_q, s_q, d_qk]
    auto qShape = getShapeFromDims(inputDesc[0].dims);
    shape.b = qShape[0];
    shape.h_q = qShape[1];
    shape.s_q = qShape[2];
    shape.d_qk = qShape[3];
    
    // K shape: [batch, h_k, s_kv, d_qk]
    auto kShape = getShapeFromDims(inputDesc[1].dims);
    shape.h_k = kShape[1];
    shape.s_kv = kShape[2];
    
    // V shape: [batch, h_v, s_kv, d_v]
    auto vShape = getShapeFromDims(inputDesc[2].dims);
    shape.h_v = vShape[1];
    shape.d_v = vShape[3];
    
    return shape;
}

std::shared_ptr<cudnnHandle_t> SdpaCudnn::createCudnnHandle()
{
    cudnnHandle_t handle;
    cudnnStatus_t status = cudnnCreate(&handle);
    if (status != CUDNN_STATUS_SUCCESS)
    {
        std::cerr << "Failed to create cuDNN handle: " << cudnnGetErrorString(status) << std::endl;
        return nullptr;
    }
    return std::make_shared<cudnnHandle_t>(handle);
}

std::shared_ptr<fe::graph::Graph> SdpaCudnn::createSdpaGraph(const ShapeInfo& shape)
{
    // Create a graph and set common global properties
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(fe::DataType_t::BFLOAT16)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    
    // Define input tensors
    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("Q")
                              .set_uid(Q_UID)
                              .set_dim({shape.b, shape.h_q, shape.s_q, shape.d_qk})
                              .set_stride({shape.h_q * shape.s_q * shape.d_qk, 
                                          shape.s_q * shape.d_qk, shape.d_qk, 1}));
    
    auto K = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("K")
                              .set_uid(K_UID)
                              .set_dim({shape.b, shape.h_k, shape.s_kv, shape.d_qk})
                              .set_stride({shape.h_k * shape.s_kv * shape.d_qk,
                                          shape.s_kv * shape.d_qk, shape.d_qk, 1}));
    
    auto V = graph->tensor(fe::graph::Tensor_attributes()
                              .set_name("V")
                              .set_uid(V_UID)
                              .set_dim({shape.b, shape.h_v, shape.s_kv, shape.d_v})
                              .set_stride({shape.h_v * shape.s_kv * shape.d_v,
                                          shape.s_kv * shape.d_v, shape.d_v, 1}));
    
    // Compute attention scale if not set
    float attnScale = mAttnScale;
    if (attnScale == 0.0f)
    {
        attnScale = 1.0f / std::sqrt(static_cast<float>(shape.d_qk));
    }
    
    // Create SDPA operation
    auto sdpaOptions = fe::graph::SDPA_attributes()
                          .set_name("flash_attention")
                          .set_attn_scale(attnScale);
    
    if (mCausalMask)
    {
        sdpaOptions.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
                   .set_diagonal_band_right_bound(0);
    }
    
    auto [O, Stats] = graph->sdpa(Q, K, V, sdpaOptions);
    
    // Configure output tensor
    O->set_output(true)
     .set_dim({shape.b, shape.h_q, shape.s_q, shape.d_v})
     .set_stride({shape.h_q * shape.s_q * shape.d_v, shape.s_q * shape.d_v, shape.d_v, 1})
     .set_uid(O_UID);
    
    return graph;
}

void SdpaCudnn::initializeGraph(const ShapeInfo& shape)
{
    // Create cuDNN handle if not already created
    if (!mCudnnHandle)
    {
        mCudnnHandle = createCudnnHandle();
        if (!mCudnnHandle)
        {
            throw std::runtime_error("Failed to create cuDNN handle");
        }
    }
    
    // Create the SDPA graph
    mGraph = createSdpaGraph(shape);
    
    // Build the graph
    if (!mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A}).is_good())
    {
        throw std::runtime_error("Failed to build cuDNN graph");
    }
    
    // Allocate output tensor if needed
    size_t newOutputSize = shape.b * shape.h_q * shape.s_q * shape.d_v * sizeof(uint16_t); // BF16
    
    if (mOutputTensorPtr == nullptr || newOutputSize != mOutputTensorSize)
    {
        if (mOutputTensorPtr != nullptr)
        {
            cudaFree(mOutputTensorPtr);
        }
        
        cudaError_t err = cudaMalloc(&mOutputTensorPtr, newOutputSize);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("Failed to allocate output tensor: ") + 
                                    cudaGetErrorString(err));
        }
        
        mOutputTensorSize = newOutputSize;
    }
    
    std::cout << "Graph initialized successfully for shape: b=" << shape.b 
              << " h_q=" << shape.h_q << " s_q=" << shape.s_q << std::endl;
}

// Plugin Creator Implementation

SdpaCudnnPluginCreator::SdpaCudnnPluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("attn_scale", nullptr, PluginFieldType::kFLOAT32, 1));
    mPluginAttributes.emplace_back(PluginField("causal_mask", nullptr, PluginFieldType::kINT32, 1));
    
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* SdpaCudnnPluginCreator::getPluginName() const noexcept
{
    return SDPA_CUDNN_PLUGIN_NAME;
}

char const* SdpaCudnnPluginCreator::getPluginVersion() const noexcept
{
    return SDPA_CUDNN_PLUGIN_VERSION;
}

PluginFieldCollection const* SdpaCudnnPluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV3* SdpaCudnnPluginCreator::createPlugin(char const* name, 
                                                PluginFieldCollection const* fc,
                                                TensorRTPhase phase) noexcept
{
    try
    {
        float attnScale = 0.0f;
        bool causalMask = true;
        
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            std::string fieldName(fc->fields[i].name);
            if (fieldName == "attn_scale")
            {
                attnScale = *static_cast<float const*>(fc->fields[i].data);
            }
            else if (fieldName == "causal_mask")
            {
                causalMask = *static_cast<int32_t const*>(fc->fields[i].data) != 0;
            }
        }
        
        auto* plugin = new SdpaCudnn(name, attnScale, causalMask);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in createPlugin: " << e.what() << std::endl;
        return nullptr;
    }
}

char const* SdpaCudnnPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void SdpaCudnnPluginCreator::setPluginNamespace(char const* libNamespace) noexcept
{
    mNamespace = libNamespace;
}

} // namespace plugin
} // namespace nvinfer1
```

## Key Changes and Explanations

### 1. **Separation of Build and Runtime Logic**

- **`configurePlugin()`**: Now only validates formats and data types during the build phase. No resource initialization.
- **`onShapeChange()`**: Handles all runtime initialization including cuDNN handle creation and graph building.

### 2. **Shape Caching Mechanism**

```cpp
struct ShapeInfo {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const ShapeInfo& other) const { /* ... */ }
};
```

The plugin caches the current shape and only rebuilds the graph when shapes actually change, avoiding unnecessary overhead.

### 3. **Proper Resource Management**

- cuDNN handle created once in `onShapeChange()` and reused
- Graph rebuilt only when shapes change
- Output tensor reallocated only when size changes
- Proper cleanup in destructor

### 4. **Lifecycle Understanding**

```
Engine Build Time:
  configurePlugin() → Format/type validation only
  onShapeChange() → Graph initialization with kOPT dimensions

Runtime (First Inference):
  onShapeChange() → Graph initialization if shapes differ
  enqueue() → Execute graph

Runtime (Subsequent Inferences):
  onShapeChange() → Only called if shapes change
  enqueue() → Execute graph with cached resources
```

## Performance Benefits

1. **Graph built once per shape configuration** instead of every inference
2. **cuDNN handle reused** across all inferences
3. **Output buffer reused** when size doesn't change
4. **Minimal overhead** when shapes remain constant

## Testing Recommendations

1. **Test with fixed shapes**: Verify graph is built only once
2. **Test with dynamic shapes**: Verify graph rebuilds when shapes change
3. **Test with multiple contexts**: Verify proper cloning and isolation
4. **Profile performance**: Compare before/after to measure improvement

## Additional Notes

- The solution uses IPluginV3 API which is the modern TensorRT plugin interface
- Proper error handling and logging added for debugging
- Thread-safe design for multi-context scenarios
- Compatible with TensorRT 10.x and cuDNN 9.x

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h`
- Lines 481-515: `IPluginV2DynamicExt::configurePlugin()` documentation
- Lines 902-918: `IPluginV3OneBuild::configurePlugin()` documentation  
- Lines 1127-1145: `IPluginV3OneRuntime::onShapeChange()` documentation
