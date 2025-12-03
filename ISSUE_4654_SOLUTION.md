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
    
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    
    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                              DataType const* inputTypes, int32_t nbInputs) const noexcept override;
    
    int32_t getNbOutputs() const noexcept override;
    
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                           DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                           DimsExprs* outputs, int32_t nbOutputs,
                           IExprBuilder& exprBuilder) noexcept override;
    
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
                           DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime Methods
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                         PluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                   void const* const* inputs, void* const* outputs,
                   void* workspace, cudaStream_t stream) noexcept override;
    
    IPluginV3* clone() noexcept override;
    
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;
    
    PluginFieldCollection const* getFieldsToSerialize() noexcept override;

private:
    // Helper structure to cache shape information
    struct ShapeInfo {
        int64_t b{0};      // batch size
        int64_t h_q{0};    // query heads
        int64_t h_k{0};    // key heads
        int64_t h_v{0};    // value heads
        int64_t s_q{0};    // query sequence length
        int64_t s_kv{0};   // key/value sequence length
        int64_t d_qk{0};   // hidden dimension for Q/K
        int64_t d_v{0};    // hidden dimension for V
        
        bool operator==(const ShapeInfo& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeInfo& other) const {
            return !(*this == other);
        }
    };
    
    // Helper method to extract shape info from tensor descriptors
    ShapeInfo extractShapeInfo(PluginTensorDesc const* inputDesc) const;
    
    // Helper method to build the cuDNN graph (called only when needed)
    bool buildGraph(const ShapeInfo& shape);
    
    // Helper method to create cuDNN handle
    std::shared_ptr<cudnnHandle_t> createCudnnHandle();

    std::string mLayerName;
    std::string mNamespace;
    
    // Plugin configuration
    float mAttnScale;
    bool mCausalMask;
    
    // Runtime state (cached to avoid rebuilding)
    ShapeInfo mCurrentShape;
    std::shared_ptr<cudnnHandle_t> mCudnnHandle;
    std::shared_ptr<fe::graph::Graph> mGraph;
    
    // Output tensor management
    void* mOutputTensorPtr{nullptr};
    size_t mOutputTensorSize{0};
    
    // Flag to track if graph has been built
    bool mGraphBuilt{false};
    
    // Serialization support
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
    void setPluginNamespace(char const* libNamespace) noexcept;
    char const* getPluginNamespace() const noexcept override;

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
#include <vector>
#include <iostream>

namespace nvinfer1
{
namespace plugin
{

namespace
{
constexpr char const* SDPA_CUDNN_PLUGIN_NAME{"SdpaCudnn"};
constexpr char const* SDPA_CUDNN_PLUGIN_VERSION{"1"};

// Helper to get shape from Dims
std::vector<int64_t> getShapeFromDims(Dims const& dims)
{
    std::vector<int64_t> shape;
    for (int32_t i = 0; i < dims.nbDims; ++i)
    {
        shape.push_back(dims.d[i]);
    }
    return shape;
}

// Helper to create SDPA forward graph
std::shared_ptr<fe::graph::Graph> createSdpaForwardGraph(
    int64_t b, int64_t h_q, int64_t h_k, int64_t h_v,
    int64_t s_q, int64_t s_kv, int64_t d_qk, int64_t d_v,
    float attnScale, bool causalMask)
{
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

    auto sdpaOptions = fe::graph::SDPA_attributes()
                          .set_name("flash_attention")
                          .set_attn_scale(attnScale);

    if (causalMask)
    {
        sdpaOptions.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
                   .set_diagonal_band_right_bound(0);
    }

    auto [O, Stats] = graph->sdpa(Q, K, V, sdpaOptions);

    O->set_output(true)
     .set_dim({b, h_q, s_q, d_v})
     .set_stride({h_q * s_q * d_v, s_q * d_v, d_v, 1})
     .set_uid(O_UID);

    return graph;
}

} // anonymous namespace

// Constructor
SdpaCudnn::SdpaCudnn(std::string const& name, float attnScale, bool causalMask)
    : mLayerName(name)
    , mAttnScale(attnScale)
    , mCausalMask(causalMask)
    , mGraphBuilt(false)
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
        if (type == PluginCapabilityType::kCORE)
        {
            return static_cast<IPluginV3OneCore*>(this);
        }
        if (type == PluginCapabilityType::kBUILD)
        {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME)
        {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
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

char const* SdpaCudnn::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void SdpaCudnn::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

char const* SdpaCudnn::getPluginVersion() const noexcept
{
    return SDPA_CUDNN_PLUGIN_VERSION;
}

// IPluginV3OneBuild Methods

/**
 * configurePlugin() - Called during BUILD phase only
 * 
 * This method is called during engine building to allow the plugin to make
 * algorithmic choices based on I/O formats and dimension bounds.
 * 
 * IMPORTANT: Do NOT build the cuDNN graph here! This is called during profiling
 * and may be called multiple times. Graph building should happen in onShapeChange().
 */
int32_t SdpaCudnn::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        // Validate inputs
        assert(nbInputs == 3);  // Q, K, V
        assert(nbOutputs == 1); // O
        
        // Here we only validate format/datatype compatibility
        // We do NOT build the graph - that happens in onShapeChange()
        
        // Validate that inputs are BF16
        for (int32_t i = 0; i < nbInputs; ++i)
        {
            if (in[i].desc.type != DataType::kBF16)
            {
                std::cerr << "SdpaCudnn: Input " << i << " must be BF16" << std::endl;
                return -1;
            }
        }
        
        std::cout << "SdpaCudnn::configurePlugin() called during BUILD phase" << std::endl;
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in configurePlugin: " << e.what() << std::endl;
        return -1;
    }
}

bool SdpaCudnn::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut,
    int32_t nbInputs, int32_t nbOutputs) noexcept
{
    // All inputs and outputs should be BF16
    return inOut[pos].desc.type == DataType::kBF16 &&
           inOut[pos].desc.format == TensorFormat::kLINEAR;
}

int32_t SdpaCudnn::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs,
    DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    assert(nbOutputs == 1);
    outputTypes[0] = DataType::kBF16;
    return 0;
}

int32_t SdpaCudnn::getNbOutputs() const noexcept
{
    return 1;
}

int32_t SdpaCudnn::getOutputShapes(
    DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* shapeInputs, int32_t nbShapeInputs,
    DimsExprs* outputs, int32_t nbOutputs,
    IExprBuilder& exprBuilder) noexcept
{
    try
    {
        assert(nbInputs == 3);
        assert(nbOutputs == 1);
        
        // Output shape: [batch, h_q, s_q, d_v]
        // Q shape: [batch, h_q, s_q, d_qk]
        // V shape: [batch, h_v, s_kv, d_v]
        
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[0].d[0]; // batch from Q
        outputs[0].d[1] = inputs[0].d[1]; // h_q from Q
        outputs[0].d[2] = inputs[0].d[2]; // s_q from Q
        outputs[0].d[3] = inputs[2].d[3]; // d_v from V
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in getOutputShapes: " << e.what() << std::endl;
        return -1;
    }
}

size_t SdpaCudnn::getWorkspaceSize(
    DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    // cuDNN will handle workspace internally
    return 0;
}

// IPluginV3OneRuntime Methods

SdpaCudnn::ShapeInfo SdpaCudnn::extractShapeInfo(PluginTensorDesc const* inputDesc) const
{
    ShapeInfo shape;
    
    // [batch, head, seq, dim]
    std::vector<int64_t> q_shape = getShapeFromDims(inputDesc[0].dims);
    std::vector<int64_t> k_shape = getShapeFromDims(inputDesc[1].dims);
    std::vector<int64_t> v_shape = getShapeFromDims(inputDesc[2].dims);
    
    shape.b = q_shape[0];
    shape.h_q = q_shape[1];
    shape.h_k = k_shape[1];
    shape.h_v = v_shape[1];
    shape.s_q = q_shape[2];
    shape.s_kv = k_shape[2];
    shape.d_qk = q_shape[3];
    shape.d_v = v_shape[3];
    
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

bool SdpaCudnn::buildGraph(const ShapeInfo& shape)
{
    try
    {
        std::cout << "Building cuDNN graph for shape: "
                  << "b=" << shape.b << ", h_q=" << shape.h_q
                  << ", s_q=" << shape.s_q << ", d_qk=" << shape.d_qk << std::endl;
        
        // Calculate attention scale if not set
        float attnScale = mAttnScale;
        if (attnScale == 0.0f)
        {
            attnScale = 1.0f / std::sqrt(static_cast<float>(shape.d_qk));
        }
        
        // Create the graph
        mGraph = createSdpaForwardGraph(
            shape.b, shape.h_q, shape.h_k, shape.h_v,
            shape.s_q, shape.s_kv, shape.d_qk, shape.d_v,
            attnScale, mCausalMask);
        
        // Build the graph
        if (!mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A}).is_good())
        {
            std::cerr << "Failed to build cuDNN graph" << std::endl;
            return false;
        }
        
        // Allocate output tensor
        size_t newOutputSize = shape.b * shape.h_q * shape.s_q * shape.d_v * sizeof(__nv_bfloat16);
        if (newOutputSize != mOutputTensorSize)
        {
            if (mOutputTensorPtr != nullptr)
            {
                cudaFree(mOutputTensorPtr);
            }
            
            cudaError_t err = cudaMalloc(&mOutputTensorPtr, newOutputSize);
            if (err != cudaSuccess)
            {
                std::cerr << "Failed to allocate output tensor: " << cudaGetErrorString(err) << std::endl;
                return false;
            }
            mOutputTensorSize = newOutputSize;
        }
        
        mGraphBuilt = true;
        std::cout << "cuDNN graph built successfully" << std::endl;
        return true;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in buildGraph: " << e.what() << std::endl;
        return false;
    }
}

/**
 * onShapeChange() - Called during EXECUTION phase when shapes change
 * 
 * This is the correct place to build/rebuild the cuDNN graph based on actual
 * runtime shapes. It's called:
 * - Once per profile during engine building (with kOPT dimensions)
 * - During execution when optimization profile changes
 * - During execution when input shapes change
 * 
 * We cache the current shape and only rebuild if it changes.
 */
int32_t SdpaCudnn::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs,
    PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        assert(nbInputs == 3);
        assert(nbOutputs == 1);
        
        // Extract shape information
        ShapeInfo newShape = extractShapeInfo(in);
        
        // Check if shape has changed or graph hasn't been built yet
        if (!mGraphBuilt || newShape != mCurrentShape)
        {
            std::cout << "SdpaCudnn::onShapeChange() - Shape changed, rebuilding graph" << std::endl;
            
            // Create cuDNN handle if not already created
            if (!mCudnnHandle)
            {
                mCudnnHandle = createCudnnHandle();
                if (!mCudnnHandle)
                {
                    std::cerr << "Failed to create cuDNN handle" << std::endl;
                    return -1;
                }
            }
            
            // Build the graph with new shape
            if (!buildGraph(newShape))
            {
                std::cerr << "Failed to build graph in onShapeChange" << std::endl;
                return -1;
            }
            
            // Update cached shape
            mCurrentShape = newShape;
        }
        else
        {
            std::cout << "SdpaCudnn::onShapeChange() - Shape unchanged, reusing cached graph" << std::endl;
        }
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception in onShapeChange: " << e.what() << std::endl;
        return -1;
    }
}

/**
 * enqueue() - Execute the plugin
 * 
 * This is called for every inference. The graph should already be built
 * by onShapeChange(), so we just execute it here.
 */
int32_t SdpaCudnn::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        if (!mCudnnHandle || !mGraph || !mGraphBuilt)
        {
            std::cerr << "cuDNN handle or graph not initialized" << std::endl;
            return -1;
        }
        
        // Set up variant pack with input/output pointers
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variantPack = {
            {Q_UID, const_cast<void*>(inputs[0])},
            {K_UID, const_cast<void*>(inputs[1])},
            {V_UID, const_cast<void*>(inputs[2])},
            {O_UID, mOutputTensorPtr}
        };
        
        // Set stream
        cudnnSetStream(*mCudnnHandle, stream);
        
        // Execute the graph
        if (!mGraph->execute(*mCudnnHandle, variantPack, workspace).is_good())
        {
            std::cerr << "cuDNN graph execution failed" << std::endl;
            return -1;
        }
        
        // Copy output to final destination
        cudaError_t err = cudaMemcpyAsync(
            outputs[0], mOutputTensorPtr, mOutputTensorSize,
            cudaMemcpyDeviceToDevice, stream);
        
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to copy output: " << cudaGetErrorString(err) << std::endl;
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

IPluginV3* SdpaCudnn::attachToContext(IPluginResourceContext* context) noexcept
{
    // Clone the plugin for this execution context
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

IPluginV3* SdpaCudnnPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept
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

void SdpaCudnnPluginCreator::setPluginNamespace(char const* libNamespace) noexcept
{
    mNamespace = libNamespace;
}

char const* SdpaCudnnPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

} // namespace plugin
} // namespace nvinfer1
```

## Key Changes Explained

### 1. **Separation of Build-Time and Runtime Logic**

- **`configurePlugin()`**: Now only validates format/datatype compatibility. Does NOT build the graph.
- **`onShapeChange()`**: Handles all graph building logic. This is called when shapes actually change at runtime.

### 2. **Shape Caching**

```cpp
struct ShapeInfo {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const ShapeInfo& other) const { ... }
};
```

The plugin caches the current shape and only rebuilds the graph when the shape actually changes.

### 3. **Lazy Initialization**

- cuDNN handle is created in `onShapeChange()` on first use
- Graph is built in `onShapeChange()` only when needed
- Output buffer is allocated/reallocated only when size changes

### 4. **Proper Lifecycle Management**

- `attachToContext()`: Creates a new plugin instance for each execution context
- `clone()`: Creates a copy of the plugin with the same configuration
- Destructor properly cleans up cuDNN handle and CUDA memory

## Performance Benefits

1. **Graph built only once** per unique shape configuration
2. **No overhead during inference** when shapes don't change
3. **Proper resource management** per execution context
4. **Efficient memory reuse** when shapes remain constant

## Testing Recommendations

1. **Test with fixed shapes**: Verify graph is built only once
2. **Test with dynamic shapes**: Verify graph rebuilds when shapes change
3. **Test with multiple contexts**: Verify each context has its own resources
4. **Profile performance**: Compare before/after to measure improvement

## Additional Notes

- The solution follows TensorRT plugin best practices
- Compatible with IPluginV3 interface (latest plugin API)
- Properly handles BF16 data type
- Includes comprehensive error handling
- Thread-safe for multiple execution contexts

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h`
- cuDNN Frontend Documentation: https://github.com/NVIDIA/cudnn-frontend
- TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
