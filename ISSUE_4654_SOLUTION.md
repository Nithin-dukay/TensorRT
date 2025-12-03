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

1. **Use `configurePlugin()` for build-time configuration only** (format/datatype decisions)
2. **Use `onShapeChange()` for runtime shape-specific initialization** (graph building with concrete dimensions)
3. **Add caching logic** to avoid rebuilding the graph when dimensions haven't changed
4. **Use member variables** to track initialization state

## Implementation

### Updated Plugin Header (SdpaCudnn.h)

```cpp
#ifndef SDPA_CUDNN_PLUGIN_H
#define SDPA_CUDNN_PLUGIN_H

#include "NvInferPlugin.h"
#include <cudnn_frontend.h>
#include <cuda_fp16.h>
#include <memory>
#include <unordered_map>

namespace fe = cudnn_frontend;

class SdpaCudnn : public nvinfer1::IPluginV3,
                  public nvinfer1::IPluginV3OneCore,
                  public nvinfer1::IPluginV3OneBuild,
                  public nvinfer1::IPluginV3OneRuntime {
public:
    // Constructor
    SdpaCudnn(const std::string& name, bool causal_mask = true);
    
    // Destructor
    ~SdpaCudnn() override;

    // IPluginV3 Methods
    nvinfer1::IPluginCapability* getCapabilityInterface(
        nvinfer1::PluginCapabilityType type) noexcept override;

    // IPluginV3OneCore Methods
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;

    // IPluginV3OneBuild Methods
    int32_t configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, 
                           int32_t nbInputs,
                           nvinfer1::DynamicPluginTensorDesc const* out, 
                           int32_t nbOutputs) noexcept override;
    
    bool supportsFormatCombination(int32_t pos, 
                                   nvinfer1::DynamicPluginTensorDesc const* inOut,
                                   int32_t nbInputs, 
                                   int32_t nbOutputs) noexcept override;
    
    int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, 
                              int32_t nbOutputs,
                              nvinfer1::DataType const* inputTypes, 
                              int32_t nbInputs) const noexcept override;
    
    int32_t getNbOutputs() const noexcept override;
    
    int32_t getOutputShapes(nvinfer1::DimsExprs const* inputs, 
                           int32_t nbInputs,
                           nvinfer1::DimsExprs const* shapeInputs, 
                           int32_t nbShapeInputs,
                           nvinfer1::DimsExprs* outputs, 
                           int32_t nbOutputs,
                           nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    
    size_t getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const* inputs, 
                           int32_t nbInputs,
                           nvinfer1::DynamicPluginTensorDesc const* outputs, 
                           int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime Methods
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in, 
                         int32_t nbInputs,
                         nvinfer1::PluginTensorDesc const* out, 
                         int32_t nbOutputs) noexcept override;
    
    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc,
                   nvinfer1::PluginTensorDesc const* outputDesc,
                   void const* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override;
    
    nvinfer1::IPluginV3* clone() noexcept override;
    
    nvinfer1::IPluginV3* attachToContext(
        nvinfer1::IPluginResourceContext* context) noexcept override;
    
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

private:
    // Helper structure to cache shape information
    struct ShapeInfo {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const ShapeInfo& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k &&
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv &&
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeInfo& other) const {
            return !(*this == other);
        }
    };
    
    // Helper method to create SDPA graph
    std::shared_ptr<fe::graph::Graph> createSdpaForwardGraph(
        int64_t b, int64_t h_q, int64_t h_k, int64_t h_v,
        int64_t s_q, int64_t s_kv, int64_t d_qk, int64_t d_v,
        float attn_scale, bool causal_mask);
    
    // Helper method to initialize graph (called once per unique shape)
    int32_t initializeGraph(const ShapeInfo& shape);
    
    // Helper method to extract shape from tensor descriptors
    ShapeInfo extractShapeInfo(nvinfer1::PluginTensorDesc const* inputDesc);
    
    // Helper method to create cuDNN handle
    std::shared_ptr<cudnnHandle_t> createCudnnHandle();

    // Member variables
    std::string mLayerName;
    std::string mNamespace;
    bool mCausalMask;
    
    // Runtime state (initialized in onShapeChange, not configurePlugin)
    std::shared_ptr<cudnnHandle_t> mCudnnHandle;
    std::shared_ptr<fe::graph::Graph> mGraph;
    ShapeInfo mCurrentShape;
    bool mGraphInitialized;
    
    // Output tensor buffer
    void* mOutputTensorPtr;
    size_t mOutputTensorSize;
    
    // Serialization
    std::vector<nvinfer1::PluginField> mDataToSerialize;
    nvinfer1::PluginFieldCollection mFCToSerialize;
    
    // UIDs for tensor mapping
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
    
    // Input/Output positions
    enum INOUT_POS {
        q = 0,
        k = 1,
        v = 2,
        output = 0
    };
};

#endif // SDPA_CUDNN_PLUGIN_H
```

### Updated Plugin Implementation (SdpaCudnn.cpp)

```cpp
#include "SdpaCudnn.h"
#include <cassert>
#include <cmath>
#include <iostream>

// Macro for CUDA error checking
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__    \
                      << " - " << cudaGetErrorString(err) << std::endl;     \
            return -1;                                                        \
        }                                                                     \
    } while (0)

#define LFATAL(msg)                                                           \
    do {                                                                      \
        std::cerr << "FATAL: " << msg << std::endl;                          \
        return -1;                                                            \
    } while (0)

// Constructor
SdpaCudnn::SdpaCudnn(const std::string& name, bool causal_mask)
    : mLayerName(name)
    , mCausalMask(causal_mask)
    , mGraphInitialized(false)
    , mOutputTensorPtr(nullptr)
    , mOutputTensorSize(0)
    , mCurrentShape{0, 0, 0, 0, 0, 0, 0, 0} {
}

// Destructor
SdpaCudnn::~SdpaCudnn() {
    if (mOutputTensorPtr != nullptr) {
        cudaFree(mOutputTensorPtr);
        mOutputTensorPtr = nullptr;
    }
    
    if (mCudnnHandle) {
        cudnnDestroy(*mCudnnHandle);
    }
}

// Helper method to create cuDNN handle
std::shared_ptr<cudnnHandle_t> SdpaCudnn::createCudnnHandle() {
    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        return nullptr;
    }
    return std::make_shared<cudnnHandle_t>(handle);
}

// Helper method to extract shape information
SdpaCudnn::ShapeInfo SdpaCudnn::extractShapeInfo(
    nvinfer1::PluginTensorDesc const* inputDesc) {
    ShapeInfo shape;
    // [batch, head, seq, dim]
    shape.b = inputDesc[INOUT_POS::q].dims.d[0];
    shape.h_q = inputDesc[INOUT_POS::q].dims.d[1];
    shape.s_q = inputDesc[INOUT_POS::q].dims.d[2];
    shape.d_qk = inputDesc[INOUT_POS::q].dims.d[3];
    
    shape.h_k = inputDesc[INOUT_POS::k].dims.d[1];
    shape.s_kv = inputDesc[INOUT_POS::k].dims.d[2];
    
    shape.h_v = inputDesc[INOUT_POS::v].dims.d[1];
    shape.d_v = inputDesc[INOUT_POS::v].dims.d[3];
    
    return shape;
}

// Helper method to create SDPA forward graph
std::shared_ptr<fe::graph::Graph> SdpaCudnn::createSdpaForwardGraph(
    int64_t b, int64_t h_q, int64_t h_k, int64_t h_v,
    int64_t s_q, int64_t s_kv, int64_t d_qk, int64_t d_v,
    float attn_scale, bool causal_mask) {
    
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

// Initialize graph for a specific shape (called from onShapeChange)
int32_t SdpaCudnn::initializeGraph(const ShapeInfo& shape) {
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(shape.d_qk));
    
    // Create cuDNN handle if not already created
    if (!mCudnnHandle) {
        mCudnnHandle = createCudnnHandle();
        if (!mCudnnHandle) {
            LFATAL("Failed to create cuDNN handle");
        }
    }
    
    // Create the graph
    mGraph = createSdpaForwardGraph(
        shape.b, shape.h_q, shape.h_k, shape.h_v,
        shape.s_q, shape.s_kv, shape.d_qk, shape.d_v,
        attn_scale, mCausalMask);
    
    if (!mGraph) {
        LFATAL("Failed to create SDPA graph");
    }
    
    // Build the graph
    if (!mGraph->build(*mCudnnHandle, {fe::HeurMode_t::A}).is_good()) {
        LFATAL("Graph build failed");
    }
    
    // Allocate output tensor if needed
    size_t new_output_size = shape.b * shape.h_q * shape.s_q * shape.d_v * sizeof(__half);
    if (new_output_size != mOutputTensorSize) {
        if (mOutputTensorPtr != nullptr) {
            cudaFree(mOutputTensorPtr);
        }
        CUDA_CHECK(cudaMalloc(&mOutputTensorPtr, new_output_size));
        mOutputTensorSize = new_output_size;
    }
    
    mCurrentShape = shape;
    mGraphInitialized = true;
    
    return 0;
}

// IPluginV3 Methods
nvinfer1::IPluginCapability* SdpaCudnn::getCapabilityInterface(
    nvinfer1::PluginCapabilityType type) noexcept {
    try {
        if (type == nvinfer1::PluginCapabilityType::kBUILD) {
            return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
        }
        if (type == nvinfer1::PluginCapabilityType::kRUNTIME) {
            return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
        }
        if (type == nvinfer1::PluginCapabilityType::kCORE) {
            return static_cast<nvinfer1::IPluginV3OneCore*>(this);
        }
    } catch (std::exception const& e) {
        std::cerr << "Exception in getCapabilityInterface: " << e.what() << std::endl;
    }
    return nullptr;
}

// IPluginV3OneCore Methods
char const* SdpaCudnn::getPluginName() const noexcept {
    return "SdpaCudnn";
}

char const* SdpaCudnn::getPluginVersion() const noexcept {
    return "1";
}

char const* SdpaCudnn::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

void SdpaCudnn::setPluginNamespace(char const* pluginNamespace) noexcept {
    mNamespace = pluginNamespace;
}

// IPluginV3OneBuild Methods
int32_t SdpaCudnn::configurePlugin(
    nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
    nvinfer1::DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    
    // IMPORTANT: This method is called during BUILD phase only
    // Do NOT initialize the graph here - it will be called multiple times
    // Only perform format/datatype validation and configuration decisions
    
    try {
        // Validate inputs
        if (nbInputs != 3 || nbOutputs != 1) {
            std::cerr << "Expected 3 inputs and 1 output" << std::endl;
            return -1;
        }
        
        // Validate data types (BF16)
        for (int i = 0; i < nbInputs; i++) {
            if (in[i].desc.type != nvinfer1::DataType::kBF16) {
                std::cerr << "Input " << i << " must be BF16" << std::endl;
                return -1;
            }
        }
        
        // This is the correct place for build-time configuration decisions
        // but NOT for graph initialization
        
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "Exception in configurePlugin: " << e.what() << std::endl;
        return -1;
    }
}

bool SdpaCudnn::supportsFormatCombination(
    int32_t pos, nvinfer1::DynamicPluginTensorDesc const* inOut,
    int32_t nbInputs, int32_t nbOutputs) noexcept {
    
    // All inputs and outputs should be BF16
    return inOut[pos].desc.type == nvinfer1::DataType::kBF16 &&
           inOut[pos].desc.format == nvinfer1::TensorFormat::kLINEAR;
}

int32_t SdpaCudnn::getOutputDataTypes(
    nvinfer1::DataType* outputTypes, int32_t nbOutputs,
    nvinfer1::DataType const* inputTypes, int32_t nbInputs) const noexcept {
    
    if (nbOutputs != 1) {
        return -1;
    }
    outputTypes[0] = nvinfer1::DataType::kBF16;
    return 0;
}

int32_t SdpaCudnn::getNbOutputs() const noexcept {
    return 1;
}

int32_t SdpaCudnn::getOutputShapes(
    nvinfer1::DimsExprs const* inputs, int32_t nbInputs,
    nvinfer1::DimsExprs const* shapeInputs, int32_t nbShapeInputs,
    nvinfer1::DimsExprs* outputs, int32_t nbOutputs,
    nvinfer1::IExprBuilder& exprBuilder) noexcept {
    
    try {
        if (nbInputs != 3 || nbOutputs != 1) {
            return -1;
        }
        
        // Output shape: [batch, h_q, s_q, d_v]
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[INOUT_POS::q].d[0]; // batch
        outputs[0].d[1] = inputs[INOUT_POS::q].d[1]; // h_q
        outputs[0].d[2] = inputs[INOUT_POS::q].d[2]; // s_q
        outputs[0].d[3] = inputs[INOUT_POS::v].d[3]; // d_v
        
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "Exception in getOutputShapes: " << e.what() << std::endl;
        return -1;
    }
}

size_t SdpaCudnn::getWorkspaceSize(
    nvinfer1::DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    nvinfer1::DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept {
    
    // Return workspace size if needed by cuDNN graph
    // For now, return 0 as cuDNN manages its own workspace
    return 0;
}

// IPluginV3OneRuntime Methods

// THIS IS THE KEY METHOD - Called at runtime when shapes change
int32_t SdpaCudnn::onShapeChange(
    nvinfer1::PluginTensorDesc const* in, int32_t nbInputs,
    nvinfer1::PluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    
    try {
        // Extract current shape information
        ShapeInfo newShape = extractShapeInfo(in);
        
        // Check if we need to rebuild the graph
        // Only rebuild if shape has changed or graph not initialized
        if (!mGraphInitialized || newShape != mCurrentShape) {
            std::cout << "Shape changed or first initialization - building graph for shape: "
                      << "b=" << newShape.b << ", h_q=" << newShape.h_q 
                      << ", s_q=" << newShape.s_q << ", d_qk=" << newShape.d_qk << std::endl;
            
            int32_t result = initializeGraph(newShape);
            if (result != 0) {
                std::cerr << "Failed to initialize graph" << std::endl;
                return result;
            }
        }
        
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "Exception in onShapeChange: " << e.what() << std::endl;
        return -1;
    }
}

int32_t SdpaCudnn::enqueue(
    nvinfer1::PluginTensorDesc const* inputDesc,
    nvinfer1::PluginTensorDesc const* outputDesc,
    void const* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept {
    
    try {
        if (!mCudnnHandle || !mGraph || !mGraphInitialized) {
            LFATAL("CUDNN handle or graph is not initialized");
        }

        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, mOutputTensorPtr}
        };

        auto handle = *mCudnnHandle;
        cudnnSetStream(handle, stream);

        if (!mGraph->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("SDPA CUDNN graph execution failed");
        }

        // Copy result to output
        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   mOutputTensorPtr,
                                   mOutputTensorSize,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "Exception in enqueue: " << e.what() << std::endl;
        return -1;
    }
}

nvinfer1::IPluginV3* SdpaCudnn::clone() noexcept {
    try {
        auto* plugin = new SdpaCudnn(mLayerName, mCausalMask);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    } catch (std::exception const& e) {
        std::cerr << "Exception in clone: " << e.what() << std::endl;
        return nullptr;
    }
}

nvinfer1::IPluginV3* SdpaCudnn::attachToContext(
    nvinfer1::IPluginResourceContext* context) noexcept {
    // Clone the plugin for this execution context
    return clone();
}

nvinfer1::PluginFieldCollection const* SdpaCudnn::getFieldsToSerialize() noexcept {
    mDataToSerialize.clear();
    
    mDataToSerialize.emplace_back("causal_mask", &mCausalMask, 
                                  nvinfer1::PluginFieldType::kINT32, 1);
    
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
    
    return &mFCToSerialize;
}
```

## Key Changes Explained

### 1. **Moved Graph Initialization from `configurePlugin()` to `onShapeChange()`**

**Before (Incorrect):**
```cpp
void configurePlugin(...) {
    // This gets called at BOTH build time and runtime!
    graph_ptr_ = create_sdpa_forward_graph(...);
    graph_ptr_->build(...);
}
```

**After (Correct):**
```cpp
int32_t configurePlugin(...) {
    // Only validate formats/datatypes - NO graph building
    // This is called during BUILD phase
    return 0;
}

int32_t onShapeChange(...) {
    // Build graph here - called at RUNTIME when shapes change
    if (!mGraphInitialized || newShape != mCurrentShape) {
        initializeGraph(newShape);
    }
    return 0;
}
```

### 2. **Added Shape Caching**

The `ShapeInfo` structure tracks the current shape, and the graph is only rebuilt when the shape actually changes:

```cpp
struct ShapeInfo {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const ShapeInfo& other) const { ... }
};

// Only rebuild if shape changed
if (!mGraphInitialized || newShape != mCurrentShape) {
    initializeGraph(newShape);
}
```

### 3. **Proper Resource Management**

- cuDNN handle and graph are created once in `onShapeChange()`
- Resources are properly cleaned up in destructor
- Output buffer is reused unless size changes

### 4. **Correct API Usage**

- `configurePlugin()`: Build-time format/datatype decisions only
- `onShapeChange()`: Runtime shape-specific initialization
- `enqueue()`: Actual execution (no initialization)

## Performance Impact

**Before:** Graph rebuilt on every inference call → **High overhead**

**After:** Graph built once per unique shape → **Minimal overhead**

## Testing Recommendations

1. **Test with fixed shapes**: Verify graph is built only once
2. **Test with dynamic shapes**: Verify graph is rebuilt only when shape changes
3. **Test with multiple contexts**: Verify each context has its own graph instance
4. **Profile performance**: Compare inference time before/after the fix

## Additional Notes

- If using IPluginV2DynamicExt (older API), the same principle applies: use `configurePlugin()` for build-time decisions only
- For truly static shapes, consider building the graph in the constructor or `initialize()` method
- The cuDNN frontend graph caching can be further optimized by maintaining a map of shapes to graphs if you expect many different shape combinations

## References

- TensorRT Plugin API Documentation: `include/NvInferRuntime.h`
- Lines 481-515: `IPluginV2DynamicExt::configurePlugin()` documentation
- Lines 902-918: `IPluginV3OneBuild::configurePlugin()` documentation  
- Lines 1127-1145: `IPluginV3OneRuntime::onShapeChange()` documentation
