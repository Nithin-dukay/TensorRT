/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TRT_ATTENTION_MASK_PLUGIN_H
#define TRT_ATTENTION_MASK_PLUGIN_H

#include "NvInferPlugin.h"
#include "NvInferRuntime.h"
#include <cuda_fp16.h>
#include <string>
#include <vector>

namespace nvinfer1
{
namespace plugin
{

// Mask type enumeration
enum class MaskType : int32_t
{
    kCAUSAL = 0,        // Lower triangular causal mask
    kBIDIRECTIONAL = 1, // Bidirectional attention (use provided mask)
    kCUSTOM = 2         // Custom mask pattern
};

// Forward declarations for CUDA kernels
template <typename T>
int32_t applyAttentionMask(cudaStream_t stream, T const* scores, int32_t const* mask, T* output,
    int32_t batch, int32_t numHeads, int32_t seqLenQ, int32_t seqLenK, float maskValue, bool useCausalMask);

template <typename T>
int32_t applyAttentionMaskFP(cudaStream_t stream, T const* scores, T const* mask, T* output,
    int32_t batch, int32_t numHeads, int32_t seqLenQ, int32_t seqLenK, float maskValue, bool useCausalMask);

//! \class AttentionMaskPlugin
//! \brief Plugin to efficiently apply attention masks in transformer models
//!
//! This plugin fuses multiple mask operations (Cast, Expand, Sub, Mul, Add) into a single
//! optimized CUDA kernel, significantly reducing inference time for attention-based models.
//!
class AttentionMaskPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    //! \brief Constructor for plugin creation
    //! \param name Plugin instance name
    //! \param maskType Type of mask to apply (causal, bidirectional, custom)
    //! \param maskValue Value to add for masked positions (default: -10000.0)
    //! \param useCausalMask Whether to apply causal masking
    //! \param dataType Data type for computation (FP16 or FP32)
    AttentionMaskPlugin(std::string const& name, MaskType maskType, float maskValue, 
                        bool useCausalMask, nvinfer1::DataType dataType);

    //! \brief Constructor for deserialization
    AttentionMaskPlugin(std::string const& name, void const* data, size_t length);

    AttentionMaskPlugin() = delete;
    ~AttentionMaskPlugin() override = default;

    // IPluginV3 Methods
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override;

    // IPluginV3OneCore Methods
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;

    // IPluginV3OneBuild Methods
    int32_t getNbOutputs() const noexcept override;
    
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override;

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
        DataType const* inputTypes, int32_t nbInputs) const noexcept override;

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override;

    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime Methods
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override;

    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;

    PluginFieldCollection const* getFieldsToSerialize() noexcept override;

    // Serialization
    size_t getSerializationSize() const noexcept;
    void serialize(void* buffer) const noexcept;

private:
    std::string mName;
    std::string mNamespace;
    MaskType mMaskType;
    float mMaskValue;
    bool mUseCausalMask;
    nvinfer1::DataType mDataType;
    
    // Runtime dimensions (set during configure)
    int32_t mBatch{0};
    int32_t mNumHeads{0};
    int32_t mSeqLenQ{0};
    int32_t mSeqLenK{0};

    // Serialized fields
    std::vector<PluginField> mDataToSerialize;
    PluginFieldCollection mFCToSerialize;
};

//! \class AttentionMaskPluginCreator
//! \brief Plugin creator for AttentionMaskPlugin
//!
class AttentionMaskPluginCreator : public IPluginCreatorV3One
{
public:
    AttentionMaskPluginCreator();
    ~AttentionMaskPluginCreator() override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept override;

    PluginFieldCollection const* getFieldNames() noexcept override;

    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override;

private:
    std::string mNamespace;
    PluginFieldCollection mFC;
    std::vector<PluginField> mPluginAttributes;
};

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_ATTENTION_MASK_PLUGIN_H
