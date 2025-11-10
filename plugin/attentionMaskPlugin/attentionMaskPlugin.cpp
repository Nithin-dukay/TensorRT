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

#include "attentionMaskPlugin.h"
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace
{
constexpr char const* kATTENTION_MASK_PLUGIN_VERSION{"1"};
constexpr char const* kATTENTION_MASK_PLUGIN_NAME{"AttentionMaskPlugin"};
} // namespace

// Plugin field names
namespace
{
constexpr char const* kMASK_TYPE{"mask_type"};
constexpr char const* kMASK_VALUE{"mask_value"};
constexpr char const* kUSE_CAUSAL_MASK{"use_causal_mask"};
constexpr char const* kDATA_TYPE{"data_type"};
} // namespace

// AttentionMaskPlugin implementation

AttentionMaskPlugin::AttentionMaskPlugin(
    std::string const& name,
    MaskType maskType,
    float maskValue,
    bool useCausalMask,
    nvinfer1::DataType dataType)
    : mName(name)
    , mMaskType(maskType)
    , mMaskValue(maskValue)
    , mUseCausalMask(useCausalMask)
    , mDataType(dataType)
{
}

AttentionMaskPlugin::AttentionMaskPlugin(std::string const& name, void const* data, size_t length)
    : mName(name)
{
    char const* d = static_cast<char const*>(data);
    char const* a = d;
    
    mMaskType = *reinterpret_cast<MaskType const*>(d);
    d += sizeof(MaskType);
    
    mMaskValue = *reinterpret_cast<float const*>(d);
    d += sizeof(float);
    
    mUseCausalMask = *reinterpret_cast<bool const*>(d);
    d += sizeof(bool);
    
    mDataType = *reinterpret_cast<nvinfer1::DataType const*>(d);
    d += sizeof(nvinfer1::DataType);
    
    PLUGIN_ASSERT(d == a + length);
}

IPluginCapability* AttentionMaskPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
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
        PLUGIN_ASSERT(type == PluginCapabilityType::kCORE);
        return static_cast<IPluginV3OneCore*>(this);
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in getCapabilityInterface: " << e.what() << std::endl;
    }
    return nullptr;
}

char const* AttentionMaskPlugin::getPluginName() const noexcept
{
    return kATTENTION_MASK_PLUGIN_NAME;
}

char const* AttentionMaskPlugin::getPluginVersion() const noexcept
{
    return kATTENTION_MASK_PLUGIN_VERSION;
}

char const* AttentionMaskPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void AttentionMaskPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

int32_t AttentionMaskPlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t AttentionMaskPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in,
    int32_t nbInputs,
    DynamicPluginTensorDesc const* out,
    int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 1 || nbInputs == 2);
        PLUGIN_ASSERT(nbOutputs == 1);
        
        // Input 0: scores [batch, num_heads, seq_len_q, seq_len_k]
        PLUGIN_ASSERT(in[0].desc.dims.nbDims == 4);
        
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in configurePlugin: " << e.what() << std::endl;
        return -1;
    }
}

bool AttentionMaskPlugin::supportsFormatCombination(
    int32_t pos,
    DynamicPluginTensorDesc const* inOut,
    int32_t nbInputs,
    int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 1 || nbInputs == 2);
        PLUGIN_ASSERT(nbOutputs == 1);
        PLUGIN_ASSERT(pos < nbInputs + nbOutputs);
        
        auto const* in = inOut;
        auto const* out = inOut + nbInputs;
        
        bool const isFP16 = (mDataType == DataType::kHALF);
        bool const isFP32 = (mDataType == DataType::kFLOAT);
        
        switch (pos)
        {
        case 0: // scores input
            return (in[0].desc.type == mDataType) && (in[0].desc.format == TensorFormat::kLINEAR);
        case 1: // mask input (optional)
            if (nbInputs == 2)
            {
                // Mask can be INT32, INT64, or same type as scores
                return ((in[1].desc.type == DataType::kINT32) || 
                        (in[1].desc.type == DataType::kINT64) ||
                        (in[1].desc.type == mDataType)) &&
                       (in[1].desc.format == TensorFormat::kLINEAR);
            }
            return true;
        case 2: // output (pos = nbInputs)
            return (out[0].desc.type == mDataType) && (out[0].desc.format == TensorFormat::kLINEAR);
        }
        
        return false;
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in supportsFormatCombination: " << e.what() << std::endl;
        return false;
    }
}

int32_t AttentionMaskPlugin::getOutputDataTypes(
    DataType* outputTypes,
    int32_t nbOutputs,
    DataType const* inputTypes,
    int32_t nbInputs) const noexcept
{
    try
    {
        PLUGIN_ASSERT(nbOutputs == 1);
        outputTypes[0] = mDataType;
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in getOutputDataTypes: " << e.what() << std::endl;
        return -1;
    }
}

int32_t AttentionMaskPlugin::getOutputShapes(
    DimsExprs const* inputs,
    int32_t nbInputs,
    DimsExprs const* shapeInputs,
    int32_t nbShapeInputs,
    DimsExprs* outputs,
    int32_t nbOutputs,
    IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbOutputs == 1);
        // Output shape is same as input scores shape
        outputs[0] = inputs[0];
        return 0;
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in getOutputShapes: " << e.what() << std::endl;
        return -1;
    }
}

size_t AttentionMaskPlugin::getWorkspaceSize(
    DynamicPluginTensorDesc const* inputs,
    int32_t nbInputs,
    DynamicPluginTensorDesc const* outputs,
    int32_t nbOutputs) const noexcept
{
    return 0; // No workspace needed
}

int32_t AttentionMaskPlugin::enqueue(
    PluginTensorDesc const* inputDesc,
    PluginTensorDesc const* outputDesc,
    void const* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept
{
    try
    {
        // Extract dimensions from input
        auto const& scoresDims = inputDesc[0].dims;
        int32_t batch = scoresDims.d[0];
        int32_t numHeads = scoresDims.d[1];
        int32_t seqLenQ = scoresDims.d[2];
        int32_t seqLenK = scoresDims.d[3];
        
        void const* scoresPtr = inputs[0];
        void const* maskPtr = (inputDesc->dims.nbDims == 2) ? inputs[1] : nullptr;
        void* outputPtr = outputs[0];
        
        int32_t status = 0;
        
        if (mDataType == DataType::kHALF)
        {
            if (maskPtr != nullptr && (inputDesc[1].type == DataType::kINT32 || inputDesc[1].type == DataType::kINT64))
            {
                status = applyAttentionMask<half>(
                    stream,
                    static_cast<half const*>(scoresPtr),
                    static_cast<int32_t const*>(maskPtr),
                    static_cast<half*>(outputPtr),
                    batch, numHeads, seqLenQ, seqLenK,
                    mMaskValue, mUseCausalMask);
            }
            else
            {
                status = applyAttentionMaskFP<half>(
                    stream,
                    static_cast<half const*>(scoresPtr),
                    static_cast<half const*>(maskPtr),
                    static_cast<half*>(outputPtr),
                    batch, numHeads, seqLenQ, seqLenK,
                    mMaskValue, mUseCausalMask);
            }
        }
        else if (mDataType == DataType::kFLOAT)
        {
            if (maskPtr != nullptr && (inputDesc[1].type == DataType::kINT32 || inputDesc[1].type == DataType::kINT64))
            {
                status = applyAttentionMask<float>(
                    stream,
                    static_cast<float const*>(scoresPtr),
                    static_cast<int32_t const*>(maskPtr),
                    static_cast<float*>(outputPtr),
                    batch, numHeads, seqLenQ, seqLenK,
                    mMaskValue, mUseCausalMask);
            }
            else
            {
                status = applyAttentionMaskFP<float>(
                    stream,
                    static_cast<float const*>(scoresPtr),
                    static_cast<float const*>(maskPtr),
                    static_cast<float*>(outputPtr),
                    batch, numHeads, seqLenQ, seqLenK,
                    mMaskValue, mUseCausalMask);
            }
        }
        
        return status;
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPlugin] Error in enqueue: " << e.what() << std::endl;
        return -1;
    }
}

int32_t AttentionMaskPlugin::onShapeChange(
    PluginTensorDesc const* in,
    int32_t nbInputs,
    PluginTensorDesc const* out,
    int32_t nbOutputs) noexcept
{
    return 0;
}

IPluginV3* AttentionMaskPlugin::attachToContext(IPluginResourceContext* context) noexcept
{
    return clone();
}

PluginFieldCollection const* AttentionMaskPlugin::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back(kMASK_TYPE, &mMaskType, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back(kMASK_VALUE, &mMaskValue, PluginFieldType::kFLOAT32, 1);
    mDataToSerialize.emplace_back(kUSE_CAUSAL_MASK, &mUseCausalMask, PluginFieldType::kINT32, 1);
    int32_t dataType = static_cast<int32_t>(mDataType);
    mDataToSerialize.emplace_back(kDATA_TYPE, &dataType, PluginFieldType::kINT32, 1);
    
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

size_t AttentionMaskPlugin::getSerializationSize() const noexcept
{
    return sizeof(MaskType) + sizeof(float) + sizeof(bool) + sizeof(nvinfer1::DataType);
}

void AttentionMaskPlugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    
    *reinterpret_cast<MaskType*>(d) = mMaskType;
    d += sizeof(MaskType);
    
    *reinterpret_cast<float*>(d) = mMaskValue;
    d += sizeof(float);
    
    *reinterpret_cast<bool*>(d) = mUseCausalMask;
    d += sizeof(bool);
    
    *reinterpret_cast<nvinfer1::DataType*>(d) = mDataType;
    d += sizeof(nvinfer1::DataType);
}

// AttentionMaskPluginCreator implementation

AttentionMaskPluginCreator::AttentionMaskPluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField(kMASK_TYPE, nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField(kMASK_VALUE, nullptr, PluginFieldType::kFLOAT32, 1));
    mPluginAttributes.emplace_back(PluginField(kUSE_CAUSAL_MASK, nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField(kDATA_TYPE, nullptr, PluginFieldType::kINT32, 1));
    
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* AttentionMaskPluginCreator::getPluginName() const noexcept
{
    return kATTENTION_MASK_PLUGIN_NAME;
}

char const* AttentionMaskPluginCreator::getPluginVersion() const noexcept
{
    return kATTENTION_MASK_PLUGIN_VERSION;
}

char const* AttentionMaskPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void AttentionMaskPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

PluginFieldCollection const* AttentionMaskPluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV3* AttentionMaskPluginCreator::createPlugin(
    char const* name,
    PluginFieldCollection const* fc,
    TensorRTPhase phase) noexcept
{
    try
    {
        int32_t maskType = 0;
        float maskValue = -10000.0f;
        int32_t useCausalMask = 1;
        int32_t dataType = static_cast<int32_t>(DataType::kHALF);
        
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            std::string fieldName(fc->fields[i].name);
            
            if (fieldName == kMASK_TYPE)
            {
                maskType = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (fieldName == kMASK_VALUE)
            {
                maskValue = *static_cast<float const*>(fc->fields[i].data);
            }
            else if (fieldName == kUSE_CAUSAL_MASK)
            {
                useCausalMask = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (fieldName == kDATA_TYPE)
            {
                dataType = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        
        return new AttentionMaskPlugin(
            name,
            static_cast<MaskType>(maskType),
            maskValue,
            static_cast<bool>(useCausalMask),
            static_cast<DataType>(dataType));
    }
    catch (std::exception const& e)
    {
        std::cerr << "[AttentionMaskPluginCreator] Error in createPlugin: " << e.what() << std::endl;
    }
    return nullptr;
}

// Register plugin creator
REGISTER_TENSORRT_PLUGIN(AttentionMaskPluginCreator);
