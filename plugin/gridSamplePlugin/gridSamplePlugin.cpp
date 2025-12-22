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

#include "gridSamplePlugin.h"
#include "common/checkMacrosPlugin.h"
#include <cuda_fp16.h>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

using namespace nvinfer1;
using namespace plugin;

namespace
{
char const* const kGRID_SAMPLE_PLUGIN_VERSION{"1"};
char const* const kGRID_SAMPLE_PLUGIN_NAME{"GridSample_TRT"};
} // namespace

// Forward declaration of CUDA kernel
template <typename T>
cudaError_t gridSampleKernelLauncher(T const* input, T const* grid, T* output, int32_t N, int32_t C, int32_t H_in,
    int32_t W_in, int32_t H_out, int32_t W_out, GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode, bool alignCorners, cudaStream_t stream);

PluginFieldCollection GridSamplePluginCreator::mFC{};
std::vector<PluginField> GridSamplePluginCreator::mPluginAttributes;

GridSamplePlugin::GridSamplePlugin(
    GridSampleInterpolationMode interpolationMode, GridSamplePaddingMode paddingMode, bool alignCorners)
    : mInterpolationMode(interpolationMode)
    , mPaddingMode(paddingMode)
    , mAlignCorners(alignCorners)
{
}

GridSamplePlugin::GridSamplePlugin(void const* data, size_t length)
{
    char const* d = reinterpret_cast<char const*>(data);
    char const* a = d;

    mInterpolationMode = read<GridSampleInterpolationMode>(d);
    mPaddingMode = read<GridSamplePaddingMode>(d);
    mAlignCorners = read<bool>(d);

    PLUGIN_VALIDATE(d == a + length);
}

IPluginV2DynamicExt* GridSamplePlugin::clone() const noexcept
{
    try
    {
        auto* plugin = new GridSamplePlugin(mInterpolationMode, mPaddingMode, mAlignCorners);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

DimsExprs GridSamplePlugin::getOutputDimensions(
    int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(outputIndex == 0);

        // Input shape: [N, C, H_in, W_in]
        // Grid shape: [N, H_out, W_out, 2]
        // Output shape: [N, C, H_out, W_out]

        DimsExprs output(inputs[0]);
        output.d[2] = inputs[1].d[1]; // H_out
        output.d[3] = inputs[1].d[2]; // W_out

        return output;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return DimsExprs{};
}

bool GridSamplePlugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    PLUGIN_ASSERT(nbInputs == 2);
    PLUGIN_ASSERT(nbOutputs == 1);
    PLUGIN_ASSERT(pos >= 0 && pos < 3);

    bool const consistentFloatPrecision = (inOut[pos].type == inOut[0].type);

    switch (pos)
    {
    case 0:
        return (inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF)
            && (inOut[0].format == TensorFormat::kLINEAR);
    case 1:
        return consistentFloatPrecision && (inOut[1].format == TensorFormat::kLINEAR);
    case 2:
        return consistentFloatPrecision && (inOut[2].format == TensorFormat::kLINEAR);
    }
    return false;
}

void GridSamplePlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    PLUGIN_ASSERT(nbInputs == 2);
    PLUGIN_ASSERT(nbOutputs == 1);
}

size_t GridSamplePlugin::getWorkspaceSize(
    PluginTensorDesc const* inputs, int32_t nbInputs, PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    return 0;
}

int32_t GridSamplePlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        PLUGIN_VALIDATE(inputDesc != nullptr && outputDesc != nullptr && inputs != nullptr && outputs != nullptr);

        int32_t const N = inputDesc[0].dims.d[0];
        int32_t const C = inputDesc[0].dims.d[1];
        int32_t const H_in = inputDesc[0].dims.d[2];
        int32_t const W_in = inputDesc[0].dims.d[3];
        int32_t const H_out = inputDesc[1].dims.d[1];
        int32_t const W_out = inputDesc[1].dims.d[2];

        DataType const dtype = inputDesc[0].type;

        if (dtype == DataType::kFLOAT)
        {
            auto const* input = static_cast<float const*>(inputs[0]);
            auto const* grid = static_cast<float const*>(inputs[1]);
            auto* output = static_cast<float*>(outputs[0]);

            return gridSampleKernelLauncher<float>(input, grid, output, N, C, H_in, W_in, H_out, W_out,
                mInterpolationMode, mPaddingMode, mAlignCorners, stream);
        }
        else if (dtype == DataType::kHALF)
        {
            auto const* input = static_cast<__half const*>(inputs[0]);
            auto const* grid = static_cast<__half const*>(inputs[1]);
            auto* output = static_cast<__half*>(outputs[0]);

            return gridSampleKernelLauncher<__half>(input, grid, output, N, C, H_in, W_in, H_out, W_out,
                mInterpolationMode, mPaddingMode, mAlignCorners, stream);
        }
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

DataType GridSamplePlugin::getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    PLUGIN_ASSERT(index == 0);
    return inputTypes[0];
}

char const* GridSamplePlugin::getPluginType() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_NAME;
}

char const* GridSamplePlugin::getPluginVersion() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_VERSION;
}

int32_t GridSamplePlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t GridSamplePlugin::initialize() noexcept
{
    return 0;
}

void GridSamplePlugin::terminate() noexcept {}

size_t GridSamplePlugin::getSerializationSize() const noexcept
{
    return sizeof(GridSampleInterpolationMode) + sizeof(GridSamplePaddingMode) + sizeof(bool);
}

void GridSamplePlugin::serialize(void* buffer) const noexcept
{
    char* d = reinterpret_cast<char*>(buffer);
    char* a = d;

    write(d, mInterpolationMode);
    write(d, mPaddingMode);
    write(d, mAlignCorners);

    PLUGIN_ASSERT(d == a + getSerializationSize());
}

void GridSamplePlugin::destroy() noexcept
{
    delete this;
}

void GridSamplePlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

char const* GridSamplePlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

// Plugin creator
GridSamplePluginCreator::GridSamplePluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("interpolation_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("padding_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("align_corners", nullptr, PluginFieldType::kINT32, 1));

    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* GridSamplePluginCreator::getPluginName() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_NAME;
}

char const* GridSamplePluginCreator::getPluginVersion() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_VERSION;
}

PluginFieldCollection const* GridSamplePluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV2DynamicExt* GridSamplePluginCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept
{
    try
    {
        int32_t interpolationMode = 0; // Default: bilinear
        int32_t paddingMode = 0;       // Default: zeros
        int32_t alignCorners = 0;      // Default: false

        for (int32_t i = 0; i < fc->nbFields; i++)
        {
            std::string field_name(fc->fields[i].name);
            if (field_name.compare("interpolation_mode") == 0)
            {
                interpolationMode = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (field_name.compare("padding_mode") == 0)
            {
                paddingMode = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (field_name.compare("align_corners") == 0)
            {
                alignCorners = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }

        GridSamplePlugin* plugin = new GridSamplePlugin(static_cast<GridSampleInterpolationMode>(interpolationMode),
            static_cast<GridSamplePaddingMode>(paddingMode), alignCorners != 0);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2DynamicExt* GridSamplePluginCreator::deserializePlugin(
    char const* name, void const* serialData, size_t serialLength) noexcept
{
    try
    {
        GridSamplePlugin* plugin = new GridSamplePlugin(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

REGISTER_TENSORRT_PLUGIN(GridSamplePluginCreator);
