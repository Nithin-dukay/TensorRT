/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cuda_graph_manager.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>

namespace sample
{

CudaGraphManager::CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCacheSize)
    : mEngine(engine)
    , mMaxCacheSize(maxCacheSize)
{
}

CudaGraphManager::~CudaGraphManager()
{
    clearCache();
}

bool CudaGraphManager::execute(
    const std::string& patternId,
    const std::map<std::string, nvinfer1::Dims>& inputShapes,
    const std::map<std::string, const void*>& inputData,
    std::map<std::string, void*>& outputData,
    cudaStream_t stream)
{
    // Get or create graph for this pattern
    GraphContext* ctx = getOrCreateGraph(patternId, inputShapes, stream);
    if (!ctx)
    {
        std::cerr << "Failed to get or create graph for pattern: " << patternId << std::endl;
        return false;
    }

    // Update last used time
    ctx->lastUsed = std::chrono::steady_clock::now();

    // Copy input data to device buffers
    for (const auto& input : inputData)
    {
        const std::string& name = input.first;
        const void* hostData = input.second;

        auto it = ctx->deviceBuffers.find(name);
        if (it == ctx->deviceBuffers.end())
        {
            std::cerr << "Input tensor not found: " << name << std::endl;
            return false;
        }

        size_t size = ctx->bufferSizes[name];
        cudaError_t err = cudaMemcpyAsync(it->second, hostData, size, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to copy input data for " << name << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }

    // Launch the CUDA graph
    cudaError_t err = cudaGraphLaunch(ctx->graphExec, stream);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to launch CUDA graph: " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    // Copy output data from device buffers
    for (auto& output : outputData)
    {
        const std::string& name = output.first;
        void* hostData = output.second;

        auto it = ctx->deviceBuffers.find(name);
        if (it == ctx->deviceBuffers.end())
        {
            std::cerr << "Output tensor not found: " << name << std::endl;
            return false;
        }

        size_t size = ctx->bufferSizes[name];
        err = cudaMemcpyAsync(hostData, it->second, size, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to copy output data for " << name << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }

    return true;
}

CudaGraphManager::GraphContext* CudaGraphManager::getOrCreateGraph(
    const std::string& patternId,
    const std::map<std::string, nvinfer1::Dims>& inputShapes,
    cudaStream_t stream)
{
    // Check if graph already exists
    auto it = mGraphCache.find(patternId);
    if (it != mGraphCache.end())
    {
        if (mVerbose)
        {
            std::cout << "Using cached graph for pattern: " << patternId << std::endl;
        }
        return it->second.get();
    }

    // Evict LRU if cache is full
    if (mGraphCache.size() >= mMaxCacheSize)
    {
        evictLRU();
    }

    if (mVerbose)
    {
        std::cout << "Creating new graph for pattern: " << patternId << std::endl;
    }

    // Create new graph context
    auto ctx = std::make_unique<GraphContext>();
    ctx->context.reset(mEngine->createExecutionContext());
    if (!ctx->context)
    {
        std::cerr << "Failed to create execution context" << std::endl;
        return nullptr;
    }

    ctx->shapes = inputShapes;

    // Allocate buffers
    if (!allocateBuffers(ctx.get(), inputShapes))
    {
        std::cerr << "Failed to allocate buffers" << std::endl;
        return nullptr;
    }

    // Set input shapes
    for (const auto& shape : inputShapes)
    {
        if (!ctx->context->setInputShape(shape.first.c_str(), shape.second))
        {
            std::cerr << "Failed to set input shape for: " << shape.first << std::endl;
            return nullptr;
        }
    }

    // Set tensor addresses
    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* name = mEngine->getIOTensorName(i);
        auto it = ctx->deviceBuffers.find(name);
        if (it != ctx->deviceBuffers.end())
        {
            if (!ctx->context->setTensorAddress(name, it->second))
            {
                std::cerr << "Failed to set tensor address for: " << name << std::endl;
                return nullptr;
            }
        }
    }

    // Capture the graph
    if (!captureGraph(ctx.get(), stream))
    {
        std::cerr << "Failed to capture graph" << std::endl;
        return nullptr;
    }

    ctx->lastUsed = std::chrono::steady_clock::now();

    // Store in cache
    GraphContext* ctxPtr = ctx.get();
    mGraphCache[patternId] = std::move(ctx);

    return ctxPtr;
}

bool CudaGraphManager::allocateBuffers(GraphContext* ctx, const std::map<std::string, nvinfer1::Dims>& shapes)
{
    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* name = mEngine->getIOTensorName(i);
        nvinfer1::Dims dims;

        // Get dimensions
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            auto it = shapes.find(name);
            if (it != shapes.end())
            {
                dims = it->second;
            }
            else
            {
                dims = mEngine->getTensorShape(name);
            }
        }
        else
        {
            // For outputs, get shape from context after setting input shapes
            dims = ctx->context->getTensorShape(name);
        }

        // Calculate buffer size
        nvinfer1::DataType dtype = mEngine->getTensorDataType(name);
        size_t size = calculateBufferSize(dims, dtype);

        // Allocate device buffer
        void* buffer = nullptr;
        cudaError_t err = cudaMalloc(&buffer, size);
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to allocate buffer for " << name << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        ctx->deviceBuffers[name] = buffer;
        ctx->bufferSizes[name] = size;

        if (mVerbose)
        {
            std::cout << "Allocated " << size << " bytes for tensor: " << name << std::endl;
        }
    }

    return true;
}

bool CudaGraphManager::captureGraph(GraphContext* ctx, cudaStream_t stream)
{
    // Warm-up: Execute once to initialize internal state
    if (!ctx->context->enqueueV3(stream))
    {
        std::cerr << "Warm-up enqueue failed" << std::endl;
        return false;
    }
    cudaStreamSynchronize(stream);

    // Begin graph capture
    cudaGraph_t graph;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to begin graph capture: " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    // Execute inference (this will be captured)
    if (!ctx->context->enqueueV3(stream))
    {
        std::cerr << "Enqueue during capture failed" << std::endl;
        cudaStreamEndCapture(stream, &graph);
        return false;
    }

    // End graph capture
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess)
    {
        std::cerr << "Failed to end graph capture: " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    // Instantiate the graph
    err = cudaGraphInstantiate(&ctx->graphExec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);

    if (err != cudaSuccess)
    {
        std::cerr << "Failed to instantiate graph: " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    if (mVerbose)
    {
        std::cout << "Successfully captured and instantiated CUDA graph" << std::endl;
    }

    return true;
}

void CudaGraphManager::evictLRU()
{
    if (mGraphCache.empty())
    {
        return;
    }

    auto oldest = std::min_element(mGraphCache.begin(), mGraphCache.end(),
        [](const auto& a, const auto& b) {
            return a.second->lastUsed < b.second->lastUsed;
        });

    if (mVerbose)
    {
        std::cout << "Evicting LRU graph: " << oldest->first << std::endl;
    }

    mGraphCache.erase(oldest);
}

void CudaGraphManager::clearCache()
{
    mGraphCache.clear();
}

size_t CudaGraphManager::calculateBufferSize(const nvinfer1::Dims& dims, nvinfer1::DataType dtype) const
{
    size_t elementSize = 0;
    switch (dtype)
    {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
        elementSize = 4;
        break;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
        elementSize = 2;
        break;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL:
        elementSize = 1;
        break;
    case nvinfer1::DataType::kINT64:
        elementSize = 8;
        break;
    case nvinfer1::DataType::kFP8:
        elementSize = 1;
        break;
    default:
        elementSize = 4;
        break;
    }

    size_t numElements = 1;
    for (int32_t i = 0; i < dims.nbDims; ++i)
    {
        numElements *= dims.d[i];
    }

    return numElements * elementSize;
}

// IncorrectCudaGraphUsage implementation (demonstrates the bug)

IncorrectCudaGraphUsage::IncorrectCudaGraphUsage(nvinfer1::ICudaEngine* engine)
    : mEngine(engine)
{
    mContext.reset(mEngine->createExecutionContext());
}

IncorrectCudaGraphUsage::~IncorrectCudaGraphUsage()
{
    if (mGraphExec)
    {
        cudaGraphExecDestroy(mGraphExec);
    }
    for (auto& pair : mDeviceBuffers)
    {
        cudaFree(pair.second);
    }
}

bool IncorrectCudaGraphUsage::execute(
    const std::map<std::string, nvinfer1::Dims>& inputShapes,
    const std::map<std::string, const void*>& inputData,
    std::map<std::string, void*>& outputData,
    cudaStream_t stream)
{
    // INCORRECT: Allocate new buffers each time (different addresses!)
    std::map<std::string, void*> currentBuffers;

    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* name = mEngine->getIOTensorName(i);
        nvinfer1::Dims dims;

        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            auto it = inputShapes.find(name);
            if (it != inputShapes.end())
            {
                dims = it->second;
                mContext->setInputShape(name, dims);
            }
        }
        else
        {
            dims = mContext->getTensorShape(name);
        }

        size_t size = 1;
        for (int32_t j = 0; j < dims.nbDims; ++j)
        {
            size *= dims.d[j];
        }
        size *= 4; // Assume float

        void* buffer = nullptr;
        cudaMalloc(&buffer, size);
        currentBuffers[name] = buffer;

        // INCORRECT: Setting tensor address AFTER graph capture has no effect!
        mContext->setTensorAddress(name, buffer);
    }

    // Capture graph only once (INCORRECT!)
    if (!mGraphCaptured)
    {
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        mContext->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&mGraphExec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        mGraphCaptured = true;

        std::cout << "WARNING: Graph captured with initial tensor addresses!" << std::endl;
    }

    // Copy input data
    for (const auto& input : inputData)
    {
        cudaMemcpyAsync(currentBuffers[input.first], input.second,
                       1024, cudaMemcpyHostToDevice, stream); // Simplified size
    }

    // INCORRECT: Launch graph with different tensor addresses than captured!
    // The graph will still use the OLD addresses from when it was captured!
    cudaGraphLaunch(mGraphExec, stream);

    // Copy output data
    for (auto& output : outputData)
    {
        cudaMemcpyAsync(output.second, currentBuffers[output.first],
                       1024, cudaMemcpyDeviceToHost, stream); // Simplified size
    }

    cudaStreamSynchronize(stream);

    // Clean up current buffers
    for (auto& pair : currentBuffers)
    {
        cudaFree(pair.second);
    }

    return true;
}

} // namespace sample
