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
#include <chrono>
#include <cstdio>
#include <sstream>

#define CUDA_CHECK(call)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t err = call;                                                                                        \
        if (err != cudaSuccess)                                                                                        \
        {                                                                                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));                \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

#define CUDA_CHECK_VOID(call)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t err = call;                                                                                        \
        if (err != cudaSuccess)                                                                                        \
        {                                                                                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));                \
        }                                                                                                              \
    } while (0)

namespace sample {

CudaGraphManager::CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCachedGraphs)
    : mEngine(engine)
    , mMaxCachedGraphs(maxCachedGraphs)
{
    // Create default stream if needed
    CUDA_CHECK_VOID(cudaStreamCreate(&mDefaultStream));
    mOwnsDefaultStream = true;
}

CudaGraphManager::~CudaGraphManager()
{
    clearAllGraphs();
    
    if (mOwnsDefaultStream && mDefaultStream)
    {
        CUDA_CHECK_VOID(cudaStreamDestroy(mDefaultStream));
    }
}

std::string CudaGraphManager::generatePatternKey(const std::map<std::string, nvinfer1::Dims>& inputShapes) const
{
    std::stringstream ss;
    
    for (const auto& pair : inputShapes)
    {
        ss << pair.first << "_";
        const auto& dims = pair.second;
        for (int i = 0; i < dims.nbDims; ++i)
        {
            ss << dims.d[i];
            if (i < dims.nbDims - 1)
                ss << "x";
        }
        ss << "_";
    }
    
    return ss.str();
}

size_t CudaGraphManager::calculateBufferSize(const nvinfer1::Dims& dims, nvinfer1::DataType dataType) const
{
    size_t size = 1;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        size *= dims.d[i];
    }
    
    switch (dataType)
    {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
        return size * 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
        return size * 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL:
        return size * 1;
    case nvinfer1::DataType::kINT64:
        return size * 8;
    case nvinfer1::DataType::kFP8:
        return size * 1;
    default:
        return size * 4; // Default to 4 bytes
    }
}

bool CudaGraphManager::allocateBuffers(GraphData& graphData, const std::map<std::string, nvinfer1::Dims>& inputShapes)
{
    // Allocate buffers for all I/O tensors
    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* tensorName = mEngine->getIOTensorName(i);
        nvinfer1::Dims dims;
        
        // Use provided shape for inputs, get shape from context for outputs
        auto it = inputShapes.find(tensorName);
        if (it != inputShapes.end())
        {
            dims = it->second;
        }
        else
        {
            dims = graphData.context->getTensorShape(tensorName);
        }
        
        nvinfer1::DataType dataType = mEngine->getTensorDataType(tensorName);
        size_t bufferSize = calculateBufferSize(dims, dataType);
        
        void* deviceBuffer = nullptr;
        CUDA_CHECK(cudaMalloc(&deviceBuffer, bufferSize));
        CUDA_CHECK(cudaMemset(deviceBuffer, 0, bufferSize));
        
        graphData.deviceBuffers[tensorName] = deviceBuffer;
        graphData.bufferSizes[tensorName] = bufferSize;
        graphData.shapes[tensorName] = dims;
        
        if (mVerbose)
        {
            printf("[CudaGraphManager] Allocated %zu bytes for tensor '%s'\n", bufferSize, tensorName);
        }
    }
    
    return true;
}

void CudaGraphManager::freeBuffers(GraphData& graphData)
{
    for (auto& pair : graphData.deviceBuffers)
    {
        if (pair.second)
        {
            CUDA_CHECK_VOID(cudaFree(pair.second));
        }
    }
    graphData.deviceBuffers.clear();
    graphData.bufferSizes.clear();
}

CudaGraphManager::GraphData* CudaGraphManager::createGraph(
    const std::string& patternKey,
    const std::map<std::string, nvinfer1::Dims>& inputShapes,
    cudaStream_t stream)
{
    if (mVerbose)
    {
        printf("[CudaGraphManager] Creating new CUDA graph for pattern: %s\n", patternKey.c_str());
    }
    
    // Check if we need to evict an old graph
    if (mMaxCachedGraphs > 0 && mGraphCache.size() >= mMaxCachedGraphs)
    {
        evictLRUGraph();
    }
    
    // Create new GraphData
    auto graphData = std::make_unique<GraphData>();
    graphData->context = mEngine->createExecutionContext();
    if (!graphData->context)
    {
        fprintf(stderr, "[CudaGraphManager] Failed to create execution context\n");
        return nullptr;
    }
    
    // Set input shapes
    for (const auto& pair : inputShapes)
    {
        if (!graphData->context->setInputShape(pair.first.c_str(), pair.second))
        {
            fprintf(stderr, "[CudaGraphManager] Failed to set input shape for '%s'\n", pair.first.c_str());
            return nullptr;
        }
    }
    
    // Verify all input dimensions are specified
    if (!graphData->context->allInputDimensionsSpecified())
    {
        fprintf(stderr, "[CudaGraphManager] Not all input dimensions are specified\n");
        return nullptr;
    }
    
    // Allocate buffers
    if (!allocateBuffers(*graphData, inputShapes))
    {
        fprintf(stderr, "[CudaGraphManager] Failed to allocate buffers\n");
        return nullptr;
    }
    
    // Set tensor addresses BEFORE capturing the graph
    for (const auto& pair : graphData->deviceBuffers)
    {
        if (!graphData->context->setTensorAddress(pair.first.c_str(), pair.second))
        {
            fprintf(stderr, "[CudaGraphManager] Failed to set tensor address for '%s'\n", pair.first.c_str());
            return nullptr;
        }
    }
    
    // Warm up - important for cuBLAS/cuDNN initialization
    if (mVerbose)
    {
        printf("[CudaGraphManager] Warming up context...\n");
    }
    
    if (!graphData->context->enqueueV3(stream))
    {
        fprintf(stderr, "[CudaGraphManager] Warm-up enqueue failed\n");
        return nullptr;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Capture the CUDA graph
    if (mVerbose)
    {
        printf("[CudaGraphManager] Capturing CUDA graph...\n");
    }
    
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    
    if (!graphData->context->enqueueV3(stream))
    {
        fprintf(stderr, "[CudaGraphManager] Enqueue during capture failed\n");
        cudaStreamEndCapture(stream, &graphData->graph); // End capture even on failure
        return nullptr;
    }
    
    CUDA_CHECK(cudaStreamEndCapture(stream, &graphData->graph));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Instantiate the graph
    CUDA_CHECK(cudaGraphInstantiate(&graphData->graphExec, graphData->graph, nullptr, nullptr, 0));
    
    graphData->lastUsedTimestamp = getCurrentTimestamp();
    
    if (mVerbose)
    {
        printf("[CudaGraphManager] CUDA graph created successfully\n");
    }
    
    // Store in cache
    GraphData* result = graphData.get();
    mGraphCache[patternKey] = std::move(graphData);
    
    return result;
}

bool CudaGraphManager::infer(
    const std::map<std::string, nvinfer1::Dims>& inputShapes,
    const std::map<std::string, void*>& inputData,
    std::map<std::string, void*>& outputData,
    cudaStream_t stream)
{
    if (!stream)
    {
        stream = mDefaultStream;
    }
    
    // Generate pattern key
    std::string patternKey = generatePatternKey(inputShapes);
    
    // Get or create graph for this pattern
    GraphData* graphData = nullptr;
    auto it = mGraphCache.find(patternKey);
    
    if (it != mGraphCache.end())
    {
        if (mVerbose)
        {
            printf("[CudaGraphManager] Reusing cached CUDA graph for pattern: %s\n", patternKey.c_str());
        }
        graphData = it->second.get();
        graphData->lastUsedTimestamp = getCurrentTimestamp();
    }
    else
    {
        graphData = createGraph(patternKey, inputShapes, stream);
        if (!graphData)
        {
            fprintf(stderr, "[CudaGraphManager] Failed to create graph for pattern: %s\n", patternKey.c_str());
            return false;
        }
    }
    
    // Copy input data to device buffers
    for (const auto& pair : inputData)
    {
        const std::string& tensorName = pair.first;
        void* hostData = pair.second;
        
        auto bufferIt = graphData->deviceBuffers.find(tensorName);
        if (bufferIt == graphData->deviceBuffers.end())
        {
            fprintf(stderr, "[CudaGraphManager] Tensor '%s' not found in buffers\n", tensorName.c_str());
            return false;
        }
        
        size_t bufferSize = graphData->bufferSizes[tensorName];
        CUDA_CHECK(cudaMemcpyAsync(bufferIt->second, hostData, bufferSize, cudaMemcpyHostToDevice, stream));
    }
    
    // Launch the CUDA graph
    CUDA_CHECK(cudaGraphLaunch(graphData->graphExec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    // Copy output data back to host
    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* tensorName = mEngine->getIOTensorName(i);
        
        if (mEngine->getTensorIOMode(tensorName) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            auto bufferIt = graphData->deviceBuffers.find(tensorName);
            if (bufferIt != graphData->deviceBuffers.end())
            {
                size_t bufferSize = graphData->bufferSizes[tensorName];
                
                // Allocate host buffer if not provided
                if (outputData.find(tensorName) == outputData.end())
                {
                    outputData[tensorName] = malloc(bufferSize);
                }
                
                CUDA_CHECK(cudaMemcpyAsync(
                    outputData[tensorName], bufferIt->second, bufferSize, cudaMemcpyDeviceToHost, stream));
            }
        }
    }
    
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    return true;
}

void CudaGraphManager::invalidateGraph(const std::string& patternKey)
{
    auto it = mGraphCache.find(patternKey);
    if (it != mGraphCache.end())
    {
        if (mVerbose)
        {
            printf("[CudaGraphManager] Invalidating graph for pattern: %s\n", patternKey.c_str());
        }
        
        auto& graphData = it->second;
        
        if (graphData->graphExec)
        {
            CUDA_CHECK_VOID(cudaGraphExecDestroy(graphData->graphExec));
        }
        if (graphData->graph)
        {
            CUDA_CHECK_VOID(cudaGraphDestroy(graphData->graph));
        }
        if (graphData->context)
        {
            delete graphData->context;
        }
        
        freeBuffers(*graphData);
        
        mGraphCache.erase(it);
    }
}

void CudaGraphManager::clearAllGraphs()
{
    if (mVerbose)
    {
        printf("[CudaGraphManager] Clearing all cached graphs\n");
    }
    
    for (auto& pair : mGraphCache)
    {
        auto& graphData = pair.second;
        
        if (graphData->graphExec)
        {
            CUDA_CHECK_VOID(cudaGraphExecDestroy(graphData->graphExec));
        }
        if (graphData->graph)
        {
            CUDA_CHECK_VOID(cudaGraphDestroy(graphData->graph));
        }
        if (graphData->context)
        {
            delete graphData->context;
        }
        
        freeBuffers(*graphData);
    }
    
    mGraphCache.clear();
}

void CudaGraphManager::evictLRUGraph()
{
    if (mGraphCache.empty())
    {
        return;
    }
    
    // Find least recently used graph
    auto lruIt = mGraphCache.begin();
    uint64_t minTimestamp = lruIt->second->lastUsedTimestamp;
    
    for (auto it = mGraphCache.begin(); it != mGraphCache.end(); ++it)
    {
        if (it->second->lastUsedTimestamp < minTimestamp)
        {
            minTimestamp = it->second->lastUsedTimestamp;
            lruIt = it;
        }
    }
    
    if (mVerbose)
    {
        printf("[CudaGraphManager] Evicting LRU graph: %s\n", lruIt->first.c_str());
    }
    
    invalidateGraph(lruIt->first);
}

uint64_t CudaGraphManager::getCurrentTimestamp() const
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace sample
