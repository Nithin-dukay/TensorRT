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
#include <iostream>
#include <sstream>

namespace sample
{

std::string CudaGraphManager::PatternKey::toString() const
{
    std::ostringstream oss;
    for (const auto& pair : tensorShapes)
    {
        oss << pair.first << ":";
        for (int i = 0; i < pair.second.nbDims; ++i)
        {
            oss << pair.second.d[i];
            if (i < pair.second.nbDims - 1) oss << "x";
        }
        oss << ";";
    }
    return oss.str();
}

CudaGraphManager::CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCachedGraphs)
    : mEngine(engine)
    , mMaxCachedGraphs(maxCachedGraphs)
{
    if (!mEngine)
    {
        throw std::runtime_error("Engine cannot be null");
    }
}

CudaGraphManager::~CudaGraphManager()
{
    clearCache();
}

bool CudaGraphManager::execute(
    const std::map<std::string, const void*>& inputs,
    const std::map<std::string, void*>& outputs,
    const std::map<std::string, nvinfer1::Dims>& shapes,
    cudaStream_t stream)
{
    // Create pattern key from shapes
    PatternKey key;
    key.tensorShapes = shapes;
    
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Executing pattern: " << key.toString() << std::endl;
    }
    
    // Get or create context for this pattern
    PatternContext* ctx = getOrCreateContext(key, stream);
    if (!ctx)
    {
        std::cerr << "[CudaGraphManager] Failed to get or create context" << std::endl;
        return false;
    }
    
    // Copy input data to fixed buffers
    for (const auto& input : inputs)
    {
        const std::string& name = input.first;
        const void* hostData = input.second;
        
        if (ctx->deviceBuffers.find(name) == ctx->deviceBuffers.end())
        {
            std::cerr << "[CudaGraphManager] Buffer not found for input: " << name << std::endl;
            return false;
        }
        
        void* deviceBuffer = ctx->deviceBuffers[name];
        size_t size = ctx->bufferSizes[name];
        
        cudaError_t err = cudaMemcpyAsync(deviceBuffer, hostData, size, 
                                          cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess)
        {
            std::cerr << "[CudaGraphManager] Failed to copy input " << name 
                      << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    
    // Launch the CUDA graph
    cudaError_t err = cudaGraphLaunch(ctx->graphExec, stream);
    if (err != cudaSuccess)
    {
        std::cerr << "[CudaGraphManager] Failed to launch graph: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Copy output data from fixed buffers
    for (const auto& output : outputs)
    {
        const std::string& name = output.first;
        void* hostData = output.second;
        
        if (ctx->deviceBuffers.find(name) == ctx->deviceBuffers.end())
        {
            std::cerr << "[CudaGraphManager] Buffer not found for output: " << name << std::endl;
            return false;
        }
        
        void* deviceBuffer = ctx->deviceBuffers[name];
        size_t size = ctx->bufferSizes[name];
        
        err = cudaMemcpyAsync(hostData, deviceBuffer, size, 
                             cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess)
        {
            std::cerr << "[CudaGraphManager] Failed to copy output " << name 
                      << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    
    return true;
}

CudaGraphManager::PatternContext* CudaGraphManager::getOrCreateContext(
    const PatternKey& key, cudaStream_t stream)
{
    // Check if context already exists
    auto it = mPatternContexts.find(key);
    if (it != mPatternContexts.end())
    {
        if (mVerbose)
        {
            std::cout << "[CudaGraphManager] Using cached graph for pattern: " 
                      << key.toString() << std::endl;
        }
        return it->second.get();
    }
    
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Creating new graph for pattern: " 
                  << key.toString() << std::endl;
    }
    
    // Evict LRU if cache is full
    if (mMaxCachedGraphs > 0 && mPatternContexts.size() >= mMaxCachedGraphs)
    {
        evictLRU();
    }
    
    // Create new context
    auto ctx = std::make_unique<PatternContext>();
    ctx->key = key;
    
    // Allocate buffers
    if (!allocateBuffers(ctx.get(), key))
    {
        std::cerr << "[CudaGraphManager] Failed to allocate buffers" << std::endl;
        return nullptr;
    }
    
    // Create execution context
    auto execContext = std::unique_ptr<nvinfer1::IExecutionContext>(
        mEngine->createExecutionContext());
    if (!execContext)
    {
        std::cerr << "[CudaGraphManager] Failed to create execution context" << std::endl;
        return nullptr;
    }
    
    // Set input shapes
    for (const auto& shape : key.tensorShapes)
    {
        if (!execContext->setInputShape(shape.first.c_str(), shape.second))
        {
            std::cerr << "[CudaGraphManager] Failed to set input shape for " 
                      << shape.first << std::endl;
            return nullptr;
        }
    }
    
    // Set tensor addresses
    for (const auto& buffer : ctx->deviceBuffers)
    {
        if (!execContext->setTensorAddress(buffer.first.c_str(), buffer.second))
        {
            std::cerr << "[CudaGraphManager] Failed to set tensor address for " 
                      << buffer.first << std::endl;
            return nullptr;
        }
    }
    
    // Capture graph
    if (!captureGraph(ctx.get(), execContext.get(), stream))
    {
        std::cerr << "[CudaGraphManager] Failed to capture graph" << std::endl;
        return nullptr;
    }
    
    // Store context
    PatternContext* ctxPtr = ctx.get();
    mPatternContexts[key] = std::move(ctx);
    mExecutionContexts[key] = std::move(execContext);
    
    return ctxPtr;
}

bool CudaGraphManager::captureGraph(
    PatternContext* ctx, nvinfer1::IExecutionContext* execContext, cudaStream_t stream)
{
    // Warm-up: Execute once to initialize internal state (cuBLAS, cuDNN, etc.)
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Warming up before graph capture..." << std::endl;
    }
    
    if (!execContext->enqueueV3(stream))
    {
        std::cerr << "[CudaGraphManager] Warm-up enqueue failed" << std::endl;
        return false;
    }
    
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess)
    {
        std::cerr << "[CudaGraphManager] Stream synchronization failed: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Begin graph capture
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Capturing CUDA graph..." << std::endl;
    }
    
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess)
    {
        std::cerr << "[CudaGraphManager] Failed to begin capture: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Execute inference (this will be captured)
    if (!execContext->enqueueV3(stream))
    {
        std::cerr << "[CudaGraphManager] Enqueue during capture failed" << std::endl;
        cudaStreamEndCapture(stream, nullptr);
        return false;
    }
    
    // End graph capture
    cudaGraph_t graph;
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess)
    {
        std::cerr << "[CudaGraphManager] Failed to end capture: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Instantiate graph
    err = cudaGraphInstantiate(&ctx->graphExec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    
    if (err != cudaSuccess)
    {
        std::cerr << "[CudaGraphManager] Failed to instantiate graph: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Graph captured successfully" << std::endl;
    }
    
    return true;
}

bool CudaGraphManager::allocateBuffers(PatternContext* ctx, const PatternKey& key)
{
    for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
    {
        const char* tensorName = mEngine->getIOTensorName(i);
        std::string name(tensorName);
        
        // Get shape for this tensor
        nvinfer1::Dims dims;
        auto shapeIt = key.tensorShapes.find(name);
        if (shapeIt != key.tensorShapes.end())
        {
            dims = shapeIt->second;
        }
        else
        {
            dims = mEngine->getTensorShape(tensorName);
        }
        
        // Calculate buffer size
        nvinfer1::DataType dtype = mEngine->getTensorDataType(tensorName);
        size_t size = calculateBufferSize(dims, dtype);
        
        // Allocate device buffer
        void* deviceBuffer = nullptr;
        cudaError_t err = cudaMalloc(&deviceBuffer, size);
        if (err != cudaSuccess)
        {
            std::cerr << "[CudaGraphManager] Failed to allocate buffer for " << name 
                      << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }
        
        ctx->deviceBuffers[name] = deviceBuffer;
        ctx->bufferSizes[name] = size;
        
        if (mVerbose)
        {
            std::cout << "[CudaGraphManager] Allocated " << size << " bytes for " 
                      << name << std::endl;
        }
    }
    
    return true;
}

void CudaGraphManager::evictLRU()
{
    // For simplicity, just evict the first entry
    // In production, implement proper LRU tracking
    if (!mPatternContexts.empty())
    {
        auto it = mPatternContexts.begin();
        if (mVerbose)
        {
            std::cout << "[CudaGraphManager] Evicting graph for pattern: " 
                      << it->first.toString() << std::endl;
        }
        mExecutionContexts.erase(it->first);
        mPatternContexts.erase(it);
    }
}

size_t CudaGraphManager::calculateBufferSize(
    const nvinfer1::Dims& dims, nvinfer1::DataType dtype) const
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
    }
    
    size_t numElements = 1;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        numElements *= dims.d[i];
    }
    
    return numElements * elementSize;
}

void CudaGraphManager::clearCache()
{
    if (mVerbose)
    {
        std::cout << "[CudaGraphManager] Clearing cache (" 
                  << mPatternContexts.size() << " graphs)" << std::endl;
    }
    mPatternContexts.clear();
    mExecutionContexts.clear();
}

// IncorrectCudaGraphUsage implementation (for demonstration)

IncorrectCudaGraphUsage::IncorrectCudaGraphUsage(nvinfer1::ICudaEngine* engine)
    : mEngine(engine)
{
    mContext = mEngine->createExecutionContext();
}

IncorrectCudaGraphUsage::~IncorrectCudaGraphUsage()
{
    if (mGraphExec)
    {
        cudaGraphExecDestroy(mGraphExec);
    }
    for (auto& buffer : mDeviceBuffers)
    {
        if (buffer.second)
        {
            cudaFree(buffer.second);
        }
    }
    delete mContext;
}

bool IncorrectCudaGraphUsage::execute(
    const std::map<std::string, const void*>& inputs,
    const std::map<std::string, void*>& outputs,
    const std::map<std::string, nvinfer1::Dims>& shapes,
    cudaStream_t stream)
{
    // INCORRECT: Capture graph only once, then try to reuse with different addresses
    if (!mGraphCaptured)
    {
        std::cout << "[IncorrectUsage] Capturing graph (ONCE ONLY - THIS IS THE BUG!)" << std::endl;
        
        // Allocate buffers for first pattern
        for (const auto& shape : shapes)
        {
            nvinfer1::DataType dtype = mEngine->getTensorDataType(shape.first.c_str());
            size_t size = 1;
            for (int i = 0; i < shape.second.nbDims; ++i)
            {
                size *= shape.second.d[i];
            }
            size *= 4; // Assume float for simplicity
            
            void* buffer;
            cudaMalloc(&buffer, size);
            mDeviceBuffers[shape.first] = buffer;
            mContext->setTensorAddress(shape.first.c_str(), buffer);
        }
        
        // Capture graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        mContext->enqueueV3(stream);
        cudaGraph_t graph;
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&mGraphExec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        
        mGraphCaptured = true;
    }
    
    // INCORRECT: Try to update tensor addresses (this has NO effect on captured graph!)
    std::cout << "[IncorrectUsage] Attempting to update addresses (THIS DOESN'T WORK!)" << std::endl;
    for (const auto& shape : shapes)
    {
        mContext->setInputShape(shape.first.c_str(), shape.second);
        // This setTensorAddress call is IGNORED by the captured graph!
        mContext->setTensorAddress(shape.first.c_str(), mDeviceBuffers[shape.first]);
    }
    
    // Copy inputs
    for (const auto& input : inputs)
    {
        cudaMemcpyAsync(mDeviceBuffers[input.first], input.second, 
                       1024, cudaMemcpyHostToDevice, stream); // Simplified
    }
    
    // Launch graph (will use ORIGINAL addresses from capture!)
    cudaGraphLaunch(mGraphExec, stream);
    
    // Copy outputs
    for (const auto& output : outputs)
    {
        cudaMemcpyAsync(output.second, mDeviceBuffers[output.first],
                       1024, cudaMemcpyDeviceToHost, stream); // Simplified
    }
    
    return true;
}

} // namespace sample
