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

#ifndef CUDA_GRAPH_MANAGER_H
#define CUDA_GRAPH_MANAGER_H

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sample
{

//!
//! \brief Manages CUDA graphs for TensorRT inference with multiple input patterns
//!
//! This class demonstrates the correct way to handle CUDA graphs when dealing with
//! multiple input patterns (different shapes or batch sizes). Each unique pattern
//! gets its own CUDA graph to avoid the issue described in GitHub Issue #4651.
//!
class CudaGraphManager
{
public:
    //!
    //! \brief Pattern identifier based on input shapes
    //!
    struct PatternKey
    {
        std::map<std::string, nvinfer1::Dims> tensorShapes;
        
        bool operator<(const PatternKey& other) const
        {
            return tensorShapes < other.tensorShapes;
        }
        
        std::string toString() const;
    };
    
    //!
    //! \brief Context for a specific pattern
    //!
    struct PatternContext
    {
        cudaGraphExec_t graphExec{nullptr};
        std::map<std::string, void*> deviceBuffers;
        std::map<std::string, size_t> bufferSizes;
        PatternKey key;
        
        ~PatternContext()
        {
            if (graphExec)
            {
                cudaGraphExecDestroy(graphExec);
            }
            for (auto& buffer : deviceBuffers)
            {
                if (buffer.second)
                {
                    cudaFree(buffer.second);
                }
            }
        }
    };
    
    //!
    //! \brief Constructor
    //!
    //! \param engine The TensorRT engine to use
    //! \param maxCachedGraphs Maximum number of graphs to cache (0 = unlimited)
    //!
    CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCachedGraphs = 10);
    
    //!
    //! \brief Destructor
    //!
    ~CudaGraphManager();
    
    //!
    //! \brief Execute inference with CUDA graph for the given input pattern
    //!
    //! This method will:
    //! 1. Check if a graph exists for this pattern
    //! 2. If not, create a new execution context and capture a graph
    //! 3. Copy input data to the fixed buffers
    //! 4. Launch the CUDA graph
    //! 5. Copy output data from the fixed buffers
    //!
    //! \param inputs Map of tensor names to input data pointers
    //! \param outputs Map of tensor names to output data pointers
    //! \param shapes Map of tensor names to their shapes
    //! \param stream CUDA stream to use for execution
    //!
    //! \return True if successful, false otherwise
    //!
    bool execute(
        const std::map<std::string, const void*>& inputs,
        const std::map<std::string, void*>& outputs,
        const std::map<std::string, nvinfer1::Dims>& shapes,
        cudaStream_t stream);
    
    //!
    //! \brief Get the number of cached graphs
    //!
    size_t getNumCachedGraphs() const { return mPatternContexts.size(); }
    
    //!
    //! \brief Clear all cached graphs
    //!
    void clearCache();
    
    //!
    //! \brief Enable/disable verbose logging
    //!
    void setVerbose(bool verbose) { mVerbose = verbose; }

private:
    //!
    //! \brief Get or create a pattern context for the given shapes
    //!
    PatternContext* getOrCreateContext(const PatternKey& key, cudaStream_t stream);
    
    //!
    //! \brief Capture a CUDA graph for the given context
    //!
    bool captureGraph(PatternContext* ctx, nvinfer1::IExecutionContext* execContext, cudaStream_t stream);
    
    //!
    //! \brief Allocate device buffers for the given shapes
    //!
    bool allocateBuffers(PatternContext* ctx, const PatternKey& key);
    
    //!
    //! \brief Evict least recently used graph if cache is full
    //!
    void evictLRU();
    
    //!
    //! \brief Calculate buffer size for a tensor
    //!
    size_t calculateBufferSize(const nvinfer1::Dims& dims, nvinfer1::DataType dtype) const;

private:
    nvinfer1::ICudaEngine* mEngine;
    std::map<PatternKey, std::unique_ptr<PatternContext>> mPatternContexts;
    std::map<PatternKey, std::unique_ptr<nvinfer1::IExecutionContext>> mExecutionContexts;
    size_t mMaxCachedGraphs;
    bool mVerbose{false};
};

//!
//! \brief Helper class to demonstrate the INCORRECT way (for comparison)
//!
//! This class shows what NOT to do - it reuses the same CUDA graph with
//! different tensor addresses, which causes the issue in GitHub Issue #4651.
//!
class IncorrectCudaGraphUsage
{
public:
    IncorrectCudaGraphUsage(nvinfer1::ICudaEngine* engine);
    ~IncorrectCudaGraphUsage();
    
    //!
    //! \brief Execute inference (INCORRECTLY - for demonstration only)
    //!
    //! This will produce incorrect results when input patterns change!
    //!
    bool execute(
        const std::map<std::string, const void*>& inputs,
        const std::map<std::string, void*>& outputs,
        const std::map<std::string, nvinfer1::Dims>& shapes,
        cudaStream_t stream);

private:
    nvinfer1::ICudaEngine* mEngine;
    nvinfer1::IExecutionContext* mContext;
    cudaGraphExec_t mGraphExec{nullptr};
    std::map<std::string, void*> mDeviceBuffers;
    bool mGraphCaptured{false};
};

} // namespace sample

#endif // CUDA_GRAPH_MANAGER_H
