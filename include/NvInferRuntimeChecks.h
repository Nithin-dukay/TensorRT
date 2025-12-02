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

#ifndef NV_INFER_RUNTIME_CHECKS_H
#define NV_INFER_RUNTIME_CHECKS_H

#include "NvInferRuntime.h"
#include <map>
#include <string>
#include <iostream>

namespace nvinfer1
{
namespace utils
{

//!
//! \class CudaGraphValidator
//!
//! \brief Helper class to validate CUDA graph usage with TensorRT
//!
//! This class helps detect common mistakes when using CUDA graphs with TensorRT,
//! particularly the issue where tensor addresses are changed after graph capture.
//!
//! Usage:
//! \code
//! CudaGraphValidator validator(context);
//! 
//! // Set tensor addresses
//! context->setTensorAddress("input", inputBuffer);
//! context->setTensorAddress("output", outputBuffer);
//! 
//! // Capture addresses before graph capture
//! validator.captureAddresses();
//! 
//! // Capture CUDA graph
//! cudaStreamBeginCapture(stream, ...);
//! context->enqueueV3(stream);
//! cudaStreamEndCapture(stream, &graph);
//! 
//! // Mark graph as captured
//! validator.markGraphCaptured();
//! 
//! // Later, before launching graph
//! if (!validator.validateAddresses()) {
//!     // Addresses have changed! Need to recapture graph
//! }
//! \endcode
//!
class CudaGraphValidator
{
public:
    //!
    //! \brief Constructor
    //!
    //! \param context The execution context to validate
    //! \param enableWarnings If true, print warnings to stderr when issues are detected
    //!
    explicit CudaGraphValidator(IExecutionContext* context, bool enableWarnings = true)
        : mContext(context)
        , mEnableWarnings(enableWarnings)
        , mGraphCaptured(false)
    {
    }

    //!
    //! \brief Capture current tensor addresses
    //!
    //! Call this after setting all tensor addresses and before capturing the CUDA graph.
    //!
    void captureAddresses()
    {
        mCapturedAddresses.clear();
        
        const ICudaEngine& engine = mContext->getEngine();
        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            const char* name = engine.getIOTensorName(i);
            void const* addr = mContext->getTensorAddress(name);
            mCapturedAddresses[name] = const_cast<void*>(addr);
        }
    }

    //!
    //! \brief Mark that a CUDA graph has been captured
    //!
    //! Call this after successfully capturing and instantiating a CUDA graph.
    //!
    void markGraphCaptured()
    {
        mGraphCaptured = true;
    }

    //!
    //! \brief Validate that tensor addresses haven't changed since capture
    //!
    //! \return True if addresses are still valid, false if they have changed
    //!
    //! Call this before launching a CUDA graph to ensure tensor addresses
    //! haven't been modified since the graph was captured.
    //!
    bool validateAddresses() const
    {
        if (!mGraphCaptured)
        {
            if (mEnableWarnings)
            {
                std::cerr << "[CudaGraphValidator] WARNING: Graph not marked as captured. "
                          << "Call markGraphCaptured() after graph capture." << std::endl;
            }
            return true; // Not an error, just not captured yet
        }

        bool valid = true;
        const ICudaEngine& engine = mContext->getEngine();
        
        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            const char* name = engine.getIOTensorName(i);
            void const* currentAddr = mContext->getTensorAddress(name);
            
            auto it = mCapturedAddresses.find(name);
            if (it == mCapturedAddresses.end())
            {
                if (mEnableWarnings)
                {
                    std::cerr << "[CudaGraphValidator] WARNING: Tensor '" << name 
                              << "' was not present during graph capture." << std::endl;
                }
                valid = false;
                continue;
            }

            if (currentAddr != it->second)
            {
                if (mEnableWarnings)
                {
                    std::cerr << "[CudaGraphValidator] ERROR: Tensor address changed for '" << name << "'!" << std::endl;
                    std::cerr << "  Captured address: " << it->second << std::endl;
                    std::cerr << "  Current address:  " << currentAddr << std::endl;
                    std::cerr << "  This will cause the CUDA graph to use stale data!" << std::endl;
                    std::cerr << "  Solution: Create a separate CUDA graph for each unique set of tensor addresses." << std::endl;
                }
                valid = false;
            }
        }

        return valid;
    }

    //!
    //! \brief Reset the validator state
    //!
    //! Call this when you want to capture a new graph with different addresses.
    //!
    void reset()
    {
        mCapturedAddresses.clear();
        mGraphCaptured = false;
    }

    //!
    //! \brief Get the captured address for a tensor
    //!
    //! \param tensorName The name of the tensor
    //! \return The captured address, or nullptr if not found
    //!
    void* getCapturedAddress(const char* tensorName) const
    {
        auto it = mCapturedAddresses.find(tensorName);
        return (it != mCapturedAddresses.end()) ? it->second : nullptr;
    }

    //!
    //! \brief Check if a graph has been captured
    //!
    bool isGraphCaptured() const
    {
        return mGraphCaptured;
    }

    //!
    //! \brief Enable or disable warnings
    //!
    void setEnableWarnings(bool enable)
    {
        mEnableWarnings = enable;
    }

private:
    IExecutionContext* mContext;
    std::map<std::string, void*> mCapturedAddresses;
    bool mEnableWarnings;
    bool mGraphCaptured;
};

//!
//! \brief Helper function to check if CUDA graph capture is in progress
//!
//! \param stream The CUDA stream to check
//! \return True if graph capture is in progress on this stream
//!
inline bool isGraphCaptureInProgress(cudaStream_t stream)
{
    cudaStreamCaptureStatus status;
    cudaError_t err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess)
    {
        return false;
    }
    return status == cudaStreamCaptureStatusActive;
}

//!
//! \brief Helper function to validate execution context before graph capture
//!
//! \param context The execution context to validate
//! \param stream The CUDA stream that will be used for capture
//! \return True if the context is ready for graph capture
//!
inline bool validateContextForGraphCapture(IExecutionContext* context, cudaStream_t stream)
{
    if (!context)
    {
        std::cerr << "[validateContextForGraphCapture] ERROR: Context is null" << std::endl;
        return false;
    }

    const ICudaEngine& engine = context->getEngine();
    bool valid = true;

    // Check that all input shapes are specified
    for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
    {
        const char* name = engine.getIOTensorName(i);
        
        if (engine.getTensorIOMode(name) == TensorIOMode::kINPUT)
        {
            Dims shape = context->getTensorShape(name);
            
            // Check for unspecified dimensions (-1)
            for (int32_t j = 0; j < shape.nbDims; ++j)
            {
                if (shape.d[j] == -1)
                {
                    std::cerr << "[validateContextForGraphCapture] ERROR: Input tensor '" << name 
                              << "' has unspecified dimension at index " << j << std::endl;
                    std::cerr << "  Call setInputShape() before capturing CUDA graph." << std::endl;
                    valid = false;
                }
            }
        }

        // Check that tensor addresses are set
        void const* addr = context->getTensorAddress(name);
        if (!addr)
        {
            std::cerr << "[validateContextForGraphCapture] ERROR: Tensor '" << name 
                      << "' has no address set." << std::endl;
            std::cerr << "  Call setTensorAddress() before capturing CUDA graph." << std::endl;
            valid = false;
        }
    }

    // Check that we're not already capturing
    if (isGraphCaptureInProgress(stream))
    {
        std::cerr << "[validateContextForGraphCapture] ERROR: Graph capture already in progress on this stream" << std::endl;
        valid = false;
    }

    return valid;
}

//!
//! \brief RAII helper for CUDA graph capture with validation
//!
//! Usage:
//! \code
//! CudaGraphCaptureGuard guard(context, stream);
//! if (guard.beginCapture()) {
//!     context->enqueueV3(stream);
//!     cudaGraph_t graph = guard.endCapture();
//!     // Use graph...
//! }
//! \endcode
//!
class CudaGraphCaptureGuard
{
public:
    CudaGraphCaptureGuard(IExecutionContext* context, cudaStream_t stream)
        : mContext(context)
        , mStream(stream)
        , mValidator(context)
        , mCaptureStarted(false)
    {
    }

    ~CudaGraphCaptureGuard()
    {
        if (mCaptureStarted)
        {
            // If capture was started but not ended, try to end it
            cudaGraph_t graph;
            cudaStreamEndCapture(mStream, &graph);
            if (graph)
            {
                cudaGraphDestroy(graph);
            }
        }
    }

    //!
    //! \brief Begin CUDA graph capture with validation
    //!
    //! \return True if capture started successfully
    //!
    bool beginCapture()
    {
        // Validate context
        if (!validateContextForGraphCapture(mContext, mStream))
        {
            return false;
        }

        // Capture current addresses
        mValidator.captureAddresses();

        // Warm-up: Execute once to initialize internal state
        if (!mContext->enqueueV3(mStream))
        {
            std::cerr << "[CudaGraphCaptureGuard] ERROR: Warm-up enqueue failed" << std::endl;
            return false;
        }
        cudaStreamSynchronize(mStream);

        // Begin capture
        cudaError_t err = cudaStreamBeginCapture(mStream, cudaStreamCaptureModeGlobal);
        if (err != cudaSuccess)
        {
            std::cerr << "[CudaGraphCaptureGuard] ERROR: Failed to begin capture: " 
                      << cudaGetErrorString(err) << std::endl;
            return false;
        }

        mCaptureStarted = true;
        return true;
    }

    //!
    //! \brief End CUDA graph capture
    //!
    //! \return The captured graph, or nullptr on error
    //!
    cudaGraph_t endCapture()
    {
        if (!mCaptureStarted)
        {
            std::cerr << "[CudaGraphCaptureGuard] ERROR: Capture not started" << std::endl;
            return nullptr;
        }

        cudaGraph_t graph;
        cudaError_t err = cudaStreamEndCapture(mStream, &graph);
        mCaptureStarted = false;

        if (err != cudaSuccess)
        {
            std::cerr << "[CudaGraphCaptureGuard] ERROR: Failed to end capture: " 
                      << cudaGetErrorString(err) << std::endl;
            return nullptr;
        }

        mValidator.markGraphCaptured();
        return graph;
    }

    //!
    //! \brief Get the validator
    //!
    CudaGraphValidator& getValidator()
    {
        return mValidator;
    }

private:
    IExecutionContext* mContext;
    cudaStream_t mStream;
    CudaGraphValidator mValidator;
    bool mCaptureStarted;
};

} // namespace utils
} // namespace nvinfer1

#endif // NV_INFER_RUNTIME_CHECKS_H
