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
#include <cuda_runtime.h>
#include <map>
#include <string>
#include <iostream>

namespace nvinfer1
{
namespace utils
{

//!
//! \brief Helper class to detect improper CUDA graph usage with TensorRT
//!
//! This class helps identify common mistakes when using CUDA graphs with TensorRT,
//! particularly the issue described in GitHub Issue #4651 where tensor addresses
//! change after graph capture.
//!
//! Usage:
//!   CudaGraphValidator validator(context);
//!   validator.recordTensorAddresses();  // Before graph capture
//!   // ... capture graph ...
//!   validator.checkTensorAddresses();   // Before graph launch
//!
class CudaGraphValidator
{
public:
    //!
    //! \brief Constructor
    //!
    //! \param context The execution context to validate
    //! \param engine The engine associated with the context
    //!
    CudaGraphValidator(IExecutionContext* context, ICudaEngine* engine)
        : mContext(context)
        , mEngine(engine)
        , mGraphCaptured(false)
        , mWarningsEnabled(true)
    {
    }

    //!
    //! \brief Record current tensor addresses before graph capture
    //!
    //! Call this method immediately before capturing a CUDA graph.
    //! It records the current tensor addresses so they can be validated later.
    //!
    void recordTensorAddresses()
    {
        mRecordedAddresses.clear();
        mRecordedShapes.clear();

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
        {
            char const* tensorName = mEngine->getIOTensorName(i);
            void const* addr = mContext->getTensorAddress(tensorName);
            Dims shape = mContext->getTensorShape(tensorName);

            mRecordedAddresses[tensorName] = addr;
            mRecordedShapes[tensorName] = shape;
        }

        mGraphCaptured = true;
    }

    //!
    //! \brief Check if tensor addresses have changed since graph capture
    //!
    //! Call this method before launching a CUDA graph to verify that tensor
    //! addresses haven't changed. If addresses have changed, the graph will
    //! use stale addresses and produce incorrect results.
    //!
    //! \return True if addresses are valid, false if they have changed
    //!
    bool checkTensorAddresses()
    {
        if (!mGraphCaptured)
        {
            if (mWarningsEnabled)
            {
                std::cerr << "[CudaGraphValidator] WARNING: checkTensorAddresses() called "
                          << "but recordTensorAddresses() was never called. "
                          << "Cannot validate tensor addresses." << std::endl;
            }
            return false;
        }

        bool allValid = true;

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
        {
            char const* tensorName = mEngine->getIOTensorName(i);
            void const* currentAddr = mContext->getTensorAddress(tensorName);
            void const* recordedAddr = mRecordedAddresses[tensorName];

            if (currentAddr != recordedAddr)
            {
                allValid = false;
                if (mWarningsEnabled)
                {
                    std::cerr << "[CudaGraphValidator] ERROR: Tensor address changed for '"
                              << tensorName << "'" << std::endl
                              << "  Recorded address: " << recordedAddr << std::endl
                              << "  Current address:  " << currentAddr << std::endl
                              << "  This will cause INCORRECT RESULTS when using CUDA graphs!"
                              << std::endl
                              << "  Solution: Use separate CUDA graphs for different tensor addresses."
                              << std::endl
                              << "  See: documents/cuda_graph_best_practices.md" << std::endl;
                }
            }
        }

        return allValid;
    }

    //!
    //! \brief Check if tensor shapes have changed since graph capture
    //!
    //! Call this method to verify that tensor shapes haven't changed.
    //! If shapes have changed, the graph needs to be recaptured.
    //!
    //! \return True if shapes are valid, false if they have changed
    //!
    bool checkTensorShapes()
    {
        if (!mGraphCaptured)
        {
            if (mWarningsEnabled)
            {
                std::cerr << "[CudaGraphValidator] WARNING: checkTensorShapes() called "
                          << "but recordTensorAddresses() was never called." << std::endl;
            }
            return false;
        }

        bool allValid = true;

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
        {
            char const* tensorName = mEngine->getIOTensorName(i);
            Dims currentShape = mContext->getTensorShape(tensorName);
            Dims recordedShape = mRecordedShapes[tensorName];

            if (!shapesEqual(currentShape, recordedShape))
            {
                allValid = false;
                if (mWarningsEnabled)
                {
                    std::cerr << "[CudaGraphValidator] ERROR: Tensor shape changed for '"
                              << tensorName << "'" << std::endl
                              << "  Recorded shape: " << shapeToString(recordedShape) << std::endl
                              << "  Current shape:  " << shapeToString(currentShape) << std::endl
                              << "  The CUDA graph must be recaptured for the new shape!"
                              << std::endl;
                }
            }
        }

        return allValid;
    }

    //!
    //! \brief Validate that all tensors have non-null addresses
    //!
    //! Call this before capturing a CUDA graph to ensure all tensors
    //! have valid addresses set.
    //!
    //! \return True if all addresses are valid, false otherwise
    //!
    bool validateAllAddressesSet()
    {
        bool allSet = true;

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); ++i)
        {
            char const* tensorName = mEngine->getIOTensorName(i);
            void const* addr = mContext->getTensorAddress(tensorName);

            if (addr == nullptr)
            {
                allSet = false;
                if (mWarningsEnabled)
                {
                    std::cerr << "[CudaGraphValidator] ERROR: Tensor '" << tensorName
                              << "' has null address!" << std::endl
                              << "  All tensor addresses must be set before capturing a CUDA graph."
                              << std::endl;
                }
            }
        }

        return allSet;
    }

    //!
    //! \brief Enable or disable warning messages
    //!
    void setWarningsEnabled(bool enabled)
    {
        mWarningsEnabled = enabled;
    }

    //!
    //! \brief Reset the validator state
    //!
    void reset()
    {
        mRecordedAddresses.clear();
        mRecordedShapes.clear();
        mGraphCaptured = false;
    }

private:
    bool shapesEqual(const Dims& a, const Dims& b) const
    {
        if (a.nbDims != b.nbDims)
            return false;

        for (int32_t i = 0; i < a.nbDims; ++i)
        {
            if (a.d[i] != b.d[i])
                return false;
        }

        return true;
    }

    std::string shapeToString(const Dims& dims) const
    {
        std::string result = "[";
        for (int32_t i = 0; i < dims.nbDims; ++i)
        {
            result += std::to_string(dims.d[i]);
            if (i < dims.nbDims - 1)
                result += ", ";
        }
        result += "]";
        return result;
    }

private:
    IExecutionContext* mContext;
    ICudaEngine* mEngine;
    std::map<std::string, void const*> mRecordedAddresses;
    std::map<std::string, Dims> mRecordedShapes;
    bool mGraphCaptured;
    bool mWarningsEnabled;
};

//!
//! \brief RAII wrapper for CUDA graph capture with validation
//!
//! This class provides a convenient RAII wrapper for CUDA graph capture
//! with built-in validation to detect common mistakes.
//!
//! Usage:
//!   {
//!       CudaGraphCaptureGuard guard(context, engine, stream);
//!       context->enqueueV3(stream);
//!       cudaGraphExec_t graphExec = guard.instantiate();
//!   }
//!
class CudaGraphCaptureGuard
{
public:
    //!
    //! \brief Constructor - begins graph capture
    //!
    //! \param context The execution context
    //! \param engine The engine
    //! \param stream The CUDA stream to capture
    //! \param validate Whether to perform validation checks
    //!
    CudaGraphCaptureGuard(IExecutionContext* context, ICudaEngine* engine,
                         cudaStream_t stream, bool validate = true)
        : mContext(context)
        , mEngine(engine)
        , mStream(stream)
        , mValidator(context, engine)
        , mValidate(validate)
        , mCaptureStarted(false)
        , mGraph(nullptr)
    {
        if (mValidate)
        {
            // Validate that all addresses are set
            if (!mValidator.validateAllAddressesSet())
            {
                throw std::runtime_error(
                    "Cannot capture CUDA graph: Not all tensor addresses are set");
            }

            // Record addresses before capture
            mValidator.recordTensorAddresses();
        }

        // Warm-up: Execute once to initialize internal state
        if (!mContext->enqueueV3(mStream))
        {
            throw std::runtime_error("Warm-up enqueue failed before graph capture");
        }
        cudaStreamSynchronize(mStream);

        // Begin capture
        cudaError_t err = cudaStreamBeginCapture(mStream, cudaStreamCaptureModeGlobal);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("Failed to begin CUDA graph capture: ") +
                                   cudaGetErrorString(err));
        }

        mCaptureStarted = true;
    }

    //!
    //! \brief Destructor - ends graph capture if not already ended
    //!
    ~CudaGraphCaptureGuard()
    {
        if (mCaptureStarted && mGraph == nullptr)
        {
            // Capture was started but not instantiated - end capture
            cudaStreamEndCapture(mStream, &mGraph);
            if (mGraph)
            {
                cudaGraphDestroy(mGraph);
            }
        }
    }

    //!
    //! \brief End capture and instantiate the graph
    //!
    //! \return The instantiated graph executable
    //!
    cudaGraphExec_t instantiate()
    {
        if (!mCaptureStarted)
        {
            throw std::runtime_error("Cannot instantiate: Capture was not started");
        }

        if (mGraph != nullptr)
        {
            throw std::runtime_error("Cannot instantiate: Graph already instantiated");
        }

        // End capture
        cudaError_t err = cudaStreamEndCapture(mStream, &mGraph);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("Failed to end CUDA graph capture: ") +
                                   cudaGetErrorString(err));
        }

        // Instantiate
        cudaGraphExec_t graphExec;
        err = cudaGraphInstantiate(&graphExec, mGraph, nullptr, nullptr, 0);
        if (err != cudaSuccess)
        {
            cudaGraphDestroy(mGraph);
            throw std::runtime_error(std::string("Failed to instantiate CUDA graph: ") +
                                   cudaGetErrorString(err));
        }

        mCaptureStarted = false;
        return graphExec;
    }

    //!
    //! \brief Get the validator for additional checks
    //!
    CudaGraphValidator& getValidator()
    {
        return mValidator;
    }

private:
    IExecutionContext* mContext;
    ICudaEngine* mEngine;
    cudaStream_t mStream;
    CudaGraphValidator mValidator;
    bool mValidate;
    bool mCaptureStarted;
    cudaGraph_t mGraph;
};

} // namespace utils
} // namespace nvinfer1

#endif // NV_INFER_RUNTIME_CHECKS_H
