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

#ifndef CUDA_GRAPH_VALIDATOR_H
#define CUDA_GRAPH_VALIDATOR_H

#include <NvInfer.h>
#include <map>
#include <string>
#include <vector>

namespace sample {

//!
//! \brief Validator to detect improper CUDA graph usage with TensorRT
//!
//! This class helps detect common mistakes when using CUDA graphs with TensorRT,
//! such as:
//! - Changing tensor addresses after graph capture
//! - Reusing graphs with different input shapes
//! - Not warming up before graph capture
//!
//! Usage:
//!   CudaGraphValidator validator(context);
//!   validator.recordTensorAddresses();  // Before graph capture
//!   // ... capture graph ...
//!   validator.validateTensorAddresses(); // Before graph launch
//!
class CudaGraphValidator
{
public:
    //!
    //! \brief Constructor
    //!
    //! \param context The TensorRT execution context to validate
    //! \param enableWarnings Enable warning messages
    //!
    explicit CudaGraphValidator(nvinfer1::IExecutionContext* context, bool enableWarnings = true)
        : mContext(context)
        , mEnableWarnings(enableWarnings)
        , mGraphCaptured(false)
    {
    }

    //!
    //! \brief Record current tensor addresses before graph capture
    //!
    //! Call this method after setting all tensor addresses but before
    //! capturing the CUDA graph.
    //!
    void recordTensorAddresses()
    {
        mRecordedAddresses.clear();
        mRecordedShapes.clear();

        auto engine = &mContext->getEngine();
        for (int32_t i = 0; i < engine->getNbIOTensors(); ++i)
        {
            const char* tensorName = engine->getIOTensorName(i);
            void const* addr = mContext->getTensorAddress(tensorName);
            nvinfer1::Dims shape = mContext->getTensorShape(tensorName);

            mRecordedAddresses[tensorName] = addr;
            mRecordedShapes[tensorName] = shape;
        }

        mGraphCaptured = false;
    }

    //!
    //! \brief Mark that a graph has been captured
    //!
    //! Call this after successfully capturing a CUDA graph.
    //!
    void markGraphCaptured()
    {
        mGraphCaptured = true;
    }

    //!
    //! \brief Validate that tensor addresses haven't changed
    //!
    //! Call this before launching a CUDA graph to ensure tensor addresses
    //! are still the same as when the graph was captured.
    //!
    //! \return true if validation passes, false if addresses have changed
    //!
    bool validateTensorAddresses() const
    {
        if (!mGraphCaptured)
        {
            if (mEnableWarnings)
            {
                fprintf(stderr,
                    "[CudaGraphValidator WARNING] Validating before graph capture. "
                    "Call markGraphCaptured() after capturing.\n");
            }
            return true;
        }

        bool allValid = true;
        auto engine = &mContext->getEngine();

        for (int32_t i = 0; i < engine->getNbIOTensors(); ++i)
        {
            const char* tensorName = engine->getIOTensorName(i);
            void const* currentAddr = mContext->getTensorAddress(tensorName);

            auto it = mRecordedAddresses.find(tensorName);
            if (it == mRecordedAddresses.end())
            {
                if (mEnableWarnings)
                {
                    fprintf(stderr,
                        "[CudaGraphValidator WARNING] Tensor '%s' was not recorded before graph capture.\n",
                        tensorName);
                }
                continue;
            }

            if (currentAddr != it->second)
            {
                if (mEnableWarnings)
                {
                    fprintf(stderr,
                        "[CudaGraphValidator ERROR] Tensor address changed for '%s'!\n"
                        "  Recorded: %p\n"
                        "  Current:  %p\n"
                        "This will cause incorrect results when launching the CUDA graph.\n"
                        "Solution: Use separate CUDA graphs for different tensor addresses.\n",
                        tensorName, it->second, currentAddr);
                }
                allValid = false;
            }
        }

        return allValid;
    }

    //!
    //! \brief Validate that tensor shapes haven't changed
    //!
    //! Call this before launching a CUDA graph to ensure tensor shapes
    //! are still the same as when the graph was captured.
    //!
    //! \return true if validation passes, false if shapes have changed
    //!
    bool validateTensorShapes() const
    {
        if (!mGraphCaptured)
        {
            return true;
        }

        bool allValid = true;
        auto engine = &mContext->getEngine();

        for (int32_t i = 0; i < engine->getNbIOTensors(); ++i)
        {
            const char* tensorName = engine->getIOTensorName(i);
            nvinfer1::Dims currentShape = mContext->getTensorShape(tensorName);

            auto it = mRecordedShapes.find(tensorName);
            if (it == mRecordedShapes.end())
            {
                continue;
            }

            const nvinfer1::Dims& recordedShape = it->second;
            if (!shapesEqual(currentShape, recordedShape))
            {
                if (mEnableWarnings)
                {
                    fprintf(stderr,
                        "[CudaGraphValidator ERROR] Tensor shape changed for '%s'!\n"
                        "  Recorded: %s\n"
                        "  Current:  %s\n"
                        "This will cause incorrect results when launching the CUDA graph.\n"
                        "Solution: Use separate CUDA graphs for different input shapes.\n",
                        tensorName, dimsToString(recordedShape).c_str(), dimsToString(currentShape).c_str());
                }
                allValid = false;
            }
        }

        return allValid;
    }

    //!
    //! \brief Validate both addresses and shapes
    //!
    //! \return true if all validations pass
    //!
    bool validate() const
    {
        return validateTensorAddresses() && validateTensorShapes();
    }

    //!
    //! \brief Check if a warm-up has been performed
    //!
    //! This is a simple heuristic - it checks if enqueueV3 has been called
    //! at least once before graph capture.
    //!
    //! \param hasWarmedUp Set to true after performing warm-up
    //!
    void setWarmedUp(bool hasWarmedUp)
    {
        mHasWarmedUp = hasWarmedUp;
    }

    //!
    //! \brief Check if warm-up was performed
    //!
    bool hasWarmedUp() const
    {
        return mHasWarmedUp;
    }

    //!
    //! \brief Warn if warm-up hasn't been performed before graph capture
    //!
    void warnIfNotWarmedUp() const
    {
        if (!mHasWarmedUp && mEnableWarnings)
        {
            fprintf(stderr,
                "[CudaGraphValidator WARNING] Graph capture without warm-up!\n"
                "It's recommended to call enqueueV3() at least once before capturing\n"
                "to ensure cuBLAS/cuDNN libraries are initialized.\n");
        }
    }

private:
    //!
    //! \brief Check if two Dims are equal
    //!
    static bool shapesEqual(const nvinfer1::Dims& a, const nvinfer1::Dims& b)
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

    //!
    //! \brief Convert Dims to string for logging
    //!
    static std::string dimsToString(const nvinfer1::Dims& dims)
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

    nvinfer1::IExecutionContext* mContext;
    bool mEnableWarnings;
    bool mGraphCaptured;
    bool mHasWarmedUp{false};
    std::map<std::string, void const*> mRecordedAddresses;
    std::map<std::string, nvinfer1::Dims> mRecordedShapes;
};

} // namespace sample

#endif // CUDA_GRAPH_VALIDATOR_H
