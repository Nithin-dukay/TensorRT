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

//!
//! tensorrt_user.cpp
//! This file implements a shared library that uses TensorRT IBuilder.
//! It is designed to be loaded dynamically via dlopen() to reproduce
//! GitHub Issue #4617: crash when TensorRT 10.1x is used from a dynamic library.
//!

#include "NvInfer.h"
#include <iostream>
#include <memory>

using namespace nvinfer1;

//!
//! \brief Simple logger for TensorRT
//!
class Logger : public ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        // Suppress info-level messages
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
} gLogger;

//!
//! \brief Initialize TensorRT and create a builder
//!
//! This function creates an IBuilder instance, which is the entry point
//! for TensorRT. The issue occurs when this library is unloaded via dlclose()
//! because TensorRT's internal cleanup (dlclose of libnvinfer_builder_resource.so)
//! happens from a static destructor, which may execute after this library
//! has been unloaded, causing a crash.
//!
extern "C" int initializeTensorRT()
{
    std::cout << "[tensorrt_user] Initializing TensorRT..." << std::endl;
    
    // Create a builder - this is where TensorRT loads libnvinfer_builder_resource.so
    std::unique_ptr<IBuilder> builder{createInferBuilder(gLogger)};
    
    if (!builder)
    {
        std::cerr << "[tensorrt_user] Failed to create IBuilder" << std::endl;
        return -1;
    }
    
    std::cout << "[tensorrt_user] IBuilder created successfully" << std::endl;
    std::cout << "[tensorrt_user] TensorRT version: " 
              << NV_TENSORRT_MAJOR << "." 
              << NV_TENSORRT_MINOR << "." 
              << NV_TENSORRT_PATCH << std::endl;
    
    // The builder will be destroyed here when it goes out of scope
    // This is intentional - we want to test the cleanup behavior
    
    std::cout << "[tensorrt_user] IBuilder destroyed, returning..." << std::endl;
    return 0;
}

//!
//! \brief Cleanup function (currently empty, but could be used for explicit cleanup)
//!
extern "C" void cleanupTensorRT()
{
    std::cout << "[tensorrt_user] Cleanup called" << std::endl;
    // In the current TensorRT design, there's no explicit cleanup API
    // The cleanup happens automatically via static destructors
    // This is where the problem occurs - the static destructor may try to
    // dlclose() libnvinfer_builder_resource.so after this library is unloaded
}

//!
//! \brief Library constructor - called when library is loaded
//!
__attribute__((constructor))
static void library_init()
{
    std::cout << "[tensorrt_user] Library loaded (constructor called)" << std::endl;
}

//!
//! \brief Library destructor - called when library is unloaded
//!
//! This is where we would ideally want TensorRT to clean up its resources,
//! but currently TensorRT uses static C++ destructors which may execute
//! in the wrong order relative to dlclose().
//!
__attribute__((destructor))
static void library_fini()
{
    std::cout << "[tensorrt_user] Library unloading (destructor called)" << std::endl;
    // The crash typically occurs after this point, when glibc tries to
    // execute static destructors from TensorRT that reference already-unloaded code
}
