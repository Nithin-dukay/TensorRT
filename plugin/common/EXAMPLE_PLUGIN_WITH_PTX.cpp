/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the \"License\");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an \"AS IS\" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// EXAMPLE: How to properly load PTX modules in TensorRT plugin constructors
// This example demonstrates the fix for GitHub Issue #4638

#include "common/cudaDriverWrapper.h"
#include "common/plugin.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <string>

namespace nvinfer1
{
namespace plugin
{

// Example helper function to read PTX file
std::string readPtxFile(std::string const& ptxPath)
{
    std::ifstream ptxFile(ptxPath);
    if (!ptxFile.is_open())
    {
        std::cerr << "Failed to open PTX file: " << ptxPath << std::endl;
        return "";
    }
    
    std::string ptxContent((std::istreambuf_iterator<char>(ptxFile)), std::istreambuf_iterator<char>());
    return ptxContent;
}

// Example plugin class demonstrating proper PTX module loading
class ExamplePtxPlugin
{
public:
    ExamplePtxPlugin(std::string const& ptxPath)
        : mPtxPath(ptxPath)
        , mModule(nullptr)
        , mKernel(nullptr)
    {
        // Step 1: Get current CUDA device
        PLUGIN_CHECK_CUDA(cudaGetDevice(&mDeviceId));
        
        // Step 2: Synchronize to ensure device is ready
        PLUGIN_CHECK_CUDA(cudaDeviceSynchronize());
        
        // Step 3: Create CUDA Driver API wrapper
        CUDADriverWrapper driverAPI;
        
        // Step 4: CRITICAL - Ensure CUDA Driver API context is initialized
        // This is the fix for GitHub Issue #4638
        CUresult initResult = ensureCudaContextInitialized(driverAPI, mDeviceId);
        if (initResult != CUDA_SUCCESS)
        {
            char const* errMsg = nullptr;
            driverAPI.cuGetErrorName(initResult, &errMsg);
            std::cerr << "Failed to initialize CUDA context: " << errMsg << std::endl;
            return;
        }
        
        // Step 5: Now it's safe to load the PTX module
        std::string ptxContent = readPtxFile(mPtxPath);
        if (ptxContent.empty())
        {
            std::cerr << "PTX content is empty" << std::endl;
            return;
        }
        
        CUresult loadResult = driverAPI.cuModuleLoadData(&mModule, ptxContent.c_str());
        if (loadResult != CUDA_SUCCESS)
        {
            char const* errMsg = nullptr;
            driverAPI.cuGetErrorName(loadResult, &errMsg);
            std::cerr << "Failed to load PTX module: " << errMsg << std::endl;
            return;
        }
        
        // Step 6: Get kernel function from the loaded module
        CUresult funcResult = driverAPI.cuModuleGetFunction(&mKernel, mModule, "myKernelFunction");
        if (funcResult != CUDA_SUCCESS)
        {
            char const* errMsg = nullptr;
            driverAPI.cuGetErrorName(funcResult, &errMsg);
            std::cerr << "Failed to get kernel function: " << errMsg << std::endl;
            return;
        }
        
        std::cout << "Successfully loaded PTX module and kernel function" << std::endl;
    }
    
    ~ExamplePtxPlugin()
    {
        if (mModule != nullptr)
        {
            CUDADriverWrapper driverAPI;
            driverAPI.cuModuleUnload(mModule);
        }
    }
    
    // Delete copy constructor and assignment operator
    ExamplePtxPlugin(ExamplePtxPlugin const&) = delete;
    ExamplePtxPlugin& operator=(ExamplePtxPlugin const&) = delete;

private:
    std::string mPtxPath;
    int32_t mDeviceId;
    CUmodule mModule;
    CUfunction mKernel;
};

// WRONG EXAMPLE - DO NOT USE THIS PATTERN
// This demonstrates the problematic code from Issue #4638
class WrongExamplePtxPlugin
{
public:
    WrongExamplePtxPlugin(std::string const& ptxPath)
    {
        int32_t deviceId;
        cudaGetDevice(&deviceId);
        cudaDeviceSynchronize();
        
        // PROBLEM: No context initialization before Driver API call!
        // This will occasionally fail with "illegal address" error
        std::string ptxContent = readPtxFile(ptxPath);
        CUmodule mod = nullptr;
        
        // This is where the race condition occurs
        CUDADriverWrapper driverAPI;
        CUresult code = driverAPI.cuModuleLoadData(&mod, ptxContent.c_str());
        
        if (code != CUDA_SUCCESS)
        {
            char const* str = nullptr;
            driverAPI.cuGetErrorName(code, &str);
            std::cerr << "Error loading module: " << str << std::endl;
        }
    }
};

} // namespace plugin
} // namespace nvinfer1

// Example usage in main function
#if 0
int main()
{
    try
    {
        // Correct usage
        nvinfer1::plugin::ExamplePtxPlugin plugin("/path/to/kernel.ptx");
        
        // Wrong usage (will occasionally fail)
        // nvinfer1::plugin::WrongExamplePtxPlugin wrongPlugin("/path/to/kernel.ptx");
    }
    catch (std::exception const& e)
    {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
#endif
