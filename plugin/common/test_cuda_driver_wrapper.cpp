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

// Test file to verify CUDA Driver API initialization fix for Issue #4638
// This test demonstrates that CUDADriverWrapper properly initializes the CUDA Driver API
// and that cuModuleLoadData works without CUDA_ERROR_ILLEGAL_ADDRESS

#include "cudaDriverWrapper.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

// Simple PTX code for testing (adds two numbers)
const char* testPTX = R"(
.version 7.0
.target sm_50
.address_size 64

.visible .entry add_kernel(
    .param .u64 add_kernel_param_0,
    .param .u64 add_kernel_param_1,
    .param .u64 add_kernel_param_2
)
{
    .reg .u32 %r<4>;
    .reg .u64 %rd<11>;

    ld.param.u64 %rd1, [add_kernel_param_0];
    ld.param.u64 %rd2, [add_kernel_param_1];
    ld.param.u64 %rd3, [add_kernel_param_2];

    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd4, %r1;
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %r2, [%rd6];
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %r3, [%rd7];
    add.f32 %r4, %r2, %r3;
    add.u64 %rd8, %rd3, %rd5;
    st.global.f32 [%rd8], %r4;
    ret;
}
)";

bool testCUDADriverWrapperInitialization()
{
    std::cout << "Test 1: CUDADriverWrapper Initialization" << std::endl;
    
    try
    {
        // Create CUDADriverWrapper - should automatically call cuInit(0)
        nvinfer1::CUDADriverWrapper driver;
        std::cout << "  ✓ CUDADriverWrapper created successfully" << std::endl;
        
        // Test cuInit by calling it again (should return CUDA_SUCCESS or CUDA_ERROR_ALREADY_INITIALIZED)
        CUresult result = driver.cuInit(0);
        if (result == CUDA_SUCCESS || result == CUDA_ERROR_ALREADY_INITIALIZED)
        {
            std::cout << "  ✓ CUDA Driver API is initialized" << std::endl;
            return true;
        }
        else
        {
            const char* errStr = nullptr;
            driver.cuGetErrorName(result, &errStr);
            std::cerr << "  ✗ cuInit failed: " << (errStr ? errStr : "unknown") << std::endl;
            return false;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "  ✗ Exception: " << e.what() << std::endl;
        return false;
    }
}

bool testEnsureCudaContext()
{
    std::cout << "\nTest 2: ensureCudaContext()" << std::endl;
    
    cudaError_t err = nvinfer1::ensureCudaContext();
    if (err == cudaSuccess)
    {
        std::cout << "  ✓ CUDA context ensured successfully" << std::endl;
        return true;
    }
    else
    {
        std::cerr << "  ✗ ensureCudaContext failed: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
}

bool testModuleLoadData()
{
    std::cout << "\nTest 3: cuModuleLoadData with PTX" << std::endl;
    
    try
    {
        // Ensure context exists
        cudaError_t err = nvinfer1::ensureCudaContext();
        if (err != cudaSuccess)
        {
            std::cerr << "  ✗ Failed to ensure CUDA context" << std::endl;
            return false;
        }
        
        // Create driver wrapper
        nvinfer1::CUDADriverWrapper driver;
        
        // Try to load PTX module
        CUmodule module = nullptr;
        CUresult result = driver.cuModuleLoadData(&module, testPTX);
        
        if (result == CUDA_SUCCESS)
        {
            std::cout << "  ✓ cuModuleLoadData succeeded" << std::endl;
            
            // Try to get a function from the module
            CUfunction func = nullptr;
            result = driver.cuModuleGetFunction(&func, module, "add_kernel");
            
            if (result == CUDA_SUCCESS)
            {
                std::cout << "  ✓ cuModuleGetFunction succeeded" << std::endl;
            }
            else
            {
                const char* errStr = nullptr;
                driver.cuGetErrorName(result, &errStr);
                std::cerr << "  ✗ cuModuleGetFunction failed: " << (errStr ? errStr : "unknown") << std::endl;
            }
            
            // Cleanup
            driver.cuModuleUnload(module);
            std::cout << "  ✓ Module unloaded successfully" << std::endl;
            return true;
        }
        else
        {
            const char* errStr = nullptr;
            driver.cuGetErrorName(result, &errStr);
            std::cerr << "  ✗ cuModuleLoadData failed: " << (errStr ? errStr : "unknown") 
                      << " (error code: " << result << ")" << std::endl;
            
            if (result == CUDA_ERROR_ILLEGAL_ADDRESS)
            {
                std::cerr << "  ✗ CUDA_ERROR_ILLEGAL_ADDRESS detected - this is the bug from Issue #4638!" << std::endl;
            }
            return false;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "  ✗ Exception: " << e.what() << std::endl;
        return false;
    }
}

bool testMultipleInstances()
{
    std::cout << "\nTest 4: Multiple CUDADriverWrapper Instances" << std::endl;
    
    try
    {
        // Create multiple instances to ensure initialization is idempotent
        std::vector<std::unique_ptr<nvinfer1::CUDADriverWrapper>> drivers;
        
        for (int i = 0; i < 5; ++i)
        {
            drivers.push_back(std::make_unique<nvinfer1::CUDADriverWrapper>());
        }
        
        std::cout << "  ✓ Created 5 CUDADriverWrapper instances successfully" << std::endl;
        
        // Try loading a module with each driver
        for (size_t i = 0; i < drivers.size(); ++i)
        {
            CUmodule module = nullptr;
            CUresult result = drivers[i]->cuModuleLoadData(&module, testPTX);
            
            if (result == CUDA_SUCCESS)
            {
                drivers[i]->cuModuleUnload(module);
            }
            else
            {
                const char* errStr = nullptr;
                drivers[i]->cuGetErrorName(result, &errStr);
                std::cerr << "  ✗ Driver " << i << " failed to load module: " 
                          << (errStr ? errStr : "unknown") << std::endl;
                return false;
            }
        }
        
        std::cout << "  ✓ All drivers loaded and unloaded modules successfully" << std::endl;
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "  ✗ Exception: " << e.what() << std::endl;
        return false;
    }
}

int main()
{
    std::cout << "==================================================" << std::endl;
    std::cout << "CUDA Driver Wrapper Test Suite" << std::endl;
    std::cout << "Testing fix for Issue #4638: cuModuleLoadData illegal address" << std::endl;
    std::cout << "==================================================" << std::endl;
    
    // Check if CUDA is available
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0)
    {
        std::cerr << "No CUDA devices available. Tests cannot run." << std::endl;
        return 1;
    }
    
    std::cout << "\nFound " << deviceCount << " CUDA device(s)" << std::endl;
    
    // Get device properties
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Using device: " << prop.name << std::endl;
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << std::endl;
    
    // Run tests
    bool allPassed = true;
    
    allPassed &= testCUDADriverWrapperInitialization();
    allPassed &= testEnsureCudaContext();
    allPassed &= testModuleLoadData();
    allPassed &= testMultipleInstances();
    
    // Summary
    std::cout << "\n==================================================" << std::endl;
    if (allPassed)
    {
        std::cout << "✓ All tests PASSED" << std::endl;
        std::cout << "The fix for Issue #4638 is working correctly!" << std::endl;
        std::cout << "==================================================" << std::endl;
        return 0;
    }
    else
    {
        std::cout << "✗ Some tests FAILED" << std::endl;
        std::cout << "Please review the errors above." << std::endl;
        std::cout << "==================================================" << std::endl;
        return 1;
    }
}
