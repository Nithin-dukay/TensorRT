/*
 * Example fix for GitHub Issue #4638
 * 
 * This file demonstrates how to properly fix the cuModuleLoadData illegal address error
 * in TensorRT plugin constructors.
 * 
 * PROBLEM: cuModuleLoadData occasionally fails with CUDA_ERROR_ILLEGAL_ADDRESS
 * CAUSE: CUDA Driver API not initialized or no valid context exists
 * SOLUTION: Ensure Driver API is initialized and context exists before calling cuModuleLoadData
 */

#include "common/cudaDriverWrapper.h"
#include "common/plugin.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <string>
#include <iostream>

// Example of INCORRECT code (from the issue)
class FaPluginBroken
{
public:
    FaPluginBroken(std::string asset_prefix) : asset_prefix_(asset_prefix)
    {
        // setPluginNamespace(kTfTrtPluginNamespace);
        cudaGetDevice(&device_id_);
        cudaDeviceSynchronize();

        // PROBLEM: No Driver API initialization or context check!
        // This will occasionally fail with CUDA_ERROR_ILLEGAL_ADDRESS
        
        // auto ptx = read_ptx(ptx_path);
        // CUmodule mod = nullptr;
        // CUresult code = cuModuleLoadData(&mod, ptx.c_str());  // FAILS!
    }

private:
    std::string asset_prefix_;
    int device_id_;
};

// Example of CORRECT code - Method 1: Using CUDADriverWrapper helper
class FaPluginFixed1
{
public:
    FaPluginFixed1(std::string asset_prefix) : asset_prefix_(asset_prefix)
    {
        // setPluginNamespace(kTfTrtPluginNamespace);
        cudaGetDevice(&device_id_);
        cudaDeviceSynchronize();

        // FIX: Use the CUDADriverWrapper helper to ensure context exists
        nvinfer1::CUDADriverWrapper driverWrapper;
        CUresult contextResult = driverWrapper.ensureContextForDevice(device_id_);
        
        if (contextResult != CUDA_SUCCESS)
        {
            const char* errStr;
            driverWrapper.cuGetErrorName(contextResult, &errStr);
            std::cerr << "Failed to ensure CUDA context: " << errStr << std::endl;
            return;
        }

        // Now safe to load PTX module
        // auto ptx = read_ptx(ptx_path);
        // CUmodule mod = nullptr;
        // CUresult code = driverWrapper.cuModuleLoadData(&mod, ptx.c_str());
        
        // if (code != CUDA_SUCCESS)
        // {
        //     const char* str;
        //     driverWrapper.cuGetErrorName(code, &str);
        //     std::cerr << "Error Code: " << code
        //               << "\n\tMessage: " << str
        //               << "\n\tAt " << __FILE__ << ":" << __LINE__ << std::endl;
        // }
    }

private:
    std::string asset_prefix_;
    int device_id_;
};

// Example of CORRECT code - Method 2: Manual initialization
class FaPluginFixed2
{
public:
    FaPluginFixed2(std::string asset_prefix) : asset_prefix_(asset_prefix)
    {
        // setPluginNamespace(kTfTrtPluginNamespace);
        cudaGetDevice(&device_id_);
        
        // FIX: Force context creation using Runtime API
        // cudaFree(0) is a common idiom to force CUDA context initialization
        cudaFree(0);
        
        // Initialize CUDA Driver API (safe to call multiple times)
        CUresult initResult = cuInit(0);
        if (initResult != CUDA_SUCCESS)
        {
            const char* errStr;
            cuGetErrorString(initResult, &errStr);
            std::cerr << "cuInit failed: " << errStr << std::endl;
            return;
        }
        
        // Verify context exists
        CUcontext currentContext;
        CUresult ctxResult = cuCtxGetCurrent(&currentContext);
        if (ctxResult != CUDA_SUCCESS || currentContext == nullptr)
        {
            // Establish primary context if needed
            CUdevice cuDevice;
            cuDeviceGet(&cuDevice, device_id_);
            CUcontext primaryContext;
            cuDevicePrimaryCtxRetain(&primaryContext, cuDevice);
            cuCtxSetCurrent(primaryContext);
        }

        // Now safe to load PTX module
        // auto ptx = read_ptx(ptx_path);
        // CUmodule mod = nullptr;
        // CUresult code = cuModuleLoadData(&mod, ptx.c_str());
        
        // if (code != CUDA_SUCCESS)
        // {
        //     const char* str;
        //     cuGetErrorString(code, &str);
        //     std::cerr << "Error Code: " << code
        //               << "\n\tMessage: " << str
        //               << "\n\tAt " << __FILE__ << ":" << __LINE__ << std::endl;
        // }
    }

private:
    std::string asset_prefix_;
    int device_id_;
};

// Example of CORRECT code - Method 3: Simplest approach
class FaPluginFixed3
{
public:
    FaPluginFixed3(std::string asset_prefix) : asset_prefix_(asset_prefix)
    {
        // setPluginNamespace(kTfTrtPluginNamespace);
        cudaGetDevice(&device_id_);
        
        // FIX: Simple approach - force context creation and init Driver API
        cudaFree(0);  // Force CUDA Runtime to create context
        cuInit(0);    // Initialize Driver API
        
        // Now safe to load PTX module
        // auto ptx = read_ptx(ptx_path);
        // CUmodule mod = nullptr;
        // CUresult code = cuModuleLoadData(&mod, ptx.c_str());
        
        // if (code != CUDA_SUCCESS)
        // {
        //     const char* str;
        //     cuGetErrorString(code, &str);
        //     std::cerr << "Error Code: " << code
        //               << "\n\tMessage: " << str
        //               << "\n\tAt " << __FILE__ << ":" << __LINE__ << std::endl;
        // }
    }

private:
    std::string asset_prefix_;
    int device_id_;
};

/*
 * RECOMMENDED APPROACH:
 * 
 * Use FaPluginFixed1 approach with the CUDADriverWrapper::ensureContextForDevice() helper.
 * This provides:
 * - Proper error handling
 * - Thread safety
 * - Consistent behavior across different plugin types
 * - Integration with TensorRT plugin framework
 * 
 * ALTERNATIVE SIMPLE APPROACH:
 * 
 * Use FaPluginFixed3 approach if you want minimal code changes:
 * - Add cudaFree(0) before cuModuleLoadData
 * - Add cuInit(0) before cuModuleLoadData
 * - This is the simplest fix with just 2 lines of code
 * 
 * KEY POINTS:
 * 
 * 1. Always call cuInit(0) before any Driver API calls
 * 2. Ensure a CUDA context exists (cudaFree(0) is a simple way)
 * 3. The Runtime API and Driver API share the same context, but Driver API
 *    requires explicit initialization
 * 4. These operations are safe to call multiple times
 * 5. For multi-threaded scenarios, ensure each thread has proper context
 */
