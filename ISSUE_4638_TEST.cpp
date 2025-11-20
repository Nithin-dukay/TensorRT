/*
 * Test program for GitHub Issue #4638 fix
 * 
 * This program tests the fix for cuModuleLoadData illegal address error.
 * It creates multiple scenarios to verify the fix works correctly.
 * 
 * Compile with:
 * nvcc -o test_issue_4638 ISSUE_4638_TEST.cpp plugin/common/cudaDriverWrapper.cpp -I. -Iinclude -lcuda
 * 
 * Run with:
 * ./test_issue_4638
 */

#include "common/cudaDriverWrapper.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <thread>
#include <vector>
#include <chrono>

// Simple PTX kernel for testing (adds two numbers)
const char* TEST_PTX = R"(
.version 7.0
.target sm_50
.address_size 64

.visible .entry test_kernel(
    .param .u64 test_kernel_param_0
)
{
    ret;
}
)";

// Test 1: Single instance test
bool test_single_instance()
{
    std::cout << "Test 1: Single instance test..." << std::endl;
    
    int device_id = 0;
    cudaGetDevice(&device_id);
    
    nvinfer1::CUDADriverWrapper wrapper;
    
    // Ensure context exists
    CUresult result = wrapper.ensureContextForDevice(device_id);
    if (result != CUDA_SUCCESS)
    {
        const char* errStr;
        wrapper.cuGetErrorName(result, &errStr);
        std::cerr << "  FAILED: ensureContextForDevice returned " << errStr << std::endl;
        return false;
    }
    
    // Try to load a simple PTX module
    CUmodule module = nullptr;
    result = wrapper.cuModuleLoadData(&module, TEST_PTX);
    if (result != CUDA_SUCCESS)
    {
        const char* errStr;
        wrapper.cuGetErrorName(result, &errStr);
        std::cerr << "  FAILED: cuModuleLoadData returned " << errStr << std::endl;
        return false;
    }
    
    // Clean up
    if (module != nullptr)
    {
        wrapper.cuModuleUnload(module);
    }
    
    std::cout << "  PASSED" << std::endl;
    return true;
}

// Test 2: Multiple sequential instances
bool test_multiple_sequential()
{
    std::cout << "Test 2: Multiple sequential instances..." << std::endl;
    
    int device_id = 0;
    cudaGetDevice(&device_id);
    
    const int NUM_ITERATIONS = 10;
    
    for (int i = 0; i < NUM_ITERATIONS; i++)
    {
        nvinfer1::CUDADriverWrapper wrapper;
        
        CUresult result = wrapper.ensureContextForDevice(device_id);
        if (result != CUDA_SUCCESS)
        {
            const char* errStr;
            wrapper.cuGetErrorName(result, &errStr);
            std::cerr << "  FAILED at iteration " << i << ": ensureContextForDevice returned " 
                      << errStr << std::endl;
            return false;
        }
        
        CUmodule module = nullptr;
        result = wrapper.cuModuleLoadData(&module, TEST_PTX);
        if (result != CUDA_SUCCESS)
        {
            const char* errStr;
            wrapper.cuGetErrorName(result, &errStr);
            std::cerr << "  FAILED at iteration " << i << ": cuModuleLoadData returned " 
                      << errStr << std::endl;
            return false;
        }
        
        if (module != nullptr)
        {
            wrapper.cuModuleUnload(module);
        }
    }
    
    std::cout << "  PASSED (" << NUM_ITERATIONS << " iterations)" << std::endl;
    return true;
}

// Test 3: Concurrent instances (stress test)
bool test_concurrent_instances()
{
    std::cout << "Test 3: Concurrent instances (stress test)..." << std::endl;
    
    const int NUM_THREADS = 10;
    std::vector<std::thread> threads;
    std::vector<bool> results(NUM_THREADS, false);
    
    auto worker = [&results](int thread_id) {
        int device_id = 0;
        cudaGetDevice(&device_id);
        
        nvinfer1::CUDADriverWrapper wrapper;
        
        CUresult result = wrapper.ensureContextForDevice(device_id);
        if (result != CUDA_SUCCESS)
        {
            const char* errStr;
            wrapper.cuGetErrorName(result, &errStr);
            std::cerr << "  Thread " << thread_id << " FAILED: ensureContextForDevice returned " 
                      << errStr << std::endl;
            return;
        }
        
        CUmodule module = nullptr;
        result = wrapper.cuModuleLoadData(&module, TEST_PTX);
        if (result != CUDA_SUCCESS)
        {
            const char* errStr;
            wrapper.cuGetErrorName(result, &errStr);
            std::cerr << "  Thread " << thread_id << " FAILED: cuModuleLoadData returned " 
                      << errStr << std::endl;
            return;
        }
        
        if (module != nullptr)
        {
            wrapper.cuModuleUnload(module);
        }
        
        results[thread_id] = true;
    };
    
    // Launch threads
    for (int i = 0; i < NUM_THREADS; i++)
    {
        threads.emplace_back(worker, i);
    }
    
    // Wait for all threads
    for (auto& thread : threads)
    {
        thread.join();
    }
    
    // Check results
    bool all_passed = true;
    for (int i = 0; i < NUM_THREADS; i++)
    {
        if (!results[i])
        {
            std::cerr << "  Thread " << i << " failed" << std::endl;
            all_passed = false;
        }
    }
    
    if (all_passed)
    {
        std::cout << "  PASSED (" << NUM_THREADS << " concurrent threads)" << std::endl;
    }
    else
    {
        std::cout << "  FAILED" << std::endl;
    }
    
    return all_passed;
}

// Test 4: Simple fix approach (cudaFree + cuInit)
bool test_simple_fix()
{
    std::cout << "Test 4: Simple fix approach (cudaFree + cuInit)..." << std::endl;
    
    int device_id = 0;
    cudaGetDevice(&device_id);
    
    // Simple fix: force context creation and init Driver API
    cudaFree(0);
    cuInit(0);
    
    // Now try to load PTX
    CUmodule module = nullptr;
    CUresult result = cuModuleLoadData(&module, TEST_PTX);
    if (result != CUDA_SUCCESS)
    {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        std::cerr << "  FAILED: cuModuleLoadData returned " << errStr << std::endl;
        return false;
    }
    
    if (module != nullptr)
    {
        cuModuleUnload(module);
    }
    
    std::cout << "  PASSED" << std::endl;
    return true;
}

// Test 5: Verify context persistence
bool test_context_persistence()
{
    std::cout << "Test 5: Context persistence test..." << std::endl;
    
    int device_id = 0;
    cudaGetDevice(&device_id);
    
    nvinfer1::CUDADriverWrapper wrapper;
    
    // First call should create context
    CUresult result = wrapper.ensureContextForDevice(device_id);
    if (result != CUDA_SUCCESS)
    {
        const char* errStr;
        wrapper.cuGetErrorName(result, &errStr);
        std::cerr << "  FAILED: First ensureContextForDevice returned " << errStr << std::endl;
        return false;
    }
    
    // Get current context
    CUcontext ctx1;
    result = wrapper.cuCtxGetCurrent(&ctx1);
    if (result != CUDA_SUCCESS || ctx1 == nullptr)
    {
        std::cerr << "  FAILED: No context after first call" << std::endl;
        return false;
    }
    
    // Second call should reuse existing context
    result = wrapper.ensureContextForDevice(device_id);
    if (result != CUDA_SUCCESS)
    {
        const char* errStr;
        wrapper.cuGetErrorName(result, &errStr);
        std::cerr << "  FAILED: Second ensureContextForDevice returned " << errStr << std::endl;
        return false;
    }
    
    // Get current context again
    CUcontext ctx2;
    result = wrapper.cuCtxGetCurrent(&ctx2);
    if (result != CUDA_SUCCESS || ctx2 == nullptr)
    {
        std::cerr << "  FAILED: No context after second call" << std::endl;
        return false;
    }
    
    // Contexts should be the same
    if (ctx1 != ctx2)
    {
        std::cerr << "  FAILED: Context changed between calls" << std::endl;
        return false;
    }
    
    std::cout << "  PASSED (context persisted correctly)" << std::endl;
    return true;
}

int main()
{
    std::cout << "==================================================" << std::endl;
    std::cout << "Testing fix for GitHub Issue #4638" << std::endl;
    std::cout << "cuModuleLoadData illegal address error" << std::endl;
    std::cout << "==================================================" << std::endl;
    std::cout << std::endl;
    
    // Check if CUDA is available
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    if (error != cudaSuccess || deviceCount == 0)
    {
        std::cerr << "No CUDA devices available. Tests cannot run." << std::endl;
        return 1;
    }
    
    std::cout << "Found " << deviceCount << " CUDA device(s)" << std::endl;
    std::cout << std::endl;
    
    // Run tests
    bool all_passed = true;
    
    all_passed &= test_single_instance();
    std::cout << std::endl;
    
    all_passed &= test_multiple_sequential();
    std::cout << std::endl;
    
    all_passed &= test_concurrent_instances();
    std::cout << std::endl;
    
    all_passed &= test_simple_fix();
    std::cout << std::endl;
    
    all_passed &= test_context_persistence();
    std::cout << std::endl;
    
    // Summary
    std::cout << "==================================================" << std::endl;
    if (all_passed)
    {
        std::cout << "ALL TESTS PASSED ✓" << std::endl;
        std::cout << "The fix for Issue #4638 is working correctly." << std::endl;
    }
    else
    {
        std::cout << "SOME TESTS FAILED ✗" << std::endl;
        std::cout << "Please review the error messages above." << std::endl;
    }
    std::cout << "==================================================" << std::endl;
    
    return all_passed ? 0 : 1;
}
