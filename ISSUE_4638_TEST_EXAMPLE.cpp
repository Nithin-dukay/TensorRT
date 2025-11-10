/*
 * Example demonstrating the fix for Issue #4638
 * 
 * This example shows how the CUDA Driver API context initialization
 * prevents "illegal address" errors in cuModuleLoadData.
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>

// Simulated plugin constructor - BEFORE FIX
void pluginConstructorBefore() {
    std::cout << "=== BEFORE FIX (Problematic Code) ===" << std::endl;
    
    int deviceId;
    cudaGetDevice(&deviceId);
    cudaDeviceSynchronize();
    
    // This can fail with "illegal address" if no context exists
    CUmodule mod = nullptr;
    const char* dummyPTX = ""; // In real code, this would be actual PTX data
    CUresult result = cuModuleLoadData(&mod, dummyPTX);
    
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        std::cerr << "ERROR: cuModuleLoadData failed: " << errStr << std::endl;
        std::cerr << "This is the bug reported in Issue #4638" << std::endl;
    }
}

// Simulated plugin constructor - AFTER FIX
void pluginConstructorAfter() {
    std::cout << "\n=== AFTER FIX (Corrected Code) ===" << std::endl;
    
    // Step 1: Initialize CUDA Driver API
    CUresult initResult = cuInit(0);
    if (initResult != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(initResult, &errStr);
        std::cerr << "ERROR: cuInit failed: " << errStr << std::endl;
        return;
    }
    std::cout << "✓ CUDA Driver API initialized" << std::endl;
    
    // Step 2: Check if context exists
    CUcontext currentCtx = nullptr;
    CUresult ctxResult = cuCtxGetCurrent(&currentCtx);
    
    if (ctxResult == CUDA_SUCCESS && currentCtx == nullptr) {
        std::cout << "No context exists, creating one..." << std::endl;
        
        // Step 3: Get current device and retain primary context
        int deviceId;
        cudaGetDevice(&deviceId);
        
        CUcontext primaryCtx = nullptr;
        CUresult retainResult = cuDevicePrimaryCtxRetain(&primaryCtx, deviceId);
        
        if (retainResult != CUDA_SUCCESS) {
            const char* errStr;
            cuGetErrorString(retainResult, &errStr);
            std::cerr << "ERROR: cuDevicePrimaryCtxRetain failed: " << errStr << std::endl;
            return;
        }
        std::cout << "✓ Primary context retained" << std::endl;
    } else {
        std::cout << "✓ Context already exists" << std::endl;
    }
    
    // Step 4: Now cuModuleLoadData will work reliably
    CUmodule mod = nullptr;
    const char* dummyPTX = ""; // In real code, this would be actual PTX data
    CUresult result = cuModuleLoadData(&mod, dummyPTX);
    
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        std::cout << "cuModuleLoadData result: " << errStr << std::endl;
        std::cout << "(Expected to fail with empty PTX, but NOT with illegal address)" << std::endl;
    } else {
        std::cout << "✓ cuModuleLoadData succeeded" << std::endl;
    }
}

int main() {
    std::cout << "Demonstration of Issue #4638 Fix\n" << std::endl;
    std::cout << "This example shows why cuModuleLoadData was failing" << std::endl;
    std::cout << "and how the fix resolves the issue.\n" << std::endl;
    
    // Note: In a real scenario, the "before" version would intermittently fail
    // depending on whether other CUDA operations had already initialized a context
    
    std::cout << "KEY INSIGHT:" << std::endl;
    std::cout << "- CUDA Runtime API (cudaGetDevice, cudaDeviceSynchronize) does NOT" << std::endl;
    std::cout << "  guarantee that CUDA Driver API is initialized" << std::endl;
    std::cout << "- cuModuleLoadData is a Driver API function that REQUIRES:" << std::endl;
    std::cout << "  1. cuInit() to be called first" << std::endl;
    std::cout << "  2. A valid CUDA context to be active" << std::endl;
    std::cout << "- Without these, cuModuleLoadData can fail with 'illegal address'\n" << std::endl;
    
    std::cout << "SOLUTION:" << std::endl;
    std::cout << "- Call cuInit(0) to initialize Driver API" << std::endl;
    std::cout << "- Check for existing context with cuCtxGetCurrent()" << std::endl;
    std::cout << "- If no context, retain primary context with cuDevicePrimaryCtxRetain()" << std::endl;
    std::cout << "- Use std::call_once to ensure initialization happens exactly once\n" << std::endl;
    
    // Demonstrate the fix
    pluginConstructorAfter();
    
    return 0;
}

/*
 * COMPILATION:
 * nvcc -o issue_4638_test ISSUE_4638_TEST_EXAMPLE.cpp -lcuda
 * 
 * EXPECTED OUTPUT:
 * The "after fix" version should properly initialize the CUDA context
 * and not produce "illegal address" errors.
 */
