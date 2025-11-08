/*
 * Test program to demonstrate the CUDA version compatibility check
 * This simulates what happens in trtexec when CUDA versions are checked
 */

#include <iostream>
#include <cuda_runtime.h>

// Simulate the version check logic
void demonstrateVersionCheck()
{
    int32_t driverVersion = -1;
    int32_t runtimeVersion = -1;
    
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    std::cout << "=== CUDA Version Check Demonstration ===" << std::endl;
    std::cout << std::endl;
    
    if (driverStatus == cudaSuccess && runtimeStatus == cudaSuccess)
    {
        int32_t driverMajor = driverVersion / 1000;
        int32_t driverMinor = (driverVersion % 1000) / 10;
        int32_t runtimeMajor = runtimeVersion / 1000;
        int32_t runtimeMinor = (runtimeVersion % 1000) / 10;
        
        std::cout << "CUDA Driver Version: " << driverMajor << "." << driverMinor 
                  << " (version " << driverVersion << ")" << std::endl;
        std::cout << "CUDA Runtime Version: " << runtimeMajor << "." << runtimeMinor 
                  << " (version " << runtimeVersion << ")" << std::endl;
        std::cout << std::endl;
        
        if (driverVersion < runtimeVersion)
        {
            std::cout << "ERROR: Driver version is insufficient for runtime version!" << std::endl;
            std::cout << "This is the issue reported in GitHub Issue #4621" << std::endl;
        }
        else if (driverVersion - runtimeVersion > 200)
        {
            std::cout << "WARNING: Driver is significantly newer than runtime" << std::endl;
            std::cout << "This may cause compatibility issues" << std::endl;
        }
        else
        {
            std::cout << "SUCCESS: CUDA versions are compatible" << std::endl;
        }
    }
    else
    {
        std::cout << "ERROR: Failed to query CUDA versions" << std::endl;
        if (driverStatus != cudaSuccess)
        {
            std::cout << "Driver query failed: " << cudaGetErrorString(driverStatus) << std::endl;
        }
        if (runtimeStatus != cudaSuccess)
        {
            std::cout << "Runtime query failed: " << cudaGetErrorString(runtimeStatus) << std::endl;
        }
    }
    
    std::cout << std::endl;
    std::cout << "=== Fix Applied ===" << std::endl;
    std::cout << "The fix in sampleDevice.cpp now checks these versions early" << std::endl;
    std::cout << "and provides clear error messages before CUDA initialization fails." << std::endl;
}

int main()
{
    demonstrateVersionCheck();
    return 0;
}
