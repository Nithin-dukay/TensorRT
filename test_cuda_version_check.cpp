/*
 * Test program to demonstrate the CUDA version checking fix for Issue #4621
 * 
 * This program simulates the version checking logic without requiring actual CUDA hardware.
 * It demonstrates the improved error messages and diagnostics.
 */

#include <iostream>
#include <iomanip>

// Simulate CUDA version checking
void simulateVersionCheck(int driverVersion, int runtimeVersion, std::ostream& os)
{
    os << "=== Simulated CUDA Version Check ===" << std::endl;
    os << "Driver Version:  " << (driverVersion / 1000) << "." 
       << ((driverVersion % 1000) / 10) << " (code: " << driverVersion << ")" << std::endl;
    os << "Runtime Version: " << (runtimeVersion / 1000) << "." 
       << ((runtimeVersion % 1000) / 10) << " (code: " << runtimeVersion << ")" << std::endl;
    os << std::endl;
    
    if (driverVersion < runtimeVersion)
    {
        os << "WARNING: CUDA Driver/Runtime Version Mismatch Detected!" << std::endl;
        os << "  CUDA Driver Version:  " << (driverVersion / 1000) << "." 
           << ((driverVersion % 1000) / 10) << std::endl;
        os << "  CUDA Runtime Version: " << (runtimeVersion / 1000) << "." 
           << ((runtimeVersion % 1000) / 10) << std::endl;
        os << std::endl;
        os << "The CUDA driver version is older than the CUDA runtime version used to build this application." << std::endl;
        os << "This may cause initialization failures." << std::endl;
        os << std::endl;
        os << "Recommended actions:" << std::endl;
        os << "  1. Update your NVIDIA driver to version supporting CUDA " << (runtimeVersion / 1000) << "." 
           << ((runtimeVersion % 1000) / 10) << " or higher" << std::endl;
        os << "  2. Or rebuild TensorRT with CUDA " << (driverVersion / 1000) << "." 
           << ((driverVersion % 1000) / 10) << " toolkit to match your driver" << std::endl;
        os << "  3. Visit: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/" << std::endl;
    }
    else if (driverVersion > runtimeVersion)
    {
        os << "INFO: CUDA Driver version (" << (driverVersion / 1000) << "." 
           << ((driverVersion % 1000) / 10) << ") is newer than Runtime version (" 
           << (runtimeVersion / 1000) << "." << ((runtimeVersion % 1000) / 10) 
           << "). This is typically fine due to forward compatibility." << std::endl;
    }
    else
    {
        os << "SUCCESS: CUDA Driver and Runtime versions match perfectly." << std::endl;
    }
    
    os << std::endl;
}

int main()
{
    std::cout << "CUDA Version Compatibility Check - Test Cases" << std::endl;
    std::cout << "=============================================" << std::endl;
    std::cout << std::endl;
    
    // Test Case 1: Issue #4621 - Driver 570 (CUDA 12.8) with Runtime 12.4
    std::cout << "Test Case 1: Issue #4621 Scenario" << std::endl;
    std::cout << "Driver 570 (CUDA 12.8) with TensorRT built using CUDA 12.4" << std::endl;
    std::cout << "-----------------------------------------------------------" << std::endl;
    simulateVersionCheck(12080, 12040, std::cout);  // 12.8 driver, 12.4 runtime
    
    // Test Case 2: Driver older than runtime (problematic)
    std::cout << "Test Case 2: Problematic Scenario" << std::endl;
    std::cout << "Driver CUDA 12.2 with TensorRT built using CUDA 12.4" << std::endl;
    std::cout << "-----------------------------------------------------------" << std::endl;
    simulateVersionCheck(12020, 12040, std::cout);  // 12.2 driver, 12.4 runtime
    
    // Test Case 3: Versions match (ideal)
    std::cout << "Test Case 3: Ideal Scenario" << std::endl;
    std::cout << "Driver CUDA 12.4 with TensorRT built using CUDA 12.4" << std::endl;
    std::cout << "-----------------------------------------------------------" << std::endl;
    simulateVersionCheck(12040, 12040, std::cout);  // 12.4 driver, 12.4 runtime
    
    // Test Case 4: Very old driver (will definitely fail)
    std::cout << "Test Case 4: Very Old Driver" << std::endl;
    std::cout << "Driver CUDA 11.8 with TensorRT built using CUDA 12.4" << std::endl;
    std::cout << "-----------------------------------------------------------" << std::endl;
    simulateVersionCheck(11080, 12040, std::cout);  // 11.8 driver, 12.4 runtime
    
    return 0;
}
