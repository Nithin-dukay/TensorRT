/*
 * Test program to verify CUDA version compatibility check logic
 * This simulates the behavior without requiring actual CUDA installation
 */

#include <iostream>
#include <string>
#include <sstream>

// Simulate the version check logic
bool checkCudaVersionCompatibility_Test(int32_t driverVersion, int32_t runtimeVersion, std::ostream& os)
{
    // Convert version numbers to human-readable format
    auto formatVersion = [](int32_t version) -> std::string {
        int32_t major = version / 1000;
        int32_t minor = (version % 1000) / 10;
        return std::to_string(major) + "." + std::to_string(minor);
    };
    
    std::string driverVersionStr = formatVersion(driverVersion);
    std::string runtimeVersionStr = formatVersion(runtimeVersion);
    
    os << "CUDA Driver Version: " << driverVersionStr << " (version code: " << driverVersion << ")" << std::endl;
    os << "CUDA Runtime Version: " << runtimeVersionStr << " (version code: " << runtimeVersion << ")" << std::endl;
    
    // Check compatibility
    // CUDA driver version should be >= runtime version for forward compatibility
    if (driverVersion < runtimeVersion)
    {
        os << std::endl;
        os << "ERROR: CUDA driver version (" << driverVersionStr << ") is older than CUDA runtime version (" 
           << runtimeVersionStr << ")!" << std::endl;
        os << std::endl;
        os << "This TensorRT build was compiled with CUDA " << runtimeVersionStr 
           << " runtime, but your system has CUDA " << driverVersionStr << " driver installed." << std::endl;
        os << std::endl;
        os << "To fix this issue, you have two options:" << std::endl;
        os << "  1. Update your NVIDIA driver to version supporting CUDA " << runtimeVersionStr << " or later" << std::endl;
        os << "     Visit: https://www.nvidia.com/Download/index.aspx" << std::endl;
        os << "  2. Rebuild TensorRT with CUDA " << driverVersionStr << " or an earlier version" << std::endl;
        os << "     See: https://github.com/NVIDIA/TensorRT#build" << std::endl;
        os << std::endl;
        return false;
    }
    
    // Warn if there's a significant version mismatch (driver much newer than runtime)
    int32_t versionDiff = driverVersion - runtimeVersion;
    if (versionDiff > 1000) // More than 1 major version difference
    {
        os << std::endl;
        os << "WARNING: CUDA driver version (" << driverVersionStr << ") is significantly newer than " 
           << "CUDA runtime version (" << runtimeVersionStr << ")." << std::endl;
        os << "While this should work due to forward compatibility, you may experience issues." << std::endl;
        os << "Consider rebuilding TensorRT with CUDA " << driverVersionStr << " for optimal compatibility." << std::endl;
        os << std::endl;
    }
    
    return true;
}

int main()
{
    std::cout << "=== Test 1: Compatible versions (Driver 12.4, Runtime 12.4) ===" << std::endl;
    {
        std::ostringstream oss;
        bool result = checkCudaVersionCompatibility_Test(12040, 12040, oss);
        std::cout << oss.str();
        std::cout << "Result: " << (result ? "PASS" : "FAIL") << std::endl;
        std::cout << std::endl;
    }
    
    std::cout << "=== Test 2: Driver older than runtime (Driver 12.0, Runtime 12.4) ===" << std::endl;
    {
        std::ostringstream oss;
        bool result = checkCudaVersionCompatibility_Test(12000, 12040, oss);
        std::cout << oss.str();
        std::cout << "Result: " << (result ? "PASS" : "FAIL") << " (Expected: FAIL)" << std::endl;
        std::cout << std::endl;
    }
    
    std::cout << "=== Test 3: Driver newer than runtime - small difference (Driver 12.8, Runtime 12.4) ===" << std::endl;
    {
        std::ostringstream oss;
        bool result = checkCudaVersionCompatibility_Test(12080, 12040, oss);
        std::cout << oss.str();
        std::cout << "Result: " << (result ? "PASS" : "FAIL") << " (Expected: PASS with no warning)" << std::endl;
        std::cout << std::endl;
    }
    
    std::cout << "=== Test 4: Driver much newer than runtime (Driver 13.0, Runtime 12.4) ===" << std::endl;
    {
        std::ostringstream oss;
        bool result = checkCudaVersionCompatibility_Test(13000, 12040, oss);
        std::cout << oss.str();
        std::cout << "Result: " << (result ? "PASS" : "FAIL") << " (Expected: PASS with warning)" << std::endl;
        std::cout << std::endl;
    }
    
    std::cout << "=== Test 5: Issue #4621 scenario (Driver 570/12.8, Runtime 12.4) ===" << std::endl;
    {
        std::ostringstream oss;
        // CUDA driver 570 corresponds to CUDA 12.8
        bool result = checkCudaVersionCompatibility_Test(12080, 12040, oss);
        std::cout << oss.str();
        std::cout << "Result: " << (result ? "PASS" : "FAIL") << " (Expected: PASS - forward compatible)" << std::endl;
        std::cout << std::endl;
    }
    
    return 0;
}
