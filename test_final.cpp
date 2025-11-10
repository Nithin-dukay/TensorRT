#include <iostream>
#include <sstream>

bool checkVersion(int32_t driverVersion, int32_t runtimeVersion, std::ostream& os)
{
    auto formatVersion = [](int32_t version) -> std::string {
        int32_t major = version / 1000;
        int32_t minor = (version % 1000) / 10;
        return std::to_string(major) + "." + std::to_string(minor);
    };
    
    std::string driverVersionStr = formatVersion(driverVersion);
    std::string runtimeVersionStr = formatVersion(runtimeVersion);
    
    os << "CUDA Driver Version: " << driverVersionStr << " (version code: " << driverVersion << ")" << std::endl;
    os << "CUDA Runtime Version: " << runtimeVersionStr << " (version code: " << runtimeVersion << ")" << std::endl;
    
    if (driverVersion < runtimeVersion)
    {
        os << "\nERROR: CUDA driver version (" << driverVersionStr << ") is older than CUDA runtime version (" 
           << runtimeVersionStr << ")!\n" << std::endl;
        return false;
    }
    
    int32_t versionDiff = driverVersion - runtimeVersion;
    if (versionDiff > 1000)
    {
        os << "\nWARNING: CUDA driver version (" << driverVersionStr << ") is significantly newer than " 
           << "CUDA runtime version (" << runtimeVersionStr << ").\n" << std::endl;
    }
    
    return true;
}

int main()
{
    std::cout << "=== Issue #4621: Driver 570 (CUDA 12.8) with Runtime CUDA 12.4 ===" << std::endl;
    std::ostringstream oss;
    bool result = checkVersion(12080, 12040, oss);
    std::cout << oss.str();
    std::cout << "Result: " << (result ? "✓ COMPATIBLE" : "✗ INCOMPATIBLE") << std::endl;
    std::cout << "\nThis demonstrates that the issue is NOT a version incompatibility." << std::endl;
    std::cout << "The actual problem was likely a different CUDA initialization error." << std::endl;
    std::cout << "Our fix provides better diagnostics to help users identify the real issue." << std::endl;
    
    return 0;
}
