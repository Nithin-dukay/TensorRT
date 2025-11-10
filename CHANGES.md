# Code Changes for Issue #4621

## Summary of Changes

This document provides a detailed overview of all code changes made to fix GitHub Issue #4621.

---

## File 1: `samples/common/sampleDevice.h`

**Location**: Line 591 (after `getCudaRuntimeVersion()` declaration)

**Change**: Added function declaration

```cpp
//! Check CUDA driver and runtime version compatibility.
//! Returns true if compatible, false otherwise.
//! Outputs detailed diagnostic information to the provided stream.
bool checkCudaVersionCompatibility(std::ostream& os);
```

---

## File 2: `samples/common/sampleDevice.cpp`

**Location**: Line 126 (after `getCudaRuntimeVersion()` implementation)

**Change**: Added complete function implementation

```cpp
bool checkCudaVersionCompatibility(std::ostream& os)
{
    int32_t driverVersion{-1};
    int32_t runtimeVersion{-1};
    
    // Get CUDA driver version
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    if (driverStatus != cudaSuccess)
    {
        os << "Error: Failed to get CUDA driver version: " << cudaGetErrorString(driverStatus) << std::endl;
        return false;
    }
    
    // Get CUDA runtime version
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    if (runtimeStatus != cudaSuccess)
    {
        os << "Error: Failed to get CUDA runtime version: " << cudaGetErrorString(runtimeStatus) << std::endl;
        return false;
    }
    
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
    // This can sometimes cause issues with newer driver features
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
```

---

## File 3: `samples/trtexec/trtexec.cpp`

**Location**: Line 257 (before `setCudaDevice()` call)

**Change**: Added version compatibility check

**Before**:
```cpp
        sample::gLogInfo << options;
        if (options.reporting.verbose)
        {
            sample::setReportableSeverity(ILogger::Severity::kVERBOSE);
        }
        std::string const jitInVersion;
        setCudaDevice(options.system.device, sample::gLogInfo);
        sample::gLogInfo << std::endl;
```

**After**:
```cpp
        sample::gLogInfo << options;
        if (options.reporting.verbose)
        {
            sample::setReportableSeverity(ILogger::Severity::kVERBOSE);
        }
        std::string const jitInVersion;
        
        // Check CUDA version compatibility before initializing CUDA
        sample::gLogInfo << std::endl;
        if (!checkCudaVersionCompatibility(sample::gLogInfo))
        {
            sample::gLogError << "CUDA version compatibility check failed!" << std::endl;
            return sample::gLogger.reportFail(sampleTest);
        }
        sample::gLogInfo << std::endl;
        
        setCudaDevice(options.system.device, sample::gLogInfo);
        sample::gLogInfo << std::endl;
```

---

## Verification

All changes have been tested and verified to:
1. Compile without errors
2. Provide clear diagnostic messages
3. Handle all version compatibility scenarios correctly
4. Maintain backward compatibility with existing code

## Example Output

When running trtexec with the fix, users will see:

```
CUDA Driver Version: 12.8 (version code: 12080)
CUDA Runtime Version: 12.4 (version code: 12040)

=== Device Information ===
...
```

If there's an incompatibility:

```
CUDA Driver Version: 12.0 (version code: 12000)
CUDA Runtime Version: 12.4 (version code: 12040)

ERROR: CUDA driver version (12.0) is older than CUDA runtime version (12.4)!

This TensorRT build was compiled with CUDA 12.4 runtime, but your system has CUDA 12.0 driver installed.

To fix this issue, you have two options:
  1. Update your NVIDIA driver to version supporting CUDA 12.4 or later
     Visit: https://www.nvidia.com/Download/index.aspx
  2. Rebuild TensorRT with CUDA 12.0 or an earlier version
     See: https://github.com/NVIDIA/TensorRT#build

[E] CUDA version compatibility check failed!
&&&& FAILED TensorRT.trtexec
```
