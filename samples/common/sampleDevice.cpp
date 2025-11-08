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

#include "sampleDevice.h"

#include <iomanip>

namespace sample
{

// Construct GPU UUID string in the same format as nvidia-smi does.
std::string getUuidString(cudaUUID_t uuid)
{
    constexpr int32_t kUUID_SIZE = sizeof(cudaUUID_t);
    static_assert(kUUID_SIZE == 16, "Unexpected size for cudaUUID_t!");

    std::ostringstream ss;
    std::vector<int32_t> const splits = {0, 4, 6, 8, 10, kUUID_SIZE};

    ss << "GPU" << std::hex << std::setfill('0');
    for (int32_t splitIdx = 0; splitIdx < static_cast<int32_t>(splits.size()) - 1; ++splitIdx)
    {
        ss << "-";
        for (int32_t byteIdx = splits[splitIdx]; byteIdx < splits[splitIdx + 1]; ++byteIdx)
        {
            ss << std::setw(2) << +static_cast<uint8_t>(uuid.bytes[byteIdx]);
        }
    }
    return ss.str();
}

void setCudaDevice(int32_t device, std::ostream& os)
{
    // Check CUDA version compatibility before attempting any device operations
    if (!checkCudaVersionCompatibility(os))
    {
        os << std::endl;
        os << "Cannot proceed due to CUDA version compatibility issues." << std::endl;
        exit(EXIT_FAILURE);
    }
    
    os << "=== Device Information ===" << std::endl;

    // Get the number of visible GPUs.
    int32_t nbDevices{-1};
    CHECK(cudaGetDeviceCount(&nbDevices));

    if (nbDevices <= 0)
    {
        os << "Cannot find any available devices (GPUs)!" << std::endl;
        exit(EXIT_FAILURE);
    }

    // Print out the GPU name and PCIe bus ID of each GPU.
    os << "Available Devices: " << std::endl;
    cudaDeviceProp properties;
    for (int32_t deviceIdx = 0; deviceIdx < nbDevices; ++deviceIdx)
    {
        cudaDeviceProp tempProperties;
        CHECK(cudaGetDeviceProperties(&tempProperties, deviceIdx));

        // clang-format off
        os << "  Device " << deviceIdx << ": \"" << tempProperties.name << "\" UUID: "
           << getUuidString(tempProperties.uuid) << std::endl;
        // clang-format on

        // Record the properties of the desired GPU.
        if (deviceIdx == device)
        {
            properties = tempProperties;
        }
    }

    // Exit with error if the requested device ID does not exist.
    if (device < 0 || device >= nbDevices)
    {
        os << "Cannot find device ID " << device << "!" << std::endl;
        exit(EXIT_FAILURE);
    }

    // Set to the corresponding GPU.
    CHECK(cudaSetDevice(device));

    // clang-format off
    os << "Selected Device: "      << properties.name                                               << std::endl;
    os << "Selected Device ID: "   << device                                                        << std::endl;
    os << "Selected Device UUID: " << getUuidString(properties.uuid)                                << std::endl;
    os << "Compute Capability: "   << properties.major << "." << properties.minor                   << std::endl;
    os << "SMs: "                  << properties.multiProcessorCount                                << std::endl;
    os << "Device Global Memory: " << (properties.totalGlobalMem >> 20) << " MiB"                   << std::endl;
    os << "Shared Memory per SM: " << (properties.sharedMemPerMultiprocessor >> 10) << " KiB"       << std::endl;
    os << "Memory Bus Width: "     << properties.memoryBusWidth << " bits"
                        << " (ECC " << (properties.ECCEnabled != 0 ? "enabled" : "disabled") << ")" << std::endl;
    int32_t clockRate = 0;
    int32_t memoryClockRate = 0;
    CHECK(cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, device));
    CHECK(cudaDeviceGetAttribute(&memoryClockRate, cudaDevAttrMemoryClockRate, device));
    os << "Application Compute Clock Rate: "   << clockRate / 1000000.0F << " GHz"       << std::endl;
    os << "Application Memory Clock Rate: "    << memoryClockRate / 1000000.0F << " GHz" << std::endl;
    os << std::endl;
    os << "Note: The application clock rates do not reflect the actual clock rates that the GPU is "
                                                                         << "currently running at." << std::endl;
    // clang-format on
}

int32_t getCudaDriverVersion()
{
    int32_t version{-1};
    CHECK(cudaDriverGetVersion(&version));
    return version;
}

int32_t getCudaRuntimeVersion()
{
    int32_t version{-1};
    CHECK(cudaRuntimeGetVersion(&version));
    return version;
}

bool checkCudaVersionCompatibility(std::ostream& os)
{
    int32_t driverVersion{-1};
    int32_t runtimeVersion{-1};
    
    // Try to get driver version - this might fail if driver is incompatible
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    if (driverStatus != cudaSuccess)
    {
        os << "=== CUDA Version Compatibility Error ===" << std::endl;
        os << "Failed to query CUDA driver version: " << cudaGetErrorString(driverStatus) << std::endl;
        os << std::endl;
        os << "This usually indicates a problem with your CUDA installation." << std::endl;
        os << "Please verify:" << std::endl;
        os << "  1. NVIDIA driver is properly installed" << std::endl;
        os << "  2. CUDA toolkit is properly installed" << std::endl;
        os << "  3. Driver and CUDA versions are compatible" << std::endl;
        return false;
    }
    
    if (runtimeStatus != cudaSuccess)
    {
        os << "=== CUDA Version Compatibility Error ===" << std::endl;
        os << "Failed to query CUDA runtime version: " << cudaGetErrorString(runtimeStatus) << std::endl;
        return false;
    }
    
    // Convert versions to major.minor format for display
    int32_t driverMajor = driverVersion / 1000;
    int32_t driverMinor = (driverVersion % 1000) / 10;
    int32_t runtimeMajor = runtimeVersion / 1000;
    int32_t runtimeMinor = (runtimeVersion % 1000) / 10;
    
    os << "=== CUDA Version Information ===" << std::endl;
    os << "CUDA Driver Version: " << driverMajor << "." << driverMinor 
       << " (version " << driverVersion << ")" << std::endl;
    os << "CUDA Runtime Version: " << runtimeMajor << "." << runtimeMinor 
       << " (version " << runtimeVersion << ")" << std::endl;
    
    // Check if driver version is sufficient for runtime
    // Driver version must be >= runtime version
    if (driverVersion < runtimeVersion)
    {
        os << std::endl;
        os << "=== CUDA Version Compatibility Error ===" << std::endl;
        os << "CUDA Driver version (" << driverMajor << "." << driverMinor 
           << ") is insufficient for CUDA Runtime version (" 
           << runtimeMajor << "." << runtimeMinor << ")" << std::endl;
        os << std::endl;
        os << "To fix this issue, you have two options:" << std::endl;
        os << "  1. Update your NVIDIA driver to support CUDA " << runtimeMajor << "." << runtimeMinor 
           << " or higher" << std::endl;
        os << "  2. Rebuild TensorRT with a CUDA runtime version that matches your driver" << std::endl;
        os << std::endl;
        os << "For more information, visit:" << std::endl;
        os << "  https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html" << std::endl;
        return false;
    }
    
    // Warn about potential compatibility issues with very new drivers and older runtimes
    // Driver version 570+ supports CUDA 12.8+, but may have issues with older runtimes
    if (driverMajor >= 12 && runtimeMajor >= 12)
    {
        int32_t versionDiff = driverVersion - runtimeVersion;
        // If driver is more than 2 minor versions ahead, warn about potential issues
        if (versionDiff > 200)
        {
            os << std::endl;
            os << "=== CUDA Version Compatibility Warning ===" << std::endl;
            os << "Your CUDA driver (" << driverMajor << "." << driverMinor 
               << ") is significantly newer than the CUDA runtime (" 
               << runtimeMajor << "." << runtimeMinor << ")" << std::endl;
            os << "While this should work, you may encounter compatibility issues." << std::endl;
            os << std::endl;
            os << "If you experience problems, consider:" << std::endl;
            os << "  1. Rebuilding TensorRT with CUDA " << driverMajor << "." << driverMinor 
               << " to match your driver" << std::endl;
            os << "  2. Using a driver version closer to CUDA " << runtimeMajor << "." << runtimeMinor 
               << std::endl;
            os << std::endl;
        }
    }
    
    os << std::endl;
    return true;
}

} // namespace sample
