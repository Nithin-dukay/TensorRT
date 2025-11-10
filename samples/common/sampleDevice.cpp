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

} // namespace sample
