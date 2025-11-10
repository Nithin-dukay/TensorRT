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

// Check CUDA driver and runtime version compatibility before any CUDA API calls
// that trigger initialization. This prevents cryptic initialization failures.
static void checkCudaVersionCompatibility(std::ostream& os)
{
    // Get the CUDA driver version without triggering full CUDA initialization
    int32_t driverVersion{0};
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    
    if (driverStatus != cudaSuccess)
    {
        os << "Error: Failed to query CUDA driver version." << std::endl;
        os << "CUDA Error: " << cudaGetErrorString(driverStatus) << std::endl;
        os << "Please ensure NVIDIA drivers are properly installed." << std::endl;
        os << "Installation guide: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html" << std::endl;
        exit(EXIT_FAILURE);
    }

    // CUDART_VERSION is the compile-time CUDA runtime version
    int32_t runtimeVersion = CUDART_VERSION;
    
    // Convert versions to human-readable format (e.g., 12040 -> 12.4)
    auto formatVersion = [](int32_t version) -> std::string {
        int32_t major = version / 1000;
        int32_t minor = (version % 1000) / 10;
        return std::to_string(major) + "." + std::to_string(minor);
    };

    // CUDA driver must be >= CUDA runtime version
    // The driver version represents the maximum CUDA version it supports
    if (driverVersion < runtimeVersion)
    {
        os << "Error: CUDA driver version is insufficient for CUDA runtime version." << std::endl;
        os << std::endl;
        os << "  CUDA Driver Version:  " << formatVersion(driverVersion) 
           << " (supports CUDA " << formatVersion(driverVersion) << ")" << std::endl;
        os << "  CUDA Runtime Version: " << formatVersion(runtimeVersion) 
           << " (required by this build)" << std::endl;
        os << std::endl;
        os << "To resolve this issue, you have two options:" << std::endl;
        os << "  1. Upgrade your NVIDIA driver to support CUDA " << formatVersion(runtimeVersion) << " or higher" << std::endl;
        os << "     Download from: https://www.nvidia.com/Download/index.aspx" << std::endl;
        os << "  2. Rebuild TensorRT with CUDA " << formatVersion(driverVersion) << " or lower to match your driver" << std::endl;
        os << "     Use: cmake .. -DCUDA_VERSION=" << formatVersion(driverVersion) << " ..." << std::endl;
        os << std::endl;
        os << "For more information, see:" << std::endl;
        os << "  http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html" << std::endl;
        exit(EXIT_FAILURE);
    }
}

void setCudaDevice(int32_t device, std::ostream& os)
{
    os << "=== Device Information ===" << std::endl;

    // Check CUDA version compatibility before any CUDA calls that trigger initialization
    checkCudaVersionCompatibility(os);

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

} // namespace sample
