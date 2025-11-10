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

//!
//! test.cpp
//! This program reproduces GitHub Issue #4617: crash when TensorRT 10.1x
//! is used from a dynamic library loaded via dlopen().
//!
//! The crash occurs during program termination when:
//! 1. A shared library uses TensorRT (specifically IBuilder)
//! 2. The library is loaded via dlopen()
//! 3. The library is unloaded via dlclose()
//! 4. The program exits
//!
//! At step 4, TensorRT's static destructors try to dlclose()
//! libnvinfer_builder_resource.so, but this happens after the library
//! containing the destructor code has been unloaded, causing a crash.
//!

#include <dlfcn.h>
#include <iostream>
#include <cstdlib>

typedef int (*InitFunc)();
typedef void (*CleanupFunc)();

int main(int argc, char** argv)
{
    std::cout << "=== TensorRT dlopen() Crash Reproducer ===" << std::endl;
    std::cout << "Testing GitHub Issue #4617" << std::endl;
    std::cout << std::endl;

    // Determine library name
    const char* libName = "./libtensorrt_user.so";
    if (argc > 1)
    {
        libName = argv[1];
    }

    std::cout << "[test] Loading library: " << libName << std::endl;
    
    // Load the library that uses TensorRT
    // Using RTLD_LAZY | RTLD_LOCAL to simulate typical plugin loading
    void* handle = dlopen(libName, RTLD_LAZY | RTLD_LOCAL);
    
    if (!handle)
    {
        std::cerr << "[test] ERROR: Failed to load library: " << dlerror() << std::endl;
        return 1;
    }
    
    std::cout << "[test] Library loaded successfully" << std::endl;
    
    // Clear any existing error
    dlerror();
    
    // Get the initialization function
    InitFunc initFunc = reinterpret_cast<InitFunc>(dlsym(handle, "initializeTensorRT"));
    const char* dlsym_error = dlerror();
    if (dlsym_error)
    {
        std::cerr << "[test] ERROR: Cannot load symbol 'initializeTensorRT': " << dlsym_error << std::endl;
        dlclose(handle);
        return 1;
    }
    
    std::cout << "[test] Calling initializeTensorRT()..." << std::endl;
    
    // Call the function that uses TensorRT
    int result = initFunc();
    
    if (result != 0)
    {
        std::cerr << "[test] ERROR: initializeTensorRT() failed with code " << result << std::endl;
        dlclose(handle);
        return 1;
    }
    
    std::cout << "[test] initializeTensorRT() completed successfully" << std::endl;
    
    // Get the cleanup function (optional)
    CleanupFunc cleanupFunc = reinterpret_cast<CleanupFunc>(dlsym(handle, "cleanupTensorRT"));
    if (cleanupFunc)
    {
        std::cout << "[test] Calling cleanupTensorRT()..." << std::endl;
        cleanupFunc();
    }
    
    std::cout << "[test] Unloading library with dlclose()..." << std::endl;
    
    // This is where the problem manifests
    // After dlclose(), the library code is unmapped from memory
    if (dlclose(handle) != 0)
    {
        std::cerr << "[test] ERROR: dlclose() failed: " << dlerror() << std::endl;
        return 1;
    }
    
    std::cout << "[test] Library unloaded successfully" << std::endl;
    std::cout << "[test] Exiting program..." << std::endl;
    std::cout << std::endl;
    std::cout << "=== If the program crashes after this point ===" << std::endl;
    std::cout << "=== it confirms GitHub Issue #4617 ===" << std::endl;
    std::cout << std::endl;
    
    // The crash typically occurs here during exit, when TensorRT's static
    // destructors try to execute code that was in the unloaded library
    return 0;
}
