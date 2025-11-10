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
//! \file test_main.cpp
//! \brief Reproducer for GitHub Issue #4617: crash if TensorRT 10.1x is used from a dynamic library
//!
//! This program demonstrates the crash that occurs when TensorRT is used from a dynamically
//! loaded library (via dlopen). The crash happens at program exit when TensorRT's static
//! destructor calls dlclose() on libnvinfer_builder_resource.so.
//!

#include <dlfcn.h>
#include <iostream>
#include <cstdlib>

int main(int argc, char** argv)
{
    std::cout << "=== TensorRT dlopen() Crash Reproducer (Issue #4617) ===" << std::endl;
    std::cout << "This test demonstrates the crash when TensorRT is used from a dynamically loaded library." << std::endl;
    std::cout << std::endl;

    // Determine which mode to use
    bool useWorkaround = false;
    if (argc > 1 && std::string(argv[1]) == "--workaround")
    {
        useWorkaround = true;
        std::cout << "Running with RTLD_NODELETE workaround..." << std::endl;
    }
    else
    {
        std::cout << "Running without workaround (may crash on exit)..." << std::endl;
        std::cout << "Use --workaround flag to test the fix." << std::endl;
    }
    std::cout << std::endl;

    // Load the shared library that uses TensorRT
    const char* libName = "./libtensorrt_user.so";
    int flags = RTLD_LAZY;
    
    if (useWorkaround)
    {
        // WORKAROUND: Use RTLD_NODELETE to prevent the library from being unloaded
        // This avoids the crash caused by TensorRT's static destructor calling dlclose()
        flags |= RTLD_NODELETE;
    }

    std::cout << "Loading library: " << libName << std::endl;
    void* handle = dlopen(libName, flags);
    
    if (!handle)
    {
        std::cerr << "ERROR: Failed to load library: " << dlerror() << std::endl;
        return 1;
    }
    std::cout << "Library loaded successfully." << std::endl;

    // Get the function pointer
    typedef int (*TestFuncType)();
    TestFuncType testFunc = reinterpret_cast<TestFuncType>(dlsym(handle, "testTensorRT"));
    
    if (!testFunc)
    {
        std::cerr << "ERROR: Failed to find testTensorRT function: " << dlerror() << std::endl;
        dlclose(handle);
        return 1;
    }

    // Call the function that uses TensorRT
    std::cout << "Calling testTensorRT()..." << std::endl;
    int result = testFunc();
    std::cout << "testTensorRT() returned: " << result << std::endl;
    std::cout << std::endl;

    // Close the library
    std::cout << "Closing library..." << std::endl;
    if (dlclose(handle) != 0)
    {
        std::cerr << "WARNING: dlclose failed: " << dlerror() << std::endl;
    }
    else
    {
        std::cout << "Library closed successfully." << std::endl;
    }

    std::cout << std::endl;
    std::cout << "Main function completed. Exiting..." << std::endl;
    std::cout << "If the program crashes now, it's due to TensorRT's static destructor issue." << std::endl;
    
    return 0;
}
