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
//! \file test.cpp
//! \brief Test reproducer for GitHub Issue #4617
//!
//! This test demonstrates the crash that occurs when TensorRT is used from
//! a dynamic library loaded with dlopen(). The crash happens during program
//! termination when TensorRT calls dlclose() on libnvinfer_builder_resource.so
//! from a static C++ destructor.
//!

#include <dlfcn.h>
#include <iostream>
#include <cstdlib>

int main(int argc, char** argv)
{
    std::cout << "=== TensorRT dlopen() Crash Test (Issue #4617) ===" << std::endl;
    std::cout << "Loading TensorRT wrapper library..." << std::endl;

    // Load the dynamic library that uses TensorRT
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);
    if (!handle)
    {
        std::cerr << "ERROR: Failed to load libtrt_wrapper.so: " << dlerror() << std::endl;
        return 1;
    }

    std::cout << "Library loaded successfully." << std::endl;

    // Get the test function from the library
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
    if (!test_func)
    {
        std::cerr << "ERROR: Failed to find test_tensorrt_builder symbol: " << dlerror() << std::endl;
        dlclose(handle);
        return 1;
    }

    std::cout << "Calling TensorRT builder test..." << std::endl;
    int result = test_func();
    std::cout << "Test function returned: " << result << std::endl;

    // Close the library - this is where the crash typically occurs
    // during program exit due to destructor ordering issues
    std::cout << "Closing library..." << std::endl;
    if (dlclose(handle) != 0)
    {
        std::cerr << "ERROR: Failed to close library: " << dlerror() << std::endl;
        return 1;
    }

    std::cout << "Library closed successfully." << std::endl;
    std::cout << "Exiting program..." << std::endl;
    std::cout << "NOTE: If the program crashes after this message, it's due to Issue #4617" << std::endl;

    // The crash typically occurs here during static destructor execution
    return 0;
}
