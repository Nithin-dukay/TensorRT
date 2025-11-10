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
//! \file test_with_workaround.cpp
//! \brief Test with workaround for GitHub Issue #4617
//!
//! This version uses RTLD_NODELETE to prevent the crash
//!

#include <dlfcn.h>
#include <iostream>
#include <cstdlib>

int main(int argc, char** argv)
{
    std::cout << "=== TensorRT dlopen() Test WITH Workaround (Issue #4617) ===" << std::endl;
    std::cout << "Using RTLD_NODELETE flag to prevent crash..." << std::endl;
    std::cout << "Loading TensorRT wrapper library..." << std::endl;

    // WORKAROUND: Use RTLD_NODELETE flag
    // This prevents the library from being unloaded, avoiding the destructor ordering issue
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
    if (!handle)
    {
        std::cerr << "ERROR: Failed to load libtrt_wrapper.so: " << dlerror() << std::endl;
        return 1;
    }

    std::cout << "Library loaded successfully with RTLD_NODELETE." << std::endl;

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

    // Close the library - with RTLD_NODELETE, it won't actually be unloaded
    std::cout << "Closing library..." << std::endl;
    if (dlclose(handle) != 0)
    {
        std::cerr << "ERROR: Failed to close library: " << dlerror() << std::endl;
        return 1;
    }

    std::cout << "Library closed successfully." << std::endl;
    std::cout << "Exiting program..." << std::endl;
    std::cout << "SUCCESS: Program should exit cleanly without crash!" << std::endl;

    return 0;
}
