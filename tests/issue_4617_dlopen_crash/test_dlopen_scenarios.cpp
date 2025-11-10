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
//! \file test_dlopen_scenarios.cpp
//! \brief Unit tests for various dlopen/dlclose scenarios with TensorRT
//!
//! These tests verify different usage patterns and workarounds for Issue #4617
//!

#include <dlfcn.h>
#include <iostream>
#include <cassert>
#include <cstring>
#include <vector>
#include <functional>

// Test result structure
struct TestResult
{
    std::string name;
    bool passed;
    std::string message;
};

// Test registry
std::vector<TestResult> g_testResults;

// Helper macro for test assertions
#define TEST_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            std::cerr << "ASSERTION FAILED: " << message << std::endl; \
            return false; \
        } \
    } while(0)

//!
//! \brief Test 1: Basic dlopen/dlclose (reproduces the crash)
//!
bool test_basic_dlopen_dlclose()
{
    std::cout << "\n[TEST 1] Basic dlopen/dlclose" << std::endl;
    
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);
    TEST_ASSERT(handle != nullptr, "Failed to load library");
    
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
    TEST_ASSERT(test_func != nullptr, "Failed to find test function");
    
    int result = test_func();
    TEST_ASSERT(result == 0, "Test function failed");
    
    // This dlclose may cause a crash on exit due to Issue #4617
    int close_result = dlclose(handle);
    TEST_ASSERT(close_result == 0, "Failed to close library");
    
    std::cout << "  PASS: Basic dlopen/dlclose completed" << std::endl;
    std::cout << "  NOTE: Crash may occur during program exit" << std::endl;
    return true;
}

//!
//! \brief Test 2: dlopen with RTLD_NODELETE (workaround)
//!
bool test_dlopen_with_nodelete()
{
    std::cout << "\n[TEST 2] dlopen with RTLD_NODELETE (workaround)" << std::endl;
    
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
    TEST_ASSERT(handle != nullptr, "Failed to load library with RTLD_NODELETE");
    
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
    TEST_ASSERT(test_func != nullptr, "Failed to find test function");
    
    int result = test_func();
    TEST_ASSERT(result == 0, "Test function failed");
    
    // With RTLD_NODELETE, the library won't be unloaded, avoiding the crash
    int close_result = dlclose(handle);
    TEST_ASSERT(close_result == 0, "Failed to close library");
    
    std::cout << "  PASS: RTLD_NODELETE workaround successful" << std::endl;
    return true;
}

//!
//! \brief Test 3: Multiple dlopen/dlclose cycles
//!
bool test_multiple_dlopen_cycles()
{
    std::cout << "\n[TEST 3] Multiple dlopen/dlclose cycles" << std::endl;
    
    const int NUM_CYCLES = 3;
    for (int i = 0; i < NUM_CYCLES; ++i)
    {
        std::cout << "  Cycle " << (i + 1) << "/" << NUM_CYCLES << std::endl;
        
        void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
        TEST_ASSERT(handle != nullptr, "Failed to load library in cycle");
        
        typedef int (*test_func_t)();
        test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
        TEST_ASSERT(test_func != nullptr, "Failed to find test function in cycle");
        
        int result = test_func();
        TEST_ASSERT(result == 0, "Test function failed in cycle");
        
        int close_result = dlclose(handle);
        TEST_ASSERT(close_result == 0, "Failed to close library in cycle");
    }
    
    std::cout << "  PASS: Multiple cycles completed successfully" << std::endl;
    return true;
}

//!
//! \brief Test 4: dlopen without dlclose (workaround)
//!
bool test_dlopen_without_dlclose()
{
    std::cout << "\n[TEST 4] dlopen without dlclose (workaround)" << std::endl;
    
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);
    TEST_ASSERT(handle != nullptr, "Failed to load library");
    
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
    TEST_ASSERT(test_func != nullptr, "Failed to find test function");
    
    int result = test_func();
    TEST_ASSERT(result == 0, "Test function failed");
    
    // Don't call dlclose - let OS clean up on exit
    // This avoids the crash but leaks the handle
    
    std::cout << "  PASS: Library loaded without dlclose" << std::endl;
    std::cout << "  NOTE: Library will be cleaned up by OS on exit" << std::endl;
    return true;
}

//!
//! \brief Test 5: Verify library symbols are accessible
//!
bool test_library_symbols()
{
    std::cout << "\n[TEST 5] Verify library symbols" << std::endl;
    
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
    TEST_ASSERT(handle != nullptr, "Failed to load library");
    
    // Check for the test function
    void* sym = dlsym(handle, "test_tensorrt_builder");
    TEST_ASSERT(sym != nullptr, "Failed to find test_tensorrt_builder symbol");
    
    // Verify we can call it
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(sym);
    int result = test_func();
    TEST_ASSERT(result == 0, "Test function execution failed");
    
    dlclose(handle);
    
    std::cout << "  PASS: Library symbols verified" << std::endl;
    return true;
}

//!
//! \brief Test 6: RTLD_GLOBAL flag test
//!
bool test_rtld_global()
{
    std::cout << "\n[TEST 6] RTLD_GLOBAL flag test" << std::endl;
    
    void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_GLOBAL | RTLD_NODELETE);
    TEST_ASSERT(handle != nullptr, "Failed to load library with RTLD_GLOBAL");
    
    typedef int (*test_func_t)();
    test_func_t test_func = reinterpret_cast<test_func_t>(dlsym(handle, "test_tensorrt_builder"));
    TEST_ASSERT(test_func != nullptr, "Failed to find test function");
    
    int result = test_func();
    TEST_ASSERT(result == 0, "Test function failed");
    
    dlclose(handle);
    
    std::cout << "  PASS: RTLD_GLOBAL flag test successful" << std::endl;
    return true;
}

//!
//! \brief Run all tests
//!
void run_all_tests()
{
    std::cout << "========================================" << std::endl;
    std::cout << "TensorRT Issue #4617 - Unit Tests" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Define test cases
    struct TestCase {
        std::string name;
        std::function<bool()> func;
        bool is_crash_test;
    };
    
    std::vector<TestCase> tests = {
        {"Basic dlopen/dlclose", test_basic_dlopen_dlclose, true},
        {"dlopen with RTLD_NODELETE", test_dlopen_with_nodelete, false},
        {"Multiple dlopen cycles", test_multiple_dlopen_cycles, false},
        {"dlopen without dlclose", test_dlopen_without_dlclose, false},
        {"Library symbols verification", test_library_symbols, false},
        {"RTLD_GLOBAL flag", test_rtld_global, false}
    };
    
    int passed = 0;
    int failed = 0;
    
    for (const auto& test : tests)
    {
        try
        {
            if (test.func())
            {
                g_testResults.push_back({test.name, true, "Success"});
                passed++;
            }
            else
            {
                g_testResults.push_back({test.name, false, "Test returned false"});
                failed++;
            }
        }
        catch (const std::exception& e)
        {
            g_testResults.push_back({test.name, false, std::string("Exception: ") + e.what()});
            failed++;
        }
        catch (...)
        {
            g_testResults.push_back({test.name, false, "Unknown exception"});
            failed++;
        }
    }
    
    // Print summary
    std::cout << "\n========================================" << std::endl;
    std::cout << "Test Summary" << std::endl;
    std::cout << "========================================" << std::endl;
    
    for (const auto& result : g_testResults)
    {
        std::cout << "[" << (result.passed ? "PASS" : "FAIL") << "] " 
                  << result.name << ": " << result.message << std::endl;
    }
    
    std::cout << "\nTotal: " << (passed + failed) << " tests" << std::endl;
    std::cout << "Passed: " << passed << std::endl;
    std::cout << "Failed: " << failed << std::endl;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "IMPORTANT NOTES:" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "1. Test 1 (Basic dlopen/dlclose) may cause a crash" << std::endl;
    std::cout << "   during program exit due to Issue #4617" << std::endl;
    std::cout << "2. Tests 2-6 use workarounds to avoid the crash" << std::endl;
    std::cout << "3. If the program crashes after this message," << std::endl;
    std::cout << "   it confirms Issue #4617 exists" << std::endl;
    std::cout << "========================================" << std::endl;
}

int main(int argc, char** argv)
{
    // Check if library exists
    void* check_handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NOLOAD);
    if (check_handle == nullptr)
    {
        // Library not loaded, try to load it to check if it exists
        check_handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
        if (check_handle == nullptr)
        {
            std::cerr << "ERROR: libtrt_wrapper.so not found. Please build it first." << std::endl;
            std::cerr << "Run: make" << std::endl;
            return 1;
        }
        dlclose(check_handle);
    }
    else
    {
        dlclose(check_handle);
    }
    
    run_all_tests();
    
    return 0;
}
