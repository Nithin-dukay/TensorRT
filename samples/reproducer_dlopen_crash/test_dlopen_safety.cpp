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
//! \file test_dlopen_safety.cpp
//! \brief Unit test for validating safe dlopen/dlclose behavior with TensorRT
//!
//! This test validates that TensorRT can be safely used from dynamically loaded
//! libraries without crashes during library unload. This test should pass once
//! NVIDIA fixes issue #4617.
//!

#include <dlfcn.h>
#include <iostream>
#include <cassert>
#include <cstdlib>
#include <signal.h>
#include <setjmp.h>

// Global variables for signal handling
static sigjmp_buf jumpBuffer;
static volatile sig_atomic_t crashDetected = 0;

// Signal handler for catching crashes
void signalHandler(int signum)
{
    crashDetected = 1;
    siglongjmp(jumpBuffer, signum);
}

// Test result structure
struct TestResult
{
    bool passed;
    std::string message;
};

//!
//! \brief Test basic dlopen/dlclose without workaround
//!
TestResult testBasicDlopen()
{
    std::cout << "\n[TEST] Basic dlopen/dlclose test..." << std::endl;
    
    const char* libName = "./libtensorrt_user.so";
    void* handle = dlopen(libName, RTLD_LAZY);
    
    if (!handle)
    {
        return {false, std::string("Failed to load library: ") + dlerror()};
    }
    
    typedef int (*TestFuncType)();
    TestFuncType testFunc = reinterpret_cast<TestFuncType>(dlsym(handle, "testTensorRT"));
    
    if (!testFunc)
    {
        dlclose(handle);
        return {false, std::string("Failed to find testTensorRT: ") + dlerror()};
    }
    
    int result = testFunc();
    if (result != 0)
    {
        dlclose(handle);
        return {false, "testTensorRT() failed"};
    }
    
    if (dlclose(handle) != 0)
    {
        return {false, std::string("dlclose failed: ") + dlerror()};
    }
    
    return {true, "Basic dlopen/dlclose succeeded"};
}

//!
//! \brief Test multiple load/unload cycles
//!
TestResult testMultipleCycles()
{
    std::cout << "\n[TEST] Multiple load/unload cycles test..." << std::endl;
    
    const int numCycles = 5;
    for (int i = 0; i < numCycles; ++i)
    {
        std::cout << "  Cycle " << (i + 1) << "/" << numCycles << std::endl;
        
        void* handle = dlopen("./libtensorrt_user.so", RTLD_LAZY);
        if (!handle)
        {
            return {false, std::string("Cycle ") + std::to_string(i) + " load failed"};
        }
        
        typedef int (*TestFuncType)();
        TestFuncType testFunc = reinterpret_cast<TestFuncType>(dlsym(handle, "testTensorRT"));
        
        if (!testFunc || testFunc() != 0)
        {
            dlclose(handle);
            return {false, std::string("Cycle ") + std::to_string(i) + " execution failed"};
        }
        
        if (dlclose(handle) != 0)
        {
            return {false, std::string("Cycle ") + std::to_string(i) + " unload failed"};
        }
    }
    
    return {true, std::string("All ") + std::to_string(numCycles) + " cycles succeeded"};
}

//!
//! \brief Test with RTLD_NODELETE workaround
//!
TestResult testWithWorkaround()
{
    std::cout << "\n[TEST] RTLD_NODELETE workaround test..." << std::endl;
    
    void* handle = dlopen("./libtensorrt_user.so", RTLD_LAZY | RTLD_NODELETE);
    
    if (!handle)
    {
        return {false, std::string("Failed to load with RTLD_NODELETE: ") + dlerror()};
    }
    
    typedef int (*TestFuncType)();
    TestFuncType testFunc = reinterpret_cast<TestFuncType>(dlsym(handle, "testTensorRT"));
    
    if (!testFunc || testFunc() != 0)
    {
        dlclose(handle);
        return {false, "testTensorRT() failed with workaround"};
    }
    
    if (dlclose(handle) != 0)
    {
        return {false, std::string("dlclose failed with workaround: ") + dlerror()};
    }
    
    return {true, "RTLD_NODELETE workaround succeeded"};
}

//!
//! \brief Test RAII pattern
//!
TestResult testRAIIPattern()
{
    std::cout << "\n[TEST] RAII pattern test..." << std::endl;
    
    void* handle = dlopen("./libtensorrt_user.so", RTLD_LAZY);
    
    if (!handle)
    {
        return {false, std::string("Failed to load library: ") + dlerror()};
    }
    
    typedef int (*TestFuncType)();
    TestFuncType testFunc = reinterpret_cast<TestFuncType>(dlsym(handle, "testTensorRTWithRAII"));
    
    if (!testFunc)
    {
        dlclose(handle);
        return {false, "Failed to find testTensorRTWithRAII"};
    }
    
    int result = testFunc();
    if (result != 0)
    {
        dlclose(handle);
        return {false, "testTensorRTWithRAII() failed"};
    }
    
    if (dlclose(handle) != 0)
    {
        return {false, std::string("dlclose failed: ") + dlerror()};
    }
    
    return {true, "RAII pattern test succeeded"};
}

//!
//! \brief Main test runner
//!
int main(int argc, char** argv)
{
    std::cout << "========================================" << std::endl;
    std::cout << "TensorRT dlopen() Safety Test Suite" << std::endl;
    std::cout << "GitHub Issue #4617" << std::endl;
    std::cout << "========================================" << std::endl;
    
    bool runCrashTests = false;
    if (argc > 1 && std::string(argv[1]) == "--include-crash-tests")
    {
        runCrashTests = true;
        std::cout << "\nWARNING: Running tests that may crash!" << std::endl;
    }
    else
    {
        std::cout << "\nNote: Use --include-crash-tests to run tests that may crash" << std::endl;
    }
    
    int totalTests = 0;
    int passedTests = 0;
    
    // Test 1: Workaround test (should always pass)
    {
        totalTests++;
        TestResult result = testWithWorkaround();
        std::cout << "\n[RESULT] " << (result.passed ? "PASS" : "FAIL") 
                  << ": " << result.message << std::endl;
        if (result.passed) passedTests++;
    }
    
    // Test 2: RAII pattern (may crash without fix)
    if (runCrashTests)
    {
        totalTests++;
        TestResult result = testRAIIPattern();
        std::cout << "\n[RESULT] " << (result.passed ? "PASS" : "FAIL") 
                  << ": " << result.message << std::endl;
        if (result.passed) passedTests++;
    }
    
    // Test 3: Basic dlopen (may crash without fix)
    if (runCrashTests)
    {
        totalTests++;
        TestResult result = testBasicDlopen();
        std::cout << "\n[RESULT] " << (result.passed ? "PASS" : "FAIL") 
                  << ": " << result.message << std::endl;
        if (result.passed) passedTests++;
    }
    
    // Test 4: Multiple cycles (may crash without fix)
    if (runCrashTests)
    {
        totalTests++;
        TestResult result = testMultipleCycles();
        std::cout << "\n[RESULT] " << (result.passed ? "PASS" : "FAIL") 
                  << ": " << result.message << std::endl;
        if (result.passed) passedTests++;
    }
    
    // Summary
    std::cout << "\n========================================" << std::endl;
    std::cout << "Test Summary: " << passedTests << "/" << totalTests << " passed" << std::endl;
    std::cout << "========================================" << std::endl;
    
    if (passedTests == totalTests)
    {
        std::cout << "\nSUCCESS: All tests passed!" << std::endl;
        if (!runCrashTests)
        {
            std::cout << "Note: Some tests were skipped. Run with --include-crash-tests for full validation." << std::endl;
        }
        return 0;
    }
    else
    {
        std::cout << "\nFAILURE: Some tests failed." << std::endl;
        return 1;
    }
}
