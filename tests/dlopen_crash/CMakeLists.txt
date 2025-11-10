#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# CMakeLists.txt for TensorRT dlopen crash test (GitHub Issue #4617)

cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

project(TensorRT_dlopen_crash_test
    VERSION 1.0
    DESCRIPTION "Test for GitHub Issue #4617: TensorRT 10.1x dlopen crash"
    LANGUAGES CXX
)

# C++17 is required
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find TensorRT
if(NOT DEFINED TRT_LIB_DIR)
    set(TRT_LIB_DIR "/usr/lib/x86_64-linux-gnu" CACHE PATH "TensorRT library directory")
endif()

if(NOT DEFINED TRT_INCLUDE_DIR)
    set(TRT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include" CACHE PATH "TensorRT include directory")
endif()

# Find required libraries
find_library(NVINFER_LIB nvinfer HINTS ${TRT_LIB_DIR} REQUIRED)
find_library(DL_LIB dl REQUIRED)

# Shared library that uses TensorRT
add_library(tensorrt_user SHARED tensorrt_user.cpp)
target_include_directories(tensorrt_user PRIVATE ${TRT_INCLUDE_DIR})
target_link_libraries(tensorrt_user PRIVATE ${NVINFER_LIB})
set_target_properties(tensorrt_user PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "tensorrt_user"
)

# Test executable
add_executable(dlopen_crash_test test.cpp)
target_link_libraries(dlopen_crash_test PRIVATE ${DL_LIB})
set_target_properties(dlopen_crash_test PROPERTIES
    OUTPUT_NAME "test"
)

# Add test to CTest
enable_testing()
add_test(
    NAME dlopen_crash_test
    COMMAND dlopen_crash_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

# Set environment for the test
set_tests_properties(dlopen_crash_test PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${TRT_LIB_DIR}:${CMAKE_CURRENT_BINARY_DIR}"
)

# Installation rules
install(TARGETS tensorrt_user dlopen_crash_test
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES README.md
    DESTINATION share/doc/tensorrt_tests/dlopen_crash
)

# Print configuration
message(STATUS "TensorRT dlopen crash test configuration:")
message(STATUS "  TRT_INCLUDE_DIR: ${TRT_INCLUDE_DIR}")
message(STATUS "  TRT_LIB_DIR: ${TRT_LIB_DIR}")
message(STATUS "  NVINFER_LIB: ${NVINFER_LIB}")
