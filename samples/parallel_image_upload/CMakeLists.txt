#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

project(ParallelImageUpload LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# Find TensorRT
if(DEFINED TRT_LIB_DIR)
    set(TRT_INCLUDE_DIR ${TRT_LIB_DIR}/../include)
    link_directories(${TRT_LIB_DIR})
else()
    # Try to find TensorRT in standard locations
    find_path(TRT_INCLUDE_DIR NvInfer.h
        HINTS /usr/include/x86_64-linux-gnu /usr/local/cuda/include)
    find_library(TRT_LIBRARY nvinfer
        HINTS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
    get_filename_component(TRT_LIB_DIR ${TRT_LIBRARY} DIRECTORY)
endif()

if(NOT TRT_INCLUDE_DIR)
    message(FATAL_ERROR "TensorRT include directory not found. Please set TRT_LIB_DIR")
endif()

include_directories(${TRT_INCLUDE_DIR})

message(STATUS "TensorRT include directory: ${TRT_INCLUDE_DIR}")
message(STATUS "TensorRT library directory: ${TRT_LIB_DIR}")

# Add executable
add_executable(parallel_upload_inference
    parallel_upload_inference.cpp
)

# Link libraries
target_link_libraries(parallel_upload_inference
    nvinfer
    ${CUDA_LIBRARIES}
    cudart
)

# Set output directory
set_target_properties(parallel_upload_inference PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# Installation
install(TARGETS parallel_upload_inference
    RUNTIME DESTINATION bin
)

install(FILES
    README.md
    parallel_upload_inference.py
    DESTINATION share/tensorrt/samples/parallel_image_upload
)
