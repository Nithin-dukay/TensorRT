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

cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

project(cuda_graph_multi_pattern LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES include)

find_library(TENSORRT_LIBRARY_INFER nvinfer
    HINTS ${TENSORRT_ROOT} ${TENSORRT_BUILD} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES lib lib64 lib/x64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY_INFER)
    message(FATAL_ERROR "TensorRT not found. Please set TENSORRT_ROOT or ensure TensorRT is in your system path.")
endif()

# Find CUDA
find_package(CUDA REQUIRED)

# Include directories
include_directories(
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIRS}
)

# Create library
add_library(cuda_graph_manager
    cuda_graph_manager.cpp
)

target_link_libraries(cuda_graph_manager
    ${TENSORRT_LIBRARY_INFER}
    ${CUDA_LIBRARIES}
)

# Optional: Create example executable
add_executable(cuda_graph_example
    example_main.cpp
)

target_link_libraries(cuda_graph_example
    cuda_graph_manager
    ${TENSORRT_LIBRARY_INFER}
    ${CUDA_LIBRARIES}
)

# Installation
install(TARGETS cuda_graph_manager
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES cuda_graph_manager.h
    DESTINATION include
)

# Print configuration
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY_INFER}")
message(STATUS "CUDA include: ${CUDA_INCLUDE_DIRS}")
message(STATUS "CUDA libraries: ${CUDA_LIBRARIES}")
