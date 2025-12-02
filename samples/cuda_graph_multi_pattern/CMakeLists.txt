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

# Find required packages
find_package(CUDA REQUIRED)
find_package(TensorRT REQUIRED)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/../../include
    ${CUDA_INCLUDE_DIRS}
    ${TensorRT_INCLUDE_DIRS}
)

# Validation example executable
add_executable(validation_example
    validation_example.cpp
)

target_link_libraries(validation_example
    ${CUDA_LIBRARIES}
    ${TensorRT_LIBRARIES}
    nvinfer
    cudart
)

# Set output directory
set_target_properties(validation_example
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# Installation
install(TARGETS validation_example
    RUNTIME DESTINATION bin
)

# Python scripts
install(FILES
    cuda_graph_engine.py
    test_alternating_patterns.py
    DESTINATION bin
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
)

# Documentation
install(FILES
    README.md
    DESTINATION share/doc/cuda_graph_multi_pattern
)

message(STATUS "CUDA Graph Multi-Pattern Sample configured")
message(STATUS "  CUDA Include: ${CUDA_INCLUDE_DIRS}")
message(STATUS "  TensorRT Include: ${TensorRT_INCLUDE_DIRS}")
