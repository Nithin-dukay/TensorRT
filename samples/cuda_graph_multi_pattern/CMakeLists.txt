# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)

project(cuda_graph_multi_pattern LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TRT_LIB_DIR} ${CMAKE_SOURCE_DIR}/../../include
    PATH_SUFFIXES include)

find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${TRT_LIB_DIR} ${CMAKE_SOURCE_DIR}/../../lib
    PATH_SUFFIXES lib lib64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT not found. Please set TRT_LIB_DIR to TensorRT installation directory.")
endif()

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY}")

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Include directories
include_directories(
    ${TENSORRT_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/../../include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Source files
set(SOURCES
    cuda_graph_manager.cpp
)

set(HEADERS
    cuda_graph_manager.h
    ${CMAKE_SOURCE_DIR}/../../include/NvInferRuntimeChecks.h
)

# Create library
add_library(cuda_graph_manager STATIC ${SOURCES} ${HEADERS})

target_link_libraries(cuda_graph_manager
    ${TENSORRT_LIBRARY}
    CUDA::cudart
)

# Example executable
add_executable(cuda_graph_multi_pattern_example
    example_main.cpp
)

target_link_libraries(cuda_graph_multi_pattern_example
    cuda_graph_manager
    ${TENSORRT_LIBRARY}
    CUDA::cudart
)

# Install
install(TARGETS cuda_graph_manager cuda_graph_multi_pattern_example
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES ${HEADERS}
    DESTINATION include
)
