cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

project(cuda_graph_multi_pattern LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TRT_LIB_DIR} ${CMAKE_SOURCE_DIR}/../../include
    PATH_SUFFIXES include)

find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${TRT_LIB_DIR} ${CMAKE_SOURCE_DIR}/../../lib
    PATH_SUFFIXES lib lib64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT not found. Please set TRT_LIB_DIR")
endif()

# Find CUDA
find_package(CUDA REQUIRED)

# Include directories
include_directories(
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/../../include
)

# Source files
set(SOURCES
    cuda_graph_manager.cpp
)

set(HEADERS
    cuda_graph_manager.h
)

# Create library
add_library(cuda_graph_multi_pattern STATIC ${SOURCES} ${HEADERS})

target_link_libraries(cuda_graph_multi_pattern
    ${TENSORRT_LIBRARY}
    ${CUDA_LIBRARIES}
)

# Example executable (optional)
add_executable(cuda_graph_example main.cpp)
target_link_libraries(cuda_graph_example
    cuda_graph_multi_pattern
    ${TENSORRT_LIBRARY}
    ${CUDA_LIBRARIES}
)

# Install
install(TARGETS cuda_graph_multi_pattern
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES ${HEADERS}
    DESTINATION include/samples/cuda_graph_multi_pattern
)

# Print configuration
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY}")
message(STATUS "CUDA include: ${CUDA_INCLUDE_DIRS}")
message(STATUS "CUDA libraries: ${CUDA_LIBRARIES}")
