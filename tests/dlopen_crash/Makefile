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

# Makefile for TensorRT dlopen crash reproducer (GitHub Issue #4617)

# Compiler settings
CXX := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -fPIC

# TensorRT paths - can be overridden via environment variables
TRT_INCLUDE_DIR ?= ../../include
TRT_LIB_DIR ?= /usr/lib/x86_64-linux-gnu

# If TRT_LIBPATH is set (from TensorRT tarball), use it
ifdef TRT_LIBPATH
    TRT_INCLUDE_DIR := $(TRT_LIBPATH)/include
    TRT_LIB_DIR := $(TRT_LIBPATH)/lib
endif

# Include and library paths
INCLUDES := -I$(TRT_INCLUDE_DIR)
LDFLAGS := -L$(TRT_LIB_DIR)
LIBS := -lnvinfer -ldl

# Targets
SHARED_LIB := libtensorrt_user.so
TEST_PROG := test

.PHONY: all clean run help

all: $(SHARED_LIB) $(TEST_PROG)

# Build the shared library that uses TensorRT
$(SHARED_LIB): tensorrt_user.cpp
	@echo "Building shared library: $@"
	$(CXX) $(CXXFLAGS) $(INCLUDES) -shared -o $@ $< $(LDFLAGS) $(LIBS)
	@echo "Successfully built $@"

# Build the test program
$(TEST_PROG): test.cpp
	@echo "Building test program: $@"
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl
	@echo "Successfully built $@"

# Run the test
run: all
	@echo ""
	@echo "=========================================="
	@echo "Running TensorRT dlopen crash test"
	@echo "=========================================="
	@echo ""
	LD_LIBRARY_PATH=$(TRT_LIB_DIR):. ./$(TEST_PROG)
	@echo ""
	@echo "=========================================="
	@echo "Test completed"
	@echo "=========================================="

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -f $(SHARED_LIB) $(TEST_PROG)
	@echo "Clean complete"

# Help target
help:
	@echo "TensorRT dlopen Crash Reproducer - Makefile Help"
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build both the shared library and test program (default)"
	@echo "  run     - Build and run the test"
	@echo "  clean   - Remove build artifacts"
	@echo "  help    - Show this help message"
	@echo ""
	@echo "Environment Variables:"
	@echo "  TRT_LIBPATH       - Path to TensorRT installation (e.g., /path/to/TensorRT-10.x.x.x)"
	@echo "  TRT_INCLUDE_DIR   - Path to TensorRT include directory (default: ../../include)"
	@echo "  TRT_LIB_DIR       - Path to TensorRT library directory (default: /usr/lib/x86_64-linux-gnu)"
	@echo ""
	@echo "Examples:"
	@echo "  make                                    # Build with default paths"
	@echo "  make run                                # Build and run test"
	@echo "  make TRT_LIBPATH=/path/to/TensorRT-10.x # Build with custom TensorRT path"
	@echo "  make clean                              # Clean build artifacts"
	@echo ""
	@echo "For more information, see README.md"
