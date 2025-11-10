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

#
# Makefile for TensorRT dlopen() crash reproducer (Issue #4617)
#

# Compiler settings
CXX := g++
CXXFLAGS := -std=c++14 -Wall -Wextra -fPIC

# TensorRT paths
# Try to find TensorRT in common locations
TRT_INCLUDE_PATH ?= /usr/include/x86_64-linux-gnu
TRT_LIB_PATH ?= /usr/lib/x86_64-linux-gnu

# If TRT_LIBPATH is set (from TensorRT OSS build), use it
ifdef TRT_LIBPATH
    TRT_INCLUDE_PATH := $(TRT_LIBPATH)/../include
    TRT_LIB_PATH := $(TRT_LIBPATH)
endif

# Include paths
INCLUDES := -I$(TRT_INCLUDE_PATH) -I../../include

# Library paths and libraries
LDFLAGS := -L$(TRT_LIB_PATH)
LIBS := -lnvinfer -ldl

# Targets
SHARED_LIB := libtensorrt_user.so
TEST_EXEC := test
UNIT_TEST := test_dlopen_safety

.PHONY: all clean run run-workaround test help

all: $(SHARED_LIB) $(TEST_EXEC) $(UNIT_TEST)

# Build the shared library that uses TensorRT
$(SHARED_LIB): tensorrt_user.cpp
	@echo "Building shared library: $@"
	$(CXX) $(CXXFLAGS) $(INCLUDES) -shared -o $@ $< $(LDFLAGS) $(LIBS)

# Build the test executable
$(TEST_EXEC): test_main.cpp
	@echo "Building test executable: $@"
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl

# Build the unit test executable
$(UNIT_TEST): test_dlopen_safety.cpp
	@echo "Building unit test executable: $@"
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl

# Run the test (may crash on exit)
run: all
	@echo ""
	@echo "=========================================="
	@echo "Running test WITHOUT workaround"
	@echo "This may crash on program exit!"
	@echo "=========================================="
	@echo ""
	LD_LIBRARY_PATH=$(TRT_LIB_PATH):. ./$(TEST_EXEC)

# Run the test with workaround
run-workaround: all
	@echo ""
	@echo "=========================================="
	@echo "Running test WITH workaround"
	@echo "This should NOT crash"
	@echo "=========================================="
	@echo ""
	LD_LIBRARY_PATH=$(TRT_LIB_PATH):. ./$(TEST_EXEC) --workaround

# Run unit tests (safe tests only)
test: all
	@echo ""
	@echo "=========================================="
	@echo "Running unit tests (safe tests only)"
	@echo "=========================================="
	@echo ""
	LD_LIBRARY_PATH=$(TRT_LIB_PATH):. ./$(UNIT_TEST)

# Run all unit tests including crash tests
test-all: all
	@echo ""
	@echo "=========================================="
	@echo "Running ALL unit tests (may crash!)"
	@echo "=========================================="
	@echo ""
	LD_LIBRARY_PATH=$(TRT_LIB_PATH):. ./$(UNIT_TEST) --include-crash-tests

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -f $(SHARED_LIB) $(TEST_EXEC) $(UNIT_TEST)

# Help target
help:
	@echo "TensorRT dlopen() Crash Reproducer (Issue #4617)"
	@echo ""
	@echo "Available targets:"
	@echo "  all              - Build all components (default)"
	@echo "  run              - Run test without workaround (may crash)"
	@echo "  run-workaround   - Run test with RTLD_NODELETE workaround"
	@echo "  test             - Run unit tests (safe tests only)"
	@echo "  test-all         - Run all unit tests including crash tests"
	@echo "  clean            - Remove build artifacts"
	@echo "  help             - Show this help message"
	@echo ""
	@echo "Environment variables:"
	@echo "  TRT_LIBPATH      - Path to TensorRT libraries"
	@echo "  TRT_INCLUDE_PATH - Path to TensorRT headers (default: /usr/include/x86_64-linux-gnu)"
	@echo "  TRT_LIB_PATH     - Path to TensorRT libraries (default: /usr/lib/x86_64-linux-gnu)"
	@echo ""
	@echo "Example usage:"
	@echo "  make"
	@echo "  make test"
	@echo "  make run-workaround"
	@echo ""
	@echo "With custom TensorRT path:"
	@echo "  make TRT_LIBPATH=/path/to/tensorrt/lib"
	@echo "  make test TRT_LIBPATH=/path/to/tensorrt/lib"
