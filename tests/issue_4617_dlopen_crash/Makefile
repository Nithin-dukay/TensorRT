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

# Makefile for Issue #4617 Test Reproducer

# Compiler settings
CXX := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -fPIC

# TensorRT paths - can be overridden via environment variables
TRT_INCLUDE_DIR ?= ../../include
TRT_LIB_DIR ?= /usr/lib/x86_64-linux-gnu

# Include and library paths
INCLUDES := -I$(TRT_INCLUDE_DIR)
LDFLAGS := -L$(TRT_LIB_DIR)
LIBS := -lnvinfer -ldl

# Targets
WRAPPER_LIB := libtrt_wrapper.so
TEST_EXEC := test
TEST_WORKAROUND_EXEC := test_with_workaround
UNIT_TEST_EXEC := test_dlopen_scenarios

.PHONY: all clean run run-with-workaround test help

all: $(TEST_EXEC) $(TEST_WORKAROUND_EXEC) $(WRAPPER_LIB) $(UNIT_TEST_EXEC)

# Build the TensorRT wrapper shared library
$(WRAPPER_LIB): trt_wrapper.cpp trt_wrapper.h
	@echo "Building TensorRT wrapper library..."
	$(CXX) $(CXXFLAGS) $(INCLUDES) -shared -o $@ trt_wrapper.cpp $(LDFLAGS) $(LIBS)
	@echo "Built: $(WRAPPER_LIB)"

# Build the test executable
$(TEST_EXEC): test.cpp
	@echo "Building test executable..."
	$(CXX) $(CXXFLAGS) -o $@ test.cpp -ldl
	@echo "Built: $(TEST_EXEC)"

# Build the unit test executable
$(UNIT_TEST_EXEC): test_dlopen_scenarios.cpp $(WRAPPER_LIB)
	@echo "Building unit test executable..."
	$(CXX) $(CXXFLAGS) -o $@ test_dlopen_scenarios.cpp -ldl
	@echo "Built: $(UNIT_TEST_EXEC)"

# Build the workaround test executable
$(TEST_WORKAROUND_EXEC): test_with_workaround.cpp
	@echo "Building workaround test executable..."
	$(CXX) $(CXXFLAGS) -o $@ test_with_workaround.cpp -ldl
	@echo "Built: $(TEST_WORKAROUND_EXEC)"

# Run the test (will likely crash due to Issue #4617)
run: all
	@echo ""
	@echo "=========================================="
	@echo "Running test (may crash on exit)..."
	@echo "=========================================="
	LD_LIBRARY_PATH=$(TRT_LIB_DIR):. ./$(TEST_EXEC)
	@echo ""
	@echo "If the program crashed, this is Issue #4617"

# Run with workaround (using RTLD_NODELETE)
run-with-workaround: all
	@echo ""
	@echo "=========================================="
	@echo "Running test with RTLD_NODELETE workaround..."
	@echo "=========================================="
	LD_LIBRARY_PATH=$(TRT_LIB_DIR):. ./$(TEST_WORKAROUND_EXEC)
	@echo ""
	@echo "SUCCESS: Workaround prevents the crash!"

# Run unit tests
test: $(UNIT_TEST_EXEC) $(WRAPPER_LIB)
	@echo ""
	@echo "=========================================="
	@echo "Running unit tests..."
	@echo "=========================================="
	LD_LIBRARY_PATH=$(TRT_LIB_DIR):. ./$(UNIT_TEST_EXEC)

clean:
	@echo "Cleaning build artifacts..."
	rm -f $(TEST_EXEC) $(TEST_WORKAROUND_EXEC) $(WRAPPER_LIB) $(UNIT_TEST_EXEC)
	@echo "Clean complete"

help:
	@echo "TensorRT Issue #4617 Test Reproducer"
	@echo ""
	@echo "Targets:"
	@echo "  all                  - Build all executables and wrapper library"
	@echo "  run                  - Run the basic test (may crash due to Issue #4617)"
	@echo "  run-with-workaround  - Run test with RTLD_NODELETE workaround (no crash)"
	@echo "  test                 - Run comprehensive unit tests"
	@echo "  clean                - Remove build artifacts"
	@echo "  help                 - Show this help message"
	@echo ""
	@echo "Environment Variables:"
	@echo "  TRT_INCLUDE_DIR      - Path to TensorRT include directory (default: ../../include)"
	@echo "  TRT_LIB_DIR          - Path to TensorRT library directory (default: /usr/lib/x86_64-linux-gnu)"
	@echo ""
	@echo "Example:"
	@echo "  make TRT_LIB_DIR=/path/to/TensorRT-10.13.3.9/lib"
	@echo "  make test"
