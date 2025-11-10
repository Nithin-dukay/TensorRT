#!/bin/bash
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

# Verification script for Issue #4617 test setup

set -e

echo "=========================================="
echo "TensorRT Issue #4617 - Setup Verification"
echo "=========================================="
echo ""

# Check for required tools
echo "[1/6] Checking for required tools..."
MISSING_TOOLS=0

if ! command -v g++ &> /dev/null; then
    echo "  ✗ g++ not found"
    MISSING_TOOLS=1
else
    echo "  ✓ g++ found: $(g++ --version | head -1)"
fi

if ! command -v make &> /dev/null; then
    echo "  ✗ make not found"
    MISSING_TOOLS=1
else
    echo "  ✓ make found: $(make --version | head -1)"
fi

if [ $MISSING_TOOLS -eq 1 ]; then
    echo ""
    echo "ERROR: Missing required tools. Please install:"
    echo "  Ubuntu/Debian: sudo apt-get install build-essential"
    echo "  RHEL/CentOS:   sudo yum groupinstall 'Development Tools'"
    exit 1
fi

# Check for TensorRT headers
echo ""
echo "[2/6] Checking for TensorRT headers..."
TRT_INCLUDE_DIR="${TRT_INCLUDE_DIR:-../../include}"
if [ -f "$TRT_INCLUDE_DIR/NvInfer.h" ]; then
    echo "  ✓ TensorRT headers found at: $TRT_INCLUDE_DIR"
else
    echo "  ✗ TensorRT headers not found at: $TRT_INCLUDE_DIR"
    echo "  Set TRT_INCLUDE_DIR environment variable to the correct path"
fi

# Check for TensorRT libraries
echo ""
echo "[3/6] Checking for TensorRT libraries..."
TRT_LIB_DIR="${TRT_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"
if [ -f "$TRT_LIB_DIR/libnvinfer.so" ]; then
    echo "  ✓ TensorRT libraries found at: $TRT_LIB_DIR"
    
    # Try to get version
    if command -v strings &> /dev/null; then
        VERSION=$(strings "$TRT_LIB_DIR/libnvinfer.so" | grep -E "^[0-9]+\.[0-9]+\.[0-9]+" | head -1 || echo "unknown")
        echo "  ℹ TensorRT version: $VERSION"
    fi
else
    echo "  ✗ TensorRT libraries not found at: $TRT_LIB_DIR"
    echo "  Set TRT_LIB_DIR environment variable to the correct path"
fi

# Check for CUDA
echo ""
echo "[4/6] Checking for CUDA..."
if command -v nvcc &> /dev/null; then
    echo "  ✓ CUDA found: $(nvcc --version | grep release | awk '{print $5}' | sed 's/,//')"
else
    echo "  ⚠ CUDA not found (optional for this test)"
fi

# Verify test files
echo ""
echo "[5/6] Verifying test files..."
REQUIRED_FILES=(
    "test.cpp"
    "test_with_workaround.cpp"
    "test_dlopen_scenarios.cpp"
    "trt_wrapper.cpp"
    "trt_wrapper.h"
    "Makefile"
    "README.md"
)

ALL_FILES_PRESENT=1
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (missing)"
        ALL_FILES_PRESENT=0
    fi
done

if [ $ALL_FILES_PRESENT -eq 0 ]; then
    echo ""
    echo "ERROR: Some required files are missing"
    exit 1
fi

# Try to build
echo ""
echo "[6/6] Attempting to build..."
if make clean > /dev/null 2>&1; then
    echo "  ✓ Clean successful"
else
    echo "  ⚠ Clean failed (may be first run)"
fi

if make > /dev/null 2>&1; then
    echo "  ✓ Build successful"
    echo ""
    echo "=========================================="
    echo "✓ Setup verification PASSED"
    echo "=========================================="
    echo ""
    echo "You can now run the tests:"
    echo "  make run                 - Reproduce the crash"
    echo "  make run-with-workaround - Test with workaround"
    echo "  make test                - Run unit tests"
    echo ""
else
    echo "  ✗ Build failed"
    echo ""
    echo "=========================================="
    echo "✗ Setup verification FAILED"
    echo "=========================================="
    echo ""
    echo "Please check:"
    echo "1. TensorRT is properly installed"
    echo "2. TRT_INCLUDE_DIR points to TensorRT headers"
    echo "3. TRT_LIB_DIR points to TensorRT libraries"
    echo ""
    echo "Try building manually with:"
    echo "  make TRT_INCLUDE_DIR=/path/to/include TRT_LIB_DIR=/path/to/lib"
    echo ""
    exit 1
fi
