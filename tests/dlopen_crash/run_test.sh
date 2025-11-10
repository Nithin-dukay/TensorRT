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

# run_test.sh - Helper script to run TensorRT dlopen crash test

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored message
print_msg() {
    local color=$1
    shift
    echo -e "${color}$@${NC}"
}

print_msg "$BLUE" "=========================================="
print_msg "$BLUE" "TensorRT dlopen Crash Test Runner"
print_msg "$BLUE" "GitHub Issue #4617"
print_msg "$BLUE" "=========================================="
echo ""

# Check if TensorRT path is set
if [ -z "$TRT_LIBPATH" ]; then
    print_msg "$YELLOW" "Warning: TRT_LIBPATH not set"
    print_msg "$YELLOW" "Attempting to use system TensorRT installation..."
    TRT_LIB_DIR="/usr/lib/x86_64-linux-gnu"
else
    print_msg "$GREEN" "Using TensorRT from: $TRT_LIBPATH"
    TRT_LIB_DIR="$TRT_LIBPATH/lib"
fi

# Check if TensorRT library exists
if [ ! -f "$TRT_LIB_DIR/libnvinfer.so" ]; then
    print_msg "$RED" "Error: TensorRT library not found at $TRT_LIB_DIR"
    print_msg "$YELLOW" "Please set TRT_LIBPATH to your TensorRT installation directory"
    print_msg "$YELLOW" "Example: export TRT_LIBPATH=/path/to/TensorRT-10.x.x.x"
    exit 1
fi

print_msg "$GREEN" "Found TensorRT at: $TRT_LIB_DIR"
echo ""

# Build the test
print_msg "$BLUE" "Building test..."
if [ -n "$TRT_LIBPATH" ]; then
    make TRT_LIBPATH="$TRT_LIBPATH" clean all
else
    make clean all
fi

if [ $? -ne 0 ]; then
    print_msg "$RED" "Build failed!"
    exit 1
fi

print_msg "$GREEN" "Build successful!"
echo ""

# Run the test
print_msg "$BLUE" "Running test..."
echo ""
print_msg "$YELLOW" "Note: If the test crashes with 'Segmentation fault', it confirms the issue."
print_msg "$YELLOW" "      If it exits cleanly, the issue is fixed or not present."
echo ""

export LD_LIBRARY_PATH="$TRT_LIB_DIR:."

# Run with error handling
set +e
./test
TEST_EXIT_CODE=$?
set -e

echo ""
print_msg "$BLUE" "=========================================="

if [ $TEST_EXIT_CODE -eq 0 ]; then
    print_msg "$GREEN" "✓ Test completed successfully (exit code 0)"
    print_msg "$GREEN" "✓ No crash detected - Issue may be fixed!"
elif [ $TEST_EXIT_CODE -eq 139 ]; then
    print_msg "$RED" "✗ Test crashed with segmentation fault (exit code 139)"
    print_msg "$RED" "✗ This confirms GitHub Issue #4617"
else
    print_msg "$YELLOW" "⚠ Test exited with code $TEST_EXIT_CODE"
fi

print_msg "$BLUE" "=========================================="
echo ""

# Cleanup option
read -p "Clean build artifacts? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    make clean
    print_msg "$GREEN" "Cleaned build artifacts"
fi

exit $TEST_EXIT_CODE
