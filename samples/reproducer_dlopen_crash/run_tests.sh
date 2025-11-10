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

#
# run_tests.sh - Automated test runner for Issue #4617 reproducer
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_header() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Check if TensorRT is available
check_tensorrt() {
    print_header "Checking TensorRT Installation"
    
    if [ -z "$TRT_LIBPATH" ]; then
        if [ -f "/usr/lib/x86_64-linux-gnu/libnvinfer.so" ]; then
            export TRT_LIBPATH="/usr/lib/x86_64-linux-gnu"
            print_success "Found TensorRT in standard location: $TRT_LIBPATH"
        else
            print_error "TensorRT not found. Please set TRT_LIBPATH environment variable."
            echo "Example: export TRT_LIBPATH=/path/to/tensorrt/lib"
            exit 1
        fi
    else
        print_success "Using TensorRT from: $TRT_LIBPATH"
    fi
    
    echo ""
}

# Build the reproducer
build_reproducer() {
    print_header "Building Reproducer"
    
    if make clean > /dev/null 2>&1; then
        print_success "Cleaned previous build"
    fi
    
    if make all; then
        print_success "Build completed successfully"
    else
        print_error "Build failed"
        exit 1
    fi
    
    echo ""
}

# Run safe tests
run_safe_tests() {
    print_header "Running Safe Tests"
    
    print_warning "Running workaround test (should not crash)..."
    if make run-workaround; then
        print_success "Workaround test passed"
    else
        print_error "Workaround test failed"
        return 1
    fi
    
    echo ""
    
    print_warning "Running unit tests (safe tests only)..."
    if make test; then
        print_success "Unit tests passed"
    else
        print_error "Unit tests failed"
        return 1
    fi
    
    echo ""
}

# Run crash tests (optional)
run_crash_tests() {
    print_header "Running Crash Tests"
    
    print_warning "WARNING: These tests may crash!"
    echo "Press Ctrl+C within 5 seconds to skip..."
    sleep 5
    
    echo ""
    print_warning "Running test without workaround (may crash)..."
    
    # Run in a subshell to catch crashes
    if timeout 10 make run 2>&1; then
        print_success "Test completed without crash (issue may be fixed!)"
    else
        EXIT_CODE=$?
        if [ $EXIT_CODE -eq 124 ]; then
            print_error "Test timed out"
        elif [ $EXIT_CODE -eq 139 ]; then
            print_warning "Test crashed with segmentation fault (expected)"
        else
            print_warning "Test exited with code $EXIT_CODE"
        fi
    fi
    
    echo ""
}

# Main function
main() {
    echo ""
    print_header "TensorRT Issue #4617 Test Runner"
    echo ""
    
    # Parse arguments
    RUN_CRASH_TESTS=false
    if [ "$1" == "--include-crash-tests" ]; then
        RUN_CRASH_TESTS=true
    fi
    
    # Run tests
    check_tensorrt
    build_reproducer
    run_safe_tests
    
    if [ "$RUN_CRASH_TESTS" = true ]; then
        run_crash_tests
    else
        echo ""
        print_warning "Skipping crash tests. Use --include-crash-tests to run them."
    fi
    
    # Summary
    echo ""
    print_header "Test Summary"
    print_success "Safe tests completed successfully"
    
    if [ "$RUN_CRASH_TESTS" = true ]; then
        print_warning "Crash tests completed (check output above)"
    fi
    
    echo ""
    print_success "All tests completed!"
    echo ""
    echo "Next steps:"
    echo "  - If tests crashed, apply the RTLD_NODELETE workaround"
    echo "  - See README.md for detailed documentation"
    echo "  - See ISSUE_4617_ANALYSIS.md for technical details"
    echo ""
}

# Run main function
main "$@"
