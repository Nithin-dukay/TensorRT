#!/bin/bash
################################################################################
# Test Script for GitHub Issue #4647: ONNX and TensorRT Output Differences
#
# This script automates the testing of SDPA models with different configurations
# to reproduce and validate the issue and workarounds.
#
# Usage:
#   ./issue_4647_test.sh [options]
#
# Options:
#   --generate-only    Only generate the ONNX model, don't run tests
#   --fp32             Test FP32 precision mode
#   --bf16             Test BF16 precision mode
#   --fp16             Test FP16 precision mode
#   --all              Test all precision modes (default)
#   --with-workaround  Test with debug marker workaround
#   --clean            Clean up generated files before running
#
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
ONNX_MODEL="sdpa_visal.onnx"
TEST_DIR="issue_4647_test_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Default options
GENERATE_ONLY=false
TEST_FP32=false
TEST_BF16=false
TEST_FP16=false
TEST_ALL=true
WITH_WORKAROUND=false
CLEAN=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --generate-only)
            GENERATE_ONLY=true
            shift
            ;;
        --fp32)
            TEST_FP32=true
            TEST_ALL=false
            shift
            ;;
        --bf16)
            TEST_BF16=true
            TEST_ALL=false
            shift
            ;;
        --fp16)
            TEST_FP16=true
            TEST_ALL=false
            shift
            ;;
        --all)
            TEST_ALL=true
            shift
            ;;
        --with-workaround)
            WITH_WORKAROUND=true
            shift
            ;;
        --clean)
            CLEAN=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--generate-only] [--fp32] [--bf16] [--fp16] [--all] [--with-workaround] [--clean]"
            exit 1
            ;;
    esac
done

# Set all modes if TEST_ALL is true
if [ "$TEST_ALL" = true ]; then
    TEST_FP32=true
    TEST_BF16=true
    TEST_FP16=true
fi

# Print header
echo -e "${BLUE}================================================================================${NC}"
echo -e "${BLUE}GitHub Issue #4647: ONNX and TensorRT Output Differences Test Suite${NC}"
echo -e "${BLUE}================================================================================${NC}"
echo ""
echo "Test Configuration:"
echo "  - ONNX Model: $ONNX_MODEL"
echo "  - Test Directory: $TEST_DIR"
echo "  - Timestamp: $TIMESTAMP"
echo "  - FP32 Mode: $TEST_FP32"
echo "  - BF16 Mode: $TEST_BF16"
echo "  - FP16 Mode: $TEST_FP16"
echo "  - With Workaround: $WITH_WORKAROUND"
echo ""

# Clean up if requested
if [ "$CLEAN" = true ]; then
    echo -e "${YELLOW}Cleaning up previous test results...${NC}"
    rm -rf "$TEST_DIR"
    rm -f "$ONNX_MODEL"
    rm -f *.engine
    rm -f *.log
    echo -e "${GREEN}Cleanup complete.${NC}"
    echo ""
fi

# Create test directory
mkdir -p "$TEST_DIR"

# Function to print section header
print_section() {
    echo ""
    echo -e "${BLUE}================================================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}================================================================================${NC}"
    echo ""
}

# Function to check if command exists
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${RED}Error: $1 is not installed or not in PATH${NC}"
        echo "Please install $1 and try again."
        exit 1
    fi
}

# Function to run test and capture results
run_test() {
    local test_name=$1
    local precision=$2
    local extra_args=$3
    local log_file="$TEST_DIR/${test_name}_${TIMESTAMP}.log"
    local engine_file="$TEST_DIR/${test_name}_${TIMESTAMP}.engine"
    
    echo -e "${YELLOW}Running test: $test_name${NC}"
    echo "  Precision: $precision"
    echo "  Log file: $log_file"
    echo "  Engine file: $engine_file"
    echo ""
    
    local cmd="polygraphy run $ONNX_MODEL \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \
        --trt-opt-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \
        --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
        --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
        $extra_args \
        --log-file $log_file \
        --save-engine $engine_file \
        --infinities-compare-equal \
        --verbose"
    
    echo "Command: $cmd"
    echo ""
    
    # Run the command and capture exit code
    if eval $cmd; then
        echo -e "${GREEN}✓ Test PASSED: $test_name${NC}"
        echo "PASSED" > "$TEST_DIR/${test_name}_${TIMESTAMP}.result"
        return 0
    else
        echo -e "${RED}✗ Test FAILED: $test_name${NC}"
        echo "FAILED" > "$TEST_DIR/${test_name}_${TIMESTAMP}.result"
        return 1
    fi
}

# Function to extract error metrics from log
extract_metrics() {
    local log_file=$1
    local test_name=$2
    
    if [ -f "$log_file" ]; then
        echo "Extracting metrics from: $log_file"
        
        # Extract absolute and relative differences
        local abs_diff=$(grep "Minimum Required Tolerance" "$log_file" | grep -oP 'abs=\K[0-9.e+-]+' | head -1)
        local rel_diff=$(grep "Minimum Required Tolerance" "$log_file" | grep -oP 'rel=\K[0-9.e+-]+' | head -1)
        
        echo "  Test: $test_name"
        echo "  Absolute Difference: ${abs_diff:-N/A}"
        echo "  Relative Difference: ${rel_diff:-N/A}"
        echo ""
        
        # Save to summary file
        echo "$test_name,$abs_diff,$rel_diff" >> "$TEST_DIR/metrics_summary_${TIMESTAMP}.csv"
    fi
}

# Check required commands
print_section "Checking Prerequisites"
check_command python3
check_command polygraphy
echo -e "${GREEN}All required commands are available.${NC}"

# Generate ONNX model
print_section "Step 1: Generate ONNX Model"
if [ -f "$ONNX_MODEL" ]; then
    echo -e "${YELLOW}ONNX model already exists: $ONNX_MODEL${NC}"
    echo "Skipping generation. Use --clean to regenerate."
else
    echo "Generating ONNX model..."
    python3 issue_4647_sdpa_reproduction.py --output "$ONNX_MODEL" --validate
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ ONNX model generated successfully${NC}"
    else
        echo -e "${RED}✗ Failed to generate ONNX model${NC}"
        exit 1
    fi
fi

# Exit if generate-only mode
if [ "$GENERATE_ONLY" = true ]; then
    echo ""
    echo -e "${GREEN}Generate-only mode: Exiting after model generation.${NC}"
    exit 0
fi

# Initialize metrics summary
echo "Test Name,Absolute Difference,Relative Difference" > "$TEST_DIR/metrics_summary_${TIMESTAMP}.csv"

# Run tests
print_section "Step 2: Running Tests"

test_count=0
passed_count=0
failed_count=0

# FP32 tests
if [ "$TEST_FP32" = true ]; then
    print_section "Testing FP32 Precision"
    
    # FP32 without workaround
    ((test_count++))
    if run_test "fp32_baseline" "FP32" ""; then
        ((passed_count++))
    else
        ((failed_count++))
    fi
    extract_metrics "$TEST_DIR/fp32_baseline_${TIMESTAMP}.log" "fp32_baseline"
    
    # FP32 with workaround
    if [ "$WITH_WORKAROUND" = true ]; then
        ((test_count++))
        if run_test "fp32_workaround" "FP32" "--mark-debug /Reshape_6_output_0"; then
            ((passed_count++))
        else
            ((failed_count++))
        fi
        extract_metrics "$TEST_DIR/fp32_workaround_${TIMESTAMP}.log" "fp32_workaround"
    fi
fi

# BF16 tests
if [ "$TEST_BF16" = true ]; then
    print_section "Testing BF16 Precision"
    
    # BF16 without workaround
    ((test_count++))
    if run_test "bf16_baseline" "BF16" "--bf16"; then
        ((passed_count++))
    else
        ((failed_count++))
    fi
    extract_metrics "$TEST_DIR/bf16_baseline_${TIMESTAMP}.log" "bf16_baseline"
    
    # BF16 with workaround
    if [ "$WITH_WORKAROUND" = true ]; then
        ((test_count++))
        if run_test "bf16_workaround" "BF16" "--bf16 --mark-debug /Reshape_6_output_0"; then
            ((passed_count++))
        else
            ((failed_count++))
        fi
        extract_metrics "$TEST_DIR/bf16_workaround_${TIMESTAMP}.log" "bf16_workaround"
    fi
fi

# FP16 tests
if [ "$TEST_FP16" = true ]; then
    print_section "Testing FP16 Precision"
    
    # FP16 without workaround
    ((test_count++))
    if run_test "fp16_baseline" "FP16" "--fp16"; then
        ((passed_count++))
    else
        ((failed_count++))
    fi
    extract_metrics "$TEST_DIR/fp16_baseline_${TIMESTAMP}.log" "fp16_baseline"
    
    # FP16 with workaround
    if [ "$WITH_WORKAROUND" = true ]; then
        ((test_count++))
        if run_test "fp16_workaround" "FP16" "--fp16 --mark-debug /Reshape_6_output_0"; then
            ((passed_count++))
        else
            ((failed_count++))
        fi
        extract_metrics "$TEST_DIR/fp16_workaround_${TIMESTAMP}.log" "fp16_workaround"
    fi
fi

# Print summary
print_section "Test Summary"
echo "Total Tests: $test_count"
echo -e "Passed: ${GREEN}$passed_count${NC}"
echo -e "Failed: ${RED}$failed_count${NC}"
echo ""
echo "Results saved to: $TEST_DIR"
echo "Metrics summary: $TEST_DIR/metrics_summary_${TIMESTAMP}.csv"
echo ""

# Display metrics summary
if [ -f "$TEST_DIR/metrics_summary_${TIMESTAMP}.csv" ]; then
    echo "Metrics Summary:"
    echo "----------------"
    cat "$TEST_DIR/metrics_summary_${TIMESTAMP}.csv"
    echo ""
fi

# Final status
echo -e "${BLUE}================================================================================${NC}"
if [ $failed_count -eq 0 ]; then
    echo -e "${GREEN}All tests passed!${NC}"
    exit 0
else
    echo -e "${RED}Some tests failed. Please review the logs in $TEST_DIR${NC}"
    echo ""
    echo "Recommendations:"
    echo "  1. Review the log files for detailed error information"
    echo "  2. Try running with --with-workaround flag"
    echo "  3. See issue_4647_workarounds.md for detailed solutions"
    exit 1
fi
