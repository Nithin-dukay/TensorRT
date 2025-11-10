#!/bin/bash
################################################################################
# Test script for QDQ ONNX model fixes (Issue #4600)
# 
# This script helps test various TensorRT build configurations to work around
# the optimizer.cpp::match::959 assertion failure
#
# Usage: ./test_qdq_fix.sh <model.onnx>
################################################################################

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if model file is provided
if [ $# -eq 0 ]; then
    echo -e "${RED}Error: No ONNX model file provided${NC}"
    echo "Usage: $0 <model.onnx>"
    exit 1
fi

MODEL_FILE="$1"

# Check if model file exists
if [ ! -f "$MODEL_FILE" ]; then
    echo -e "${RED}Error: Model file not found: $MODEL_FILE${NC}"
    exit 1
fi

# Check if trtexec is available
if ! command -v trtexec &> /dev/null; then
    echo -e "${RED}Error: trtexec not found in PATH${NC}"
    echo "Please install TensorRT and ensure trtexec is in your PATH"
    exit 1
fi

# Get TensorRT version
echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}TensorRT Version Check${NC}"
echo -e "${BLUE}================================${NC}"
trtexec --version
echo ""

# Create output directory for test results
OUTPUT_DIR="qdq_test_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"
echo -e "${GREEN}Test results will be saved to: $OUTPUT_DIR${NC}\n"

# Test configurations
declare -a CONFIGS=(
    "int8_fp16:--int8 --fp16"
    "int8_only:--int8"
    "fp16_only:--fp16"
    "int8_fp16_strict:--int8 --fp16 --strictTypes"
    "int8_fp16_workspace:--int8 --fp16 --workspace=4096"
    "int8_fp16_no_cache:--int8 --fp16 --noBuilderCache"
)

# Function to test a configuration
test_config() {
    local config_name=$1
    local config_flags=$2
    local log_file="$OUTPUT_DIR/${config_name}.log"
    local engine_file="$OUTPUT_DIR/${config_name}.engine"
    
    echo -e "${YELLOW}Testing: $config_name${NC}"
    echo "Flags: $config_flags"
    echo "Log: $log_file"
    
    # Run trtexec with timeout
    if timeout 300 trtexec --onnx="$MODEL_FILE" \
        $config_flags \
        --saveEngine="$engine_file" \
        --verbose \
        > "$log_file" 2>&1; then
        
        if [ -f "$engine_file" ]; then
            local engine_size=$(du -h "$engine_file" | cut -f1)
            echo -e "${GREEN}✓ SUCCESS${NC} - Engine size: $engine_size"
            echo "SUCCESS" > "$OUTPUT_DIR/${config_name}.status"
            return 0
        else
            echo -e "${RED}✗ FAILED${NC} - Engine file not created"
            echo "FAILED" > "$OUTPUT_DIR/${config_name}.status"
            return 1
        fi
    else
        echo -e "${RED}✗ FAILED${NC} - Build failed or timed out"
        echo "FAILED" > "$OUTPUT_DIR/${config_name}.status"
        return 1
    fi
}

# Run all tests
echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}Running Test Configurations${NC}"
echo -e "${BLUE}================================${NC}\n"

success_count=0
total_count=${#CONFIGS[@]}

for config in "${CONFIGS[@]}"; do
    IFS=':' read -r name flags <<< "$config"
    echo ""
    echo -e "${BLUE}[$((success_count + 1))/$total_count]${NC}"
    
    if test_config "$name" "$flags"; then
        ((success_count++))
    fi
    
    echo ""
    sleep 1
done

# Summary
echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}Test Summary${NC}"
echo -e "${BLUE}================================${NC}\n"

echo "Model: $MODEL_FILE"
echo "Results directory: $OUTPUT_DIR"
echo ""
echo "Configurations tested: $total_count"
echo -e "${GREEN}Successful: $success_count${NC}"
echo -e "${RED}Failed: $((total_count - success_count))${NC}"
echo ""

# List successful configurations
echo -e "${GREEN}Successful configurations:${NC}"
for config in "${CONFIGS[@]}"; do
    IFS=':' read -r name flags <<< "$config"
    if [ -f "$OUTPUT_DIR/${name}.status" ] && [ "$(cat $OUTPUT_DIR/${name}.status)" = "SUCCESS" ]; then
        echo "  ✓ $name"
    fi
done
echo ""

# List failed configurations
if [ $success_count -lt $total_count ]; then
    echo -e "${RED}Failed configurations:${NC}"
    for config in "${CONFIGS[@]}"; do
        IFS=':' read -r name flags <<< "$config"
        if [ -f "$OUTPUT_DIR/${name}.status" ] && [ "$(cat $OUTPUT_DIR/${name}.status)" = "FAILED" ]; then
            echo "  ✗ $name (see $OUTPUT_DIR/${name}.log)"
        fi
    done
    echo ""
fi

# Recommendations
echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}Recommendations${NC}"
echo -e "${BLUE}================================${NC}\n"

if [ $success_count -eq 0 ]; then
    echo -e "${RED}All configurations failed!${NC}"
    echo ""
    echo "Recommended actions:"
    echo "  1. Upgrade to TensorRT 10.13.3.9 or later"
    echo "  2. Run the fix script:"
    echo "     python fix_qdq_optimizer_issue.py --model $MODEL_FILE --output fixed_model.onnx"
    echo "  3. Use Polygraphy to debug:"
    echo "     polygraphy debug reduce $MODEL_FILE --output reduced.onnx \\"
    echo "       --check polygraphy run {model} --trt --int8 --fp16"
    echo "  4. Check the logs in $OUTPUT_DIR/ for specific errors"
elif [ $success_count -lt $total_count ]; then
    echo -e "${YELLOW}Some configurations failed${NC}"
    echo ""
    echo "Use one of the successful configurations for your deployment."
    echo "Check failed configuration logs for details."
else
    echo -e "${GREEN}All configurations succeeded!${NC}"
    echo ""
    echo "Your model is compatible with TensorRT."
    echo "Choose the configuration that best fits your requirements:"
    echo "  - int8_fp16: Best performance with mixed precision"
    echo "  - int8_only: Smallest model size"
    echo "  - fp16_only: Good balance of speed and accuracy"
fi

echo ""
echo -e "${BLUE}For more information, see: ISSUE_4600_FIX_README.md${NC}"
