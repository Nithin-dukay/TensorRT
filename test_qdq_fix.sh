#!/bin/bash
################################################################################
# Test Script for QDQ Model Fix (Issue #4600)
#
# This script tests the fixed QDQ model with TensorRT and provides
# detailed diagnostics if the build fails.
#
# Usage:
#   ./test_qdq_fix.sh <model.onnx> [output_engine]
################################################################################

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
MODEL_PATH="${1}"
ENGINE_PATH="${2:-model.engine}"
LOG_FILE="trt_build_$(date +%Y%m%d_%H%M%S).log"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Model file not found: $MODEL_PATH${NC}"
    exit 1
fi

# Check if trtexec is available
if ! command -v trtexec &> /dev/null; then
    echo -e "${RED}Error: trtexec not found in PATH${NC}"
    echo "Please ensure TensorRT is properly installed"
    exit 1
fi

echo "========================================================================"
echo "TensorRT QDQ Model Test (Issue #4600 Fix Validation)"
echo "========================================================================"
echo "Model: $MODEL_PATH"
echo "Engine: $ENGINE_PATH"
echo "Log: $LOG_FILE"
echo ""

# Function to test with specific flags
test_build() {
    local test_name="$1"
    shift
    local flags="$@"
    
    echo "------------------------------------------------------------------------"
    echo -e "${YELLOW}Test: $test_name${NC}"
    echo "Flags: $flags"
    echo "------------------------------------------------------------------------"
    
    local temp_engine="${ENGINE_PATH}.${test_name// /_}.tmp"
    
    if trtexec --onnx="$MODEL_PATH" \
               $flags \
               --saveEngine="$temp_engine" \
               --verbose \
               2>&1 | tee -a "$LOG_FILE"; then
        echo -e "${GREEN}✓ SUCCESS: $test_name${NC}"
        
        # Test inference
        echo "Testing inference..."
        if trtexec --loadEngine="$temp_engine" --iterations=10 2>&1 | tee -a "$LOG_FILE"; then
            echo -e "${GREEN}✓ Inference test passed${NC}"
        else
            echo -e "${YELLOW}⚠ Inference test failed${NC}"
        fi
        
        # Keep the engine if it's the first successful build
        if [ ! -f "$ENGINE_PATH" ]; then
            mv "$temp_engine" "$ENGINE_PATH"
            echo "Saved engine to: $ENGINE_PATH"
        else
            rm -f "$temp_engine"
        fi
        
        return 0
    else
        echo -e "${RED}✗ FAILED: $test_name${NC}"
        rm -f "$temp_engine"
        return 1
    fi
}

# Test 1: Original flags (as reported in issue)
echo ""
echo "========================================================================"
echo "Test 1: Original Configuration (INT8 + FP16)"
echo "========================================================================"
if test_build "Original" "--int8 --fp16 --dumpProfile=true"; then
    echo -e "${GREEN}SUCCESS: Model works with original flags!${NC}"
    exit 0
fi

# Test 2: FP16 only (to isolate INT8 issue)
echo ""
echo "========================================================================"
echo "Test 2: FP16 Only (Isolate INT8 Issue)"
echo "========================================================================"
if test_build "FP16-Only" "--fp16"; then
    echo -e "${YELLOW}Model works with FP16 but not INT8${NC}"
    echo "This confirms the issue is related to INT8/QDQ handling"
fi

# Test 3: Disable specific tactics
echo ""
echo "========================================================================"
echo "Test 3: Disable cuDNN/cuBLAS Tactics"
echo "========================================================================"
if test_build "No-Tactics" "--int8 --fp16 --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT"; then
    echo -e "${GREEN}SUCCESS: Disabling tactics resolved the issue!${NC}"
    exit 0
fi

# Test 4: Explicit precision constraints
echo ""
echo "========================================================================"
echo "Test 4: Explicit Precision Constraints"
echo "========================================================================"
if test_build "Precision-Constraints" "--int8 --fp16 --precisionConstraints=obey"; then
    echo -e "${GREEN}SUCCESS: Precision constraints resolved the issue!${NC}"
    exit 0
fi

# Test 5: Increased workspace
echo ""
echo "========================================================================"
echo "Test 5: Increased Workspace (8GB)"
echo "========================================================================"
if test_build "Large-Workspace" "--int8 --fp16 --workspace=8192"; then
    echo -e "${GREEN}SUCCESS: Larger workspace resolved the issue!${NC}"
    exit 0
fi

# Test 6: Disable builder cache
echo ""
echo "========================================================================"
echo "Test 6: Disable Builder Cache"
echo "========================================================================"
if test_build "No-Cache" "--int8 --fp16 --noBuilderCache"; then
    echo -e "${GREEN}SUCCESS: Disabling cache resolved the issue!${NC}"
    exit 0
fi

# Test 7: FP32 fallback
echo ""
echo "========================================================================"
echo "Test 7: FP32 Fallback"
echo "========================================================================"
if test_build "FP32" ""; then
    echo -e "${YELLOW}Model works in FP32 mode${NC}"
    echo "Consider using FP16 or re-quantizing the model"
fi

# All tests failed
echo ""
echo "========================================================================"
echo -e "${RED}ALL TESTS FAILED${NC}"
echo "========================================================================"
echo ""
echo "The model still fails to build with TensorRT. Possible solutions:"
echo ""
echo "1. Upgrade TensorRT:"
echo "   - Current issue is known in TensorRT 8.4"
echo "   - Fixed in TensorRT 8.6+"
echo ""
echo "2. Simplify the model:"
echo "   python fix_qdq_model.py $MODEL_PATH fixed_model.onnx"
echo "   ./test_qdq_fix.sh fixed_model.onnx"
echo ""
echo "3. Use native TensorRT INT8 calibration:"
echo "   - Remove QDQ nodes from ONNX"
echo "   - Use TensorRT's calibration API"
echo ""
echo "4. Check the detailed log:"
echo "   cat $LOG_FILE | grep -i 'error\\|assertion\\|failed'"
echo ""
echo "5. Report to NVIDIA:"
echo "   - Include: $LOG_FILE"
echo "   - Include: Model architecture details"
echo "   - Include: TensorRT version (trtexec --version)"
echo ""

# Extract error details
echo "========================================================================"
echo "Error Summary from Log:"
echo "========================================================================"
grep -i "error\|assertion\|failed" "$LOG_FILE" | tail -20

exit 1
