#!/bin/bash
################################################################################
# Test Script for GitHub Issue #4647: SDPA Accuracy Validation
#
# This script automates testing of ONNX and TensorRT output differences
# for models using scaled_dot_product_attention.
#
# Usage:
#   ./test_sdpa_accuracy.sh [--quick|--full|--workaround]
#
# Options:
#   --quick       Run quick validation tests only
#   --full        Run comprehensive validation suite
#   --workaround  Test workaround solutions
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
MODEL_NAME="sdpa_visual.onnx"
TEST_DIR="./sdpa_test_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${TEST_DIR}/test_${TIMESTAMP}.log"

# Test parameters
MIN_SHAPES="query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72]"
OPT_SHAPES="query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72]"
MAX_SHAPES="query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]"
INPUT_SHAPES="query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72]"

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "${BLUE}=================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}=================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

check_dependencies() {
    print_header "Checking Dependencies"
    
    local missing_deps=0
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed"
        missing_deps=1
    else
        print_success "Python 3: $(python3 --version)"
    fi
    
    # Check PyTorch
    if ! python3 -c "import torch" 2>/dev/null; then
        print_error "PyTorch is not installed (pip install torch)"
        missing_deps=1
    else
        local torch_version=$(python3 -c "import torch; print(torch.__version__)")
        print_success "PyTorch: ${torch_version}"
    fi
    
    # Check ONNX Runtime
    if ! python3 -c "import onnxruntime" 2>/dev/null; then
        print_error "ONNX Runtime is not installed (pip install onnxruntime)"
        missing_deps=1
    else
        local ort_version=$(python3 -c "import onnxruntime; print(onnxruntime.__version__)")
        print_success "ONNX Runtime: ${ort_version}"
    fi
    
    # Check Polygraphy (optional for TensorRT tests)
    if ! command -v polygraphy &> /dev/null; then
        print_warning "Polygraphy is not installed (TensorRT tests will be skipped)"
        print_info "Install with: pip install polygraphy"
    else
        local poly_version=$(polygraphy --version 2>&1 | head -n1)
        print_success "Polygraphy: ${poly_version}"
    fi
    
    # Check TensorRT (optional)
    if ! python3 -c "import tensorrt" 2>/dev/null; then
        print_warning "TensorRT Python bindings not found (TensorRT tests will be skipped)"
        print_info "Install with: pip install tensorrt"
    else
        local trt_version=$(python3 -c "import tensorrt; print(tensorrt.__version__)")
        print_success "TensorRT: ${trt_version}"
    fi
    
    if [ $missing_deps -ne 0 ]; then
        print_error "Missing required dependencies. Please install them and try again."
        exit 1
    fi
    
    echo ""
}

setup_test_environment() {
    print_header "Setting Up Test Environment"
    
    # Create test directory
    mkdir -p "${TEST_DIR}"
    print_success "Created test directory: ${TEST_DIR}"
    
    # Initialize log file
    echo "SDPA Accuracy Test - ${TIMESTAMP}" > "${LOG_FILE}"
    echo "======================================" >> "${LOG_FILE}"
    echo "" >> "${LOG_FILE}"
    print_success "Initialized log file: ${LOG_FILE}"
    
    echo ""
}

export_onnx_model() {
    print_header "Exporting ONNX Model"
    
    if [ -f "${MODEL_NAME}" ]; then
        print_warning "Model ${MODEL_NAME} already exists"
        read -p "Do you want to re-export? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Using existing model"
            return 0
        fi
    fi
    
    print_info "Exporting model using reproduction script..."
    if python3 tools/issue_4647_sdpa_reproduction.py --export --model-path "${MODEL_NAME}" 2>&1 | tee -a "${LOG_FILE}"; then
        print_success "Model exported successfully"
        return 0
    else
        print_error "Failed to export model"
        return 1
    fi
}

validate_onnx_runtime() {
    print_header "Validating with ONNX Runtime"
    
    print_info "Running ONNX Runtime validation..."
    if python3 tools/issue_4647_sdpa_reproduction.py --validate --model-path "${MODEL_NAME}" 2>&1 | tee -a "${LOG_FILE}"; then
        print_success "ONNX Runtime validation passed"
        return 0
    else
        print_error "ONNX Runtime validation failed"
        return 1
    fi
}

test_tensorrt_fp32() {
    print_header "Testing TensorRT FP32 Precision"
    
    if ! command -v polygraphy &> /dev/null; then
        print_warning "Polygraphy not available, skipping TensorRT tests"
        return 0
    fi
    
    local engine_path="${TEST_DIR}/sdpa_visual_fp32_${TIMESTAMP}.engine"
    local log_path="${TEST_DIR}/tensorrt_fp32_${TIMESTAMP}.log"
    
    print_info "Building and testing TensorRT engine (FP32)..."
    print_info "This may take several minutes..."
    
    if polygraphy run "${MODEL_NAME}" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --trt-min-shapes ${MIN_SHAPES} \
        --trt-opt-shapes ${OPT_SHAPES} \
        --trt-max-shapes ${MAX_SHAPES} \
        --input-shapes ${INPUT_SHAPES} \
        --save-engine "${engine_path}" \
        --atol 1e-3 \
        --rtol 1e-3 \
        --verbose 2>&1 | tee "${log_path}"; then
        print_success "TensorRT FP32 test passed"
        echo "Engine saved to: ${engine_path}"
        return 0
    else
        print_error "TensorRT FP32 test failed"
        print_info "Check log file: ${log_path}"
        return 1
    fi
}

test_tensorrt_bf16() {
    print_header "Testing TensorRT BF16 Precision"
    
    if ! command -v polygraphy &> /dev/null; then
        print_warning "Polygraphy not available, skipping TensorRT tests"
        return 0
    fi
    
    local engine_path="${TEST_DIR}/sdpa_visual_bf16_${TIMESTAMP}.engine"
    local log_path="${TEST_DIR}/tensorrt_bf16_${TIMESTAMP}.log"
    
    print_info "Building and testing TensorRT engine (BF16)..."
    print_info "This may take several minutes..."
    
    if polygraphy run "${MODEL_NAME}" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --bf16 \
        --trt-min-shapes ${MIN_SHAPES} \
        --trt-opt-shapes ${OPT_SHAPES} \
        --trt-max-shapes ${MAX_SHAPES} \
        --input-shapes ${INPUT_SHAPES} \
        --save-engine "${engine_path}" \
        --atol 1e-2 \
        --rtol 1e-2 \
        --verbose 2>&1 | tee "${log_path}"; then
        print_success "TensorRT BF16 test passed"
        echo "Engine saved to: ${engine_path}"
        return 0
    else
        print_warning "TensorRT BF16 test failed (expected - see issue #4647)"
        print_info "Check log file: ${log_path}"
        return 1
    fi
}

test_workaround_debug_tensor() {
    print_header "Testing Workaround: Debug Tensor"
    
    if ! command -v polygraphy &> /dev/null; then
        print_warning "Polygraphy not available, skipping workaround test"
        return 0
    fi
    
    local engine_path="${TEST_DIR}/sdpa_visual_bf16_debug_${TIMESTAMP}.engine"
    local log_path="${TEST_DIR}/tensorrt_bf16_debug_${TIMESTAMP}.log"
    
    print_info "Testing with --mark-debug workaround..."
    print_info "This prevents aggressive layer fusion"
    
    if polygraphy run "${MODEL_NAME}" \
        --model-type onnx \
        --onnxrt \
        --trt \
        --validate \
        --val-range [-100,100] \
        --bf16 \
        --mark-debug /Reshape_6_output_0 \
        --trt-min-shapes ${MIN_SHAPES} \
        --trt-opt-shapes ${OPT_SHAPES} \
        --trt-max-shapes ${MAX_SHAPES} \
        --input-shapes ${INPUT_SHAPES} \
        --save-engine "${engine_path}" \
        --atol 1e-2 \
        --rtol 1e-2 \
        --verbose 2>&1 | tee "${log_path}"; then
        print_success "Workaround test passed - accuracy improved!"
        echo "Engine saved to: ${engine_path}"
        return 0
    else
        print_warning "Workaround test failed"
        print_info "Check log file: ${log_path}"
        return 1
    fi
}

generate_report() {
    print_header "Generating Test Report"
    
    local report_file="${TEST_DIR}/test_report_${TIMESTAMP}.txt"
    
    cat > "${report_file}" << EOF
SDPA Accuracy Test Report
=========================
Timestamp: ${TIMESTAMP}
Model: ${MODEL_NAME}

Test Results:
-------------
EOF
    
    # Append test results
    if [ -f "${LOG_FILE}" ]; then
        echo "" >> "${report_file}"
        echo "Detailed logs available in: ${LOG_FILE}" >> "${report_file}"
    fi
    
    print_success "Report generated: ${report_file}"
    
    # Display summary
    print_header "Test Summary"
    cat "${report_file}"
}

################################################################################
# Main Test Execution
################################################################################

main() {
    local test_mode="${1:-full}"
    
    print_header "SDPA Accuracy Test Suite"
    echo "Mode: ${test_mode}"
    echo "Timestamp: ${TIMESTAMP}"
    echo ""
    
    # Check dependencies
    check_dependencies
    
    # Setup environment
    setup_test_environment
    
    # Export model
    if ! export_onnx_model; then
        print_error "Failed to export model. Exiting."
        exit 1
    fi
    
    # Validate with ONNX Runtime
    if ! validate_onnx_runtime; then
        print_error "ONNX Runtime validation failed. Exiting."
        exit 1
    fi
    
    # Run tests based on mode
    case "${test_mode}" in
        --quick)
            print_info "Running quick tests only"
            test_tensorrt_fp32
            ;;
        --workaround)
            print_info "Running workaround tests"
            test_tensorrt_bf16
            test_workaround_debug_tensor
            ;;
        --full|*)
            print_info "Running full test suite"
            test_tensorrt_fp32
            test_tensorrt_bf16
            test_workaround_debug_tensor
            ;;
    esac
    
    # Generate report
    generate_report
    
    print_header "Testing Complete"
    print_success "All tests finished. Check ${TEST_DIR} for results."
}

# Run main function with arguments
main "$@"
