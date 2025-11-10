#!/bin/bash
################################################################################
# TensorRT Issue #4600 - Automated Fix Script
################################################################################
#
# This script automates the process of fixing QDQ ONNX models that fail
# with TensorRT 8.4 optimizer errors.
#
# Usage:
#   ./fix_qdq_model.sh <input_model.onnx> [output_model.onnx]
#
# Example:
#   ./fix_qdq_model.sh my_model.onnx fixed_model.onnx
#
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Print banner
echo "================================================================================"
echo "  TensorRT Issue #4600 - QDQ Model Fix Script"
echo "================================================================================"
echo ""

# Check arguments
if [ $# -lt 1 ]; then
    print_error "Missing required argument: input model path"
    echo ""
    echo "Usage: $0 <input_model.onnx> [output_model.onnx]"
    echo ""
    echo "Examples:"
    echo "  $0 my_model.onnx"
    echo "  $0 my_model.onnx fixed_model.onnx"
    exit 1
fi

INPUT_MODEL="$1"
OUTPUT_MODEL="${2:-fixed_${INPUT_MODEL}}"
REPORT_FILE="${OUTPUT_MODEL%.onnx}_report.txt"

# Validate input file exists
if [ ! -f "$INPUT_MODEL" ]; then
    print_error "Input model not found: $INPUT_MODEL"
    exit 1
fi

print_info "Input model:  $INPUT_MODEL"
print_info "Output model: $OUTPUT_MODEL"
print_info "Report file:  $REPORT_FILE"
echo ""

# Step 1: Check Python
print_info "Step 1/5: Checking Python installation..."
if ! command_exists python3; then
    print_error "Python 3 is not installed"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
print_success "Python $PYTHON_VERSION found"
echo ""

# Step 2: Check/Install dependencies
print_info "Step 2/5: Checking Python dependencies..."

REQUIRED_PACKAGES=("onnx" "numpy")
MISSING_PACKAGES=()

for package in "${REQUIRED_PACKAGES[@]}"; do
    if ! python3 -c "import $package" 2>/dev/null; then
        MISSING_PACKAGES+=("$package")
    fi
done

# Check onnx_graphsurgeon separately (different import name)
if ! python3 -c "import onnx_graphsurgeon" 2>/dev/null; then
    MISSING_PACKAGES+=("onnx-graphsurgeon")
fi

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    print_warning "Missing packages: ${MISSING_PACKAGES[*]}"
    print_info "Installing missing packages..."
    
    if command_exists pip3; then
        pip3 install "${MISSING_PACKAGES[@]}" || {
            print_error "Failed to install packages"
            print_info "Please install manually: pip3 install ${MISSING_PACKAGES[*]}"
            exit 1
        }
        print_success "Packages installed successfully"
    else
        print_error "pip3 not found. Please install packages manually:"
        print_info "pip3 install ${MISSING_PACKAGES[*]}"
        exit 1
    fi
else
    print_success "All required packages are installed"
fi
echo ""

# Step 3: Run environment test
print_info "Step 3/5: Testing TensorRT environment..."
if [ -f "test_tensorrt_qdq.py" ]; then
    python3 test_tensorrt_qdq.py --model "$INPUT_MODEL" || {
        print_warning "Environment test completed with warnings"
        print_info "Continuing with model optimization..."
    }
else
    print_warning "test_tensorrt_qdq.py not found, skipping environment test"
fi
echo ""

# Step 4: Run the fix script
print_info "Step 4/5: Analyzing and optimizing model..."
if [ ! -f "ISSUE_4600_FIX_SCRIPT.py" ]; then
    print_error "ISSUE_4600_FIX_SCRIPT.py not found in current directory"
    exit 1
fi

python3 ISSUE_4600_FIX_SCRIPT.py \
    --input "$INPUT_MODEL" \
    --output "$OUTPUT_MODEL" \
    --report "$REPORT_FILE" \
    --verbose || {
    print_error "Model optimization failed"
    exit 1
}

print_success "Model optimization completed"
echo ""

# Step 5: Verify output
print_info "Step 5/5: Verifying output..."

if [ ! -f "$OUTPUT_MODEL" ]; then
    print_error "Output model was not created: $OUTPUT_MODEL"
    exit 1
fi

OUTPUT_SIZE=$(du -h "$OUTPUT_MODEL" | cut -f1)
print_success "Output model created: $OUTPUT_MODEL ($OUTPUT_SIZE)"

if [ -f "$REPORT_FILE" ]; then
    REPORT_SIZE=$(du -h "$REPORT_FILE" | cut -f1)
    print_success "Analysis report created: $REPORT_FILE ($REPORT_SIZE)"
fi
echo ""

# Print summary
echo "================================================================================"
echo "  Summary"
echo "================================================================================"
echo ""
print_success "Model optimization completed successfully!"
echo ""
echo "Files created:"
echo "  ✓ Optimized model: $OUTPUT_MODEL"
echo "  ✓ Analysis report: $REPORT_FILE"
echo ""
echo "Next steps:"
echo ""
echo "  1. Review the analysis report:"
echo "     cat $REPORT_FILE"
echo ""
echo "  2. Test with TensorRT (if trtexec is available):"
echo "     trtexec --onnx=$OUTPUT_MODEL --int8 --fp16 --workspace=4096"
echo ""
echo "  3. If issues persist:"
echo "     - Try different trtexec flags (see ISSUE_4600_README.md)"
echo "     - Upgrade to TensorRT 8.5+ (strongly recommended)"
echo "     - Check the troubleshooting guide in ISSUE_4600_README.md"
echo ""
echo "  4. Validate accuracy:"
echo "     - Compare outputs between original and fixed model"
echo "     - Test on your validation dataset"
echo ""
echo "================================================================================"

# Optional: Try to build with trtexec if available
if command_exists trtexec; then
    echo ""
    read -p "Would you like to test the model with trtexec now? (y/N) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Building TensorRT engine..."
        echo ""
        
        trtexec --onnx="$OUTPUT_MODEL" \
                --int8 \
                --fp16 \
                --workspace=4096 \
                --verbose \
                --dumpProfile || {
            print_error "TensorRT engine build failed"
            print_info "Please review the error messages above"
            print_info "See ISSUE_4600_README.md for troubleshooting steps"
            exit 1
        }
        
        echo ""
        print_success "TensorRT engine built successfully!"
    fi
else
    print_info "trtexec not found in PATH. Skipping TensorRT test."
    print_info "To test manually, run:"
    print_info "  trtexec --onnx=$OUTPUT_MODEL --int8 --fp16 --workspace=4096"
fi

echo ""
print_success "All done! 🎉"
echo ""

exit 0
