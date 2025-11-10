#!/bin/bash

# Script to debug FP16 NaN issues in TensorRT models using Polygraphy
# This script automates the workflow described in debugging_fp16_nan_issues.md

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored messages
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

print_step() {
    echo -e "\n${GREEN}===================================================${NC}"
    echo -e "${GREEN}STEP $1: $2${NC}"
    echo -e "${GREEN}===================================================${NC}\n"
}

# Function to display usage
usage() {
    cat << EOF
Usage: $0 -m MODEL_PATH [OPTIONS]

Debug FP16 NaN issues in TensorRT models using Polygraphy.

Required Arguments:
    -m, --model PATH            Path to ONNX model

Optional Arguments:
    -d, --data-loader PATH      Path to data loader script
    -s, --input-shapes SHAPES   Input shapes (e.g., "input:[1,3,224,224]")
    -o, --output-dir DIR        Output directory for artifacts (default: ./fp16_debug)
    -h, --help                  Show this help message

Examples:
    # Basic usage
    $0 -m model.onnx

    # With custom data loader
    $0 -m model.onnx -d loader.py

    # With input shapes
    $0 -m model.onnx -s "input:[1,3,224,224]"

    # Full example
    $0 -m model.onnx -d loader.py -s "input:[1,3,224,224]" -o ./debug_output

EOF
    exit 1
}

# Parse command line arguments
MODEL_PATH=""
DATA_LOADER=""
INPUT_SHAPES=""
OUTPUT_DIR="./fp16_debug"

while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL_PATH="$2"
            shift 2
            ;;
        -d|--data-loader)
            DATA_LOADER="$2"
            shift 2
            ;;
        -s|--input-shapes)
            INPUT_SHAPES="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            ;;
    esac
done

# Validate required arguments
if [ -z "$MODEL_PATH" ]; then
    print_error "Model path is required"
    usage
fi

if [ ! -f "$MODEL_PATH" ]; then
    print_error "Model file not found: $MODEL_PATH"
    exit 1
fi

if [ -n "$DATA_LOADER" ] && [ ! -f "$DATA_LOADER" ]; then
    print_error "Data loader script not found: $DATA_LOADER"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"
print_success "Created output directory: $OUTPUT_DIR"

# Build data loader argument
DATA_LOADER_ARG=""
if [ -n "$DATA_LOADER" ]; then
    DATA_LOADER_ARG="--data-loader-script $DATA_LOADER"
fi

# Build input shapes argument
INPUT_SHAPES_ARG=""
if [ -n "$INPUT_SHAPES" ]; then
    INPUT_SHAPES_ARG="--override-input-shapes $INPUT_SHAPES"
fi

# Define output files
FOLDED_MODEL="$OUTPUT_DIR/folded.onnx"
INPUTS_JSON="$OUTPUT_DIR/inputs.json"
GOLDEN_JSON="$OUTPUT_DIR/layerwise_golden.json"
LAYERWISE_INPUTS="$OUTPUT_DIR/layerwise_inputs.json"
INITIAL_REDUCED="$OUTPUT_DIR/initial_reduced.onnx"
FINAL_REDUCED="$OUTPUT_DIR/final_reduced.onnx"
LAYERS_TXT="$OUTPUT_DIR/model_layers.txt"
REDUCED_LAYERS_TXT="$OUTPUT_DIR/reduced_layers.txt"

print_info "Starting FP16 NaN debugging workflow..."
print_info "Model: $MODEL_PATH"
print_info "Output directory: $OUTPUT_DIR"

# ============================================================================
# STEP 1: Inspect the original model
# ============================================================================
print_step 1 "Inspecting Original Model"

polygraphy inspect model "$MODEL_PATH" --show layers > "$LAYERS_TXT"
print_success "Model inspection saved to: $LAYERS_TXT"
print_info "Model structure:"
head -n 20 "$LAYERS_TXT"
echo "..."

# ============================================================================
# STEP 2: Prepare the model (fold constants and freeze shapes)
# ============================================================================
print_step 2 "Preparing Model (Folding Constants)"

if [ -n "$INPUT_SHAPES_ARG" ]; then
    print_info "Freezing input shapes: $INPUT_SHAPES"
    polygraphy surgeon sanitize "$MODEL_PATH" -o "$FOLDED_MODEL" \
        --fold-constants $INPUT_SHAPES_ARG
else
    print_warning "No input shapes specified. Dynamic shapes will use default values."
    polygraphy surgeon sanitize "$MODEL_PATH" -o "$FOLDED_MODEL" \
        --fold-constants
fi

print_success "Prepared model saved to: $FOLDED_MODEL"

# ============================================================================
# STEP 3: Generate golden values with ONNX-Runtime
# ============================================================================
print_step 3 "Generating Golden Reference Values (ONNX-Runtime)"

print_info "This step uses ONNX-Runtime to generate correct outputs for all layers..."
print_info "Note: --onnx-outputs mark all works fine with ONNX-Runtime (no Myelin issues)"

polygraphy run "$FOLDED_MODEL" --onnxrt \
    $DATA_LOADER_ARG \
    --save-inputs "$INPUTS_JSON" \
    --onnx-outputs mark all \
    --save-outputs "$GOLDEN_JSON"

print_success "Inputs saved to: $INPUTS_JSON"
print_success "Golden outputs saved to: $GOLDEN_JSON"

# ============================================================================
# STEP 4: Create layerwise input data
# ============================================================================
print_step 4 "Creating Layerwise Input Data"

print_info "Combining inputs and intermediate outputs..."
polygraphy data to-input "$INPUTS_JSON" "$GOLDEN_JSON" -o "$LAYERWISE_INPUTS"

print_success "Layerwise inputs saved to: $LAYERWISE_INPUTS"

# ============================================================================
# STEP 5: Reduce the model (bisect mode)
# ============================================================================
print_step 5 "Reducing Model to Find Failing Subgraph (Bisect Mode)"

print_info "This uses binary search to find the failing subgraph..."
print_info "This may take 5-10 minutes depending on model size..."

polygraphy debug reduce "$FOLDED_MODEL" -o "$INITIAL_REDUCED" \
    --mode=bisect \
    --load-inputs "$LAYERWISE_INPUTS" \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs "$LAYERWISE_INPUTS" \
        --validate -v

print_success "Initial reduced model saved to: $INITIAL_REDUCED"

# ============================================================================
# STEP 6: Further reduce (linear mode)
# ============================================================================
print_step 6 "Further Reducing Model (Linear Mode)"

print_info "Refining the reduced model to find minimal failing subgraph..."
print_info "This may take longer than bisect mode..."

polygraphy debug reduce "$INITIAL_REDUCED" -o "$FINAL_REDUCED" \
    --mode=linear \
    --load-inputs "$LAYERWISE_INPUTS" \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs "$LAYERWISE_INPUTS" \
        --validate -v

print_success "Final reduced model saved to: $FINAL_REDUCED"

# ============================================================================
# STEP 7: Inspect the reduced model
# ============================================================================
print_step 7 "Inspecting Reduced Model"

polygraphy inspect model "$FINAL_REDUCED" --show layers > "$REDUCED_LAYERS_TXT"
print_success "Reduced model inspection saved to: $REDUCED_LAYERS_TXT"

print_info "Problematic layers:"
cat "$REDUCED_LAYERS_TXT"

# ============================================================================
# STEP 8: Sanity check with ONNX-Runtime FP16
# ============================================================================
print_step 8 "Sanity Check: Testing FP16 with ONNX-Runtime"

print_info "Converting model to FP16 and testing with ONNX-Runtime..."
print_info "This helps determine if the issue is TensorRT-specific or a model limitation..."

FP16_MODEL="$OUTPUT_DIR/model_fp16.onnx"
polygraphy convert "$FINAL_REDUCED" --fp-to-fp16 -o "$FP16_MODEL"

print_info "Testing FP16 model with ONNX-Runtime..."
if polygraphy run "$FP16_MODEL" --onnxrt \
    --load-inputs "$LAYERWISE_INPUTS" \
    --validate -v 2>&1 | grep -q "NaN Detected"; then
    print_warning "ONNX-Runtime also produces NaN in FP16!"
    print_warning "This suggests a model limitation, not a TensorRT-specific issue."
    print_warning "Consider:"
    print_warning "  - Retraining with input normalization"
    print_warning "  - Using batch normalization"
    print_warning "  - Quantization-aware training (QAT)"
else
    print_success "ONNX-Runtime works fine in FP16."
    print_info "This is a TensorRT-specific issue."
fi

# ============================================================================
# STEP 9: Find layers needing FP32
# ============================================================================
print_step 9 "Finding Layers That Need FP32 Precision"

print_info "Using debug precision to identify layers requiring FP32..."
print_info "This may take 10-20 minutes..."

PRECISION_LOG="$OUTPUT_DIR/precision_debug.log"

if polygraphy debug precision "$FINAL_REDUCED" \
    --fp16 \
    --precision-constraints obey \
    --int-min 0 --int-max 0 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs "$LAYERWISE_INPUTS" \
        --load-outputs "$GOLDEN_JSON" \
        --atol 0.001 --rtol 0.001 2>&1 | tee "$PRECISION_LOG"; then
    print_success "Precision debugging completed. Log saved to: $PRECISION_LOG"
else
    print_warning "Precision debugging encountered issues. Check log: $PRECISION_LOG"
fi

# ============================================================================
# SUMMARY
# ============================================================================
print_step "COMPLETE" "Debugging Workflow Finished"

cat << EOF

${GREEN}Summary of Results:${NC}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

${BLUE}Output Files:${NC}
  - Original model layers:    $LAYERS_TXT
  - Folded model:             $FOLDED_MODEL
  - Reduced model:            $FINAL_REDUCED
  - Reduced model layers:     $REDUCED_LAYERS_TXT
  - Layerwise inputs:         $LAYERWISE_INPUTS
  - Golden outputs:           $GOLDEN_JSON
  - Precision debug log:      $PRECISION_LOG

${BLUE}Next Steps:${NC}

1. ${YELLOW}Review the problematic layers:${NC}
   cat $REDUCED_LAYERS_TXT

2. ${YELLOW}Apply precision constraints to your model:${NC}
   polygraphy run $MODEL_PATH --trt --fp16 \\
       --layer-precisions layer_name_1:float32 layer_name_2:float32 \\
       --precision-constraints obey \\
       $DATA_LOADER_ARG

3. ${YELLOW}Or create a network postprocessing script:${NC}
   See: tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/

4. ${YELLOW}If ONNX-Runtime also fails in FP16:${NC}
   Consider retraining the model with better normalization

${BLUE}Documentation:${NC}
  - Full guide: documents/debugging_fp16_nan_issues.md
  - Quick start: documents/fp16_nan_debugging_quickstart.md

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

EOF

print_success "All artifacts saved to: $OUTPUT_DIR"
print_info "You can now analyze the results and apply fixes to your model."
