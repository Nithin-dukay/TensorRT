#!/bin/bash

################################################################################
# TensorRT Engine Builder for Large Models
# 
# This script helps build TensorRT engines from ONNX models with memory
# constraints, particularly useful for large models on GPUs with limited VRAM.
#
# Usage: ./build_large_model_engine.sh <onnx_file> [options]
#
# Example:
#   ./build_large_model_engine.sh llava.onnx --gpu-memory 24
#
################################################################################

set -e

# Default values
ONNX_FILE=""
OUTPUT_ENGINE=""
GPU_MEMORY_GB=24
OPTIMIZATION_LEVEL=1
PRECISION="fp16"
MAX_TACTICS=20
WORKSPACE_SIZE=""
USE_TIMING_CACHE=true
TIMING_CACHE_FILE=""
VERBOSE=false

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to display help
show_help() {
    cat << EOF
Usage: $0 <onnx_file> [options]

Build TensorRT engines from ONNX models with optimized memory settings.

Required Arguments:
  <onnx_file>                Path to the ONNX model file

Optional Arguments:
  -o, --output <file>        Output engine file (default: <onnx_file>.engine)
  -g, --gpu-memory <GB>      Available GPU memory in GB (default: 24)
  -l, --opt-level <0-5>      Builder optimization level (default: 1)
  -p, --precision <type>     Precision: fp32, fp16, int8, best (default: fp16)
  -w, --workspace <size>     Workspace size (e.g., 4G, 2048M) (default: auto)
  -t, --max-tactics <num>    Maximum number of tactics to evaluate (default: 20)
  -c, --timing-cache <file>  Timing cache file (default: <onnx_file>.cache)
  --no-cache                 Disable timing cache
  -v, --verbose              Enable verbose output
  -h, --help                 Show this help message

Precision Options:
  fp32    - Full precision (highest memory usage)
  fp16    - Half precision (recommended for most cases)
  int8    - 8-bit integer (requires calibration, lowest memory)
  best    - Enable all precisions for best performance

Examples:
  # Basic usage with defaults (FP16, 24GB GPU)
  $0 model.onnx

  # Build for RTX 3090 with conservative settings
  $0 llava.onnx --gpu-memory 24 --opt-level 0 --workspace 4G

  # Build with INT8 precision
  $0 model.onnx --precision int8 --workspace 2G

  # Build with maximum optimization (requires more memory)
  $0 model.onnx --opt-level 3 --workspace 12G --max-tactics 50

EOF
}

# Parse command line arguments
if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

ONNX_FILE="$1"
shift

while [[ $# -gt 0 ]]; do
    case $1 in
        -o|--output)
            OUTPUT_ENGINE="$2"
            shift 2
            ;;
        -g|--gpu-memory)
            GPU_MEMORY_GB="$2"
            shift 2
            ;;
        -l|--opt-level)
            OPTIMIZATION_LEVEL="$2"
            shift 2
            ;;
        -p|--precision)
            PRECISION="$2"
            shift 2
            ;;
        -w|--workspace)
            WORKSPACE_SIZE="$2"
            shift 2
            ;;
        -t|--max-tactics)
            MAX_TACTICS="$2"
            shift 2
            ;;
        -c|--timing-cache)
            TIMING_CACHE_FILE="$2"
            shift 2
            ;;
        --no-cache)
            USE_TIMING_CACHE=false
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Validate ONNX file exists
if [ ! -f "$ONNX_FILE" ]; then
    print_error "ONNX file not found: $ONNX_FILE"
    exit 1
fi

# Set default output engine name if not specified
if [ -z "$OUTPUT_ENGINE" ]; then
    OUTPUT_ENGINE="${ONNX_FILE%.onnx}.engine"
fi

# Set default timing cache file if not specified
if [ -z "$TIMING_CACHE_FILE" ]; then
    TIMING_CACHE_FILE="${ONNX_FILE%.onnx}.cache"
fi

# Calculate workspace size based on GPU memory if not specified
if [ -z "$WORKSPACE_SIZE" ]; then
    # Use approximately 1/3 of GPU memory for workspace
    WORKSPACE_MB=$((GPU_MEMORY_GB * 1024 / 3))
    WORKSPACE_SIZE="${WORKSPACE_MB}M"
fi

print_info "Building TensorRT engine with the following settings:"
echo "  ONNX Model:          $ONNX_FILE"
echo "  Output Engine:       $OUTPUT_ENGINE"
echo "  GPU Memory:          ${GPU_MEMORY_GB}GB"
echo "  Optimization Level:  $OPTIMIZATION_LEVEL"
echo "  Precision:           $PRECISION"
echo "  Workspace Size:      $WORKSPACE_SIZE"
echo "  Max Tactics:         $MAX_TACTICS"
echo "  Timing Cache:        $([ "$USE_TIMING_CACHE" = true ] && echo "$TIMING_CACHE_FILE" || echo "disabled")"
echo ""

# Check available GPU memory
print_info "Checking available GPU memory..."
if command -v nvidia-smi &> /dev/null; then
    AVAILABLE_MEMORY=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
    AVAILABLE_MEMORY_GB=$((AVAILABLE_MEMORY / 1024))
    echo "  Available GPU Memory: ${AVAILABLE_MEMORY_GB}GB"
    
    if [ $AVAILABLE_MEMORY_GB -lt $((GPU_MEMORY_GB * 2 / 3)) ]; then
        print_warning "Available GPU memory (${AVAILABLE_MEMORY_GB}GB) is less than 2/3 of specified GPU memory (${GPU_MEMORY_GB}GB)"
        print_warning "Consider closing other GPU applications or reducing workspace size"
    fi
else
    print_warning "nvidia-smi not found, cannot check available GPU memory"
fi

# Build trtexec command
TRTEXEC_CMD="trtexec --onnx=$ONNX_FILE --saveEngine=$OUTPUT_ENGINE"

# Add precision flags
case $PRECISION in
    fp32)
        # No additional flags needed, fp32 is default
        ;;
    fp16)
        TRTEXEC_CMD="$TRTEXEC_CMD --fp16"
        ;;
    int8)
        TRTEXEC_CMD="$TRTEXEC_CMD --int8"
        print_warning "INT8 precision requires calibration data for best accuracy"
        ;;
    best)
        TRTEXEC_CMD="$TRTEXEC_CMD --best"
        print_warning "Best precision mode may require more memory"
        ;;
    *)
        print_error "Invalid precision: $PRECISION (must be fp32, fp16, int8, or best)"
        exit 1
        ;;
esac

# Add memory and optimization settings
TRTEXEC_CMD="$TRTEXEC_CMD --memPoolSize=workspace:$WORKSPACE_SIZE"
TRTEXEC_CMD="$TRTEXEC_CMD --builderOptimizationLevel=$OPTIMIZATION_LEVEL"
TRTEXEC_CMD="$TRTEXEC_CMD --maxTactics=$MAX_TACTICS"

# Add timing cache if enabled
if [ "$USE_TIMING_CACHE" = true ]; then
    TRTEXEC_CMD="$TRTEXEC_CMD --timingCacheFile=$TIMING_CACHE_FILE"
fi

# Add verbose flag if enabled
if [ "$VERBOSE" = true ]; then
    TRTEXEC_CMD="$TRTEXEC_CMD --verbose"
fi

# Print command
print_info "Executing command:"
echo "  $TRTEXEC_CMD"
echo ""

# Execute trtexec
print_info "Building engine... This may take several minutes."
echo ""

if eval "$TRTEXEC_CMD"; then
    echo ""
    print_info "Engine built successfully!"
    
    if [ -f "$OUTPUT_ENGINE" ]; then
        ENGINE_SIZE=$(du -h "$OUTPUT_ENGINE" | cut -f1)
        echo "  Output file: $OUTPUT_ENGINE"
        echo "  Engine size: $ENGINE_SIZE"
    fi
    
    if [ "$USE_TIMING_CACHE" = true ] && [ -f "$TIMING_CACHE_FILE" ]; then
        CACHE_SIZE=$(du -h "$TIMING_CACHE_FILE" | cut -f1)
        echo "  Timing cache: $TIMING_CACHE_FILE (${CACHE_SIZE})"
    fi
    
    echo ""
    print_info "To run inference with this engine:"
    echo "  trtexec --loadEngine=$OUTPUT_ENGINE"
    
    exit 0
else
    echo ""
    print_error "Engine build failed!"
    echo ""
    print_info "Troubleshooting suggestions:"
    echo "  1. Reduce workspace size: --workspace 2G"
    echo "  2. Lower optimization level: --opt-level 0"
    echo "  3. Reduce max tactics: --max-tactics 10"
    echo "  4. Try different precision: --precision fp16"
    echo "  5. Check GPU memory: nvidia-smi"
    echo ""
    print_info "For more information, see: documents/troubleshooting_memory_issues.md"
    
    exit 1
fi
