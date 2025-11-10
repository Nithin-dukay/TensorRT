#!/bin/bash
# Optimized TensorRT-LLM Engine Build Script
# Fixes GitHub Issue #4589: Low RPS (<1.0) performance
#
# This script builds a TensorRT-LLM engine optimized for high throughput
# on H100 GPUs with proper batching and KV cache configuration

set -e

# Model paths
CHECKPOINT_DIR=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/quant/
OUTPUT_DIR=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine/

# Optimized build parameters for H100
MAX_INPUT_LEN=32768              # Maximum input sequence length
MAX_BATCH_SIZE=128               # Increased from 32 for better throughput
MAX_NUM_TOKENS=8192              # Total tokens per batch
KV_CACHE_FREE_GPU_MEM_FRACTION=0.90  # Use 90% of free GPU memory for KV cache
WORKERS=2                        # Number of GPUs

echo "=========================================="
echo "Building TensorRT-LLM Engine (Optimized)"
echo "=========================================="
echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "Output: ${OUTPUT_DIR}"
echo "Max Batch Size: ${MAX_BATCH_SIZE}"
echo "Max Input Length: ${MAX_INPUT_LEN}"
echo "Max Num Tokens: ${MAX_NUM_TOKENS}"
echo "KV Cache Fraction: ${KV_CACHE_FREE_GPU_MEM_FRACTION}"
echo "Workers (GPUs): ${WORKERS}"
echo "=========================================="

# Verify checkpoint directory exists
if [ ! -d "${CHECKPOINT_DIR}" ]; then
    echo "ERROR: Checkpoint directory not found: ${CHECKPOINT_DIR}"
    exit 1
fi

# Create output directory if it doesn't exist
mkdir -p ${OUTPUT_DIR}

# Build the engine with optimized settings
echo "Starting engine build (this may take 30-60 minutes)..."
trtllm-build \
    --checkpoint_dir ${CHECKPOINT_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --max_input_len ${MAX_INPUT_LEN} \
    --max_batch_size ${MAX_BATCH_SIZE} \
    --max_num_tokens ${MAX_NUM_TOKENS} \
    --kv_cache_type paged \
    --kv_cache_free_gpu_mem_fraction ${KV_CACHE_FREE_GPU_MEM_FRACTION} \
    --gemm_plugin auto \
    --gpt_attention_plugin auto \
    --workers ${WORKERS} \
    --use_paged_context_fmha enable \
    --multiple_profiles enable \
    --max_beam_width 1 \
    --max_output_len 2048

BUILD_STATUS=$?

if [ ${BUILD_STATUS} -eq 0 ]; then
    echo "=========================================="
    echo "Engine build completed successfully!"
    echo "=========================================="
    echo ""
    echo "Engine location: ${OUTPUT_DIR}"
    echo ""
    echo "Verifying engine files..."
    ls -lh ${OUTPUT_DIR}
    echo ""
    echo "Next steps:"
    echo "1. Run modify_config_optimized.sh to update Triton configuration"
    echo "2. Deploy the updated KServe InferenceService"
    echo "3. Test with load_test.py to verify performance"
else
    echo "=========================================="
    echo "ERROR: Engine build failed with status ${BUILD_STATUS}"
    echo "=========================================="
    exit ${BUILD_STATUS}
fi
