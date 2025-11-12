#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Deploy Whisper Large V3 model
#

set -e

echo "=========================================="
echo "Whisper Large V3 Deployment Example"
echo "=========================================="

# Configuration
MODEL_NAME="openai/whisper-large-v3"
OUTPUT_DIR="./deployment_output/whisper"
ONNX_PATH="./whisper_large_v3.onnx"

# Step 1: Check if ONNX model exists
if [ ! -f "$ONNX_PATH" ]; then
    echo "Error: ONNX model not found at $ONNX_PATH"
    echo "Please export your model to ONNX format first."
    echo ""
    echo "Example using Optimum:"
    echo "  pip install optimum[exporters]"
    echo "  optimum-cli export onnx --model $MODEL_NAME --task automatic-speech-recognition $ONNX_PATH"
    exit 1
fi

# Step 2: Deploy with TensorRT
echo ""
echo "Step 1: Building TensorRT engine..."
trt-multimodal-deploy \
    --model "$MODEL_NAME" \
    --onnx-path "$ONNX_PATH" \
    --precision fp16 \
    --workspace-size 4 \
    --enable-triton \
    --max-batch-size 16 \
    --dynamic-batching \
    --benchmark \
    --output-dir "$OUTPUT_DIR" \
    --verbose

# Step 3: Start Triton Server (if not already running)
echo ""
echo "Step 2: Starting Triton Server..."
echo "Run the following command to start Triton Server:"
echo ""
echo "  tritonserver --model-repository=$OUTPUT_DIR/triton_repo"
echo ""
echo "Or use Docker:"
echo ""
echo "  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
echo "    -v $OUTPUT_DIR/triton_repo:/models \\"
echo "    nvcr.io/nvidia/tritonserver:24.01-py3 \\"
echo "    tritonserver --model-repository=/models"
echo ""

echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo "Engine: $OUTPUT_DIR/engines/whisper-large-v3.plan"
echo "Triton Repo: $OUTPUT_DIR/triton_repo"
echo ""
echo "Test inference with:"
echo "  curl -X POST http://localhost:8000/v2/models/whisper-large-v3/infer"
