#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Deploy FLUX.1 model
#

set -e

echo "=========================================="
echo "FLUX.1 Deployment Example"
echo "=========================================="

# Configuration
MODEL_NAME="black-forest-labs/FLUX.1-dev"
MODEL_REVISION="357b94aee9d50ec88e5e6dd9550fd7f957cb1baa"
OUTPUT_DIR="./deployment_output/flux"
CONFIG_FILE="../configs/flux.yaml"

# Check for HuggingFace token (required for FLUX)
if [ -z "$HF_TOKEN" ]; then
    echo "Warning: HF_TOKEN environment variable not set."
    echo "FLUX.1-dev requires authentication. Set your token:"
    echo "  export HF_TOKEN=your_token_here"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Note: ONNX export for FLUX requires custom implementation
echo ""
echo "Note: FLUX.1 ONNX export requires model-specific implementation."
echo "This example assumes you have already exported the model to ONNX."
echo ""

ONNX_PATH="./flux_1_dev.onnx"

if [ ! -f "$ONNX_PATH" ]; then
    echo "Error: ONNX model not found at $ONNX_PATH"
    echo "Please export FLUX.1 to ONNX format first."
    exit 1
fi

# Deploy with TensorRT
echo "Building TensorRT engine for FLUX.1..."
trt-multimodal-deploy \
    --config "$CONFIG_FILE" \
    --onnx-path "$ONNX_PATH" \
    --hf-token "$HF_TOKEN" \
    --precision fp16 \
    --workspace-size 8 \
    --enable-triton \
    --max-batch-size 4 \
    --output-dir "$OUTPUT_DIR" \
    --verbose

echo ""
echo "=========================================="
echo "FLUX.1 Deployment Complete!"
echo "=========================================="
echo "Engine: $OUTPUT_DIR/engines/flux-1-dev.plan"
echo "Triton Repo: $OUTPUT_DIR/triton_repo"
