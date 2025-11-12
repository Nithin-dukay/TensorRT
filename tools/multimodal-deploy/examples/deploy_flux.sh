#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example script to deploy FLUX diffusion model
#

set -e

echo "=========================================="
echo "FLUX Model Deployment Example"
echo "=========================================="

# Configuration
MODEL_NAME="flux"
CONFIG_FILE="configs/flux.yaml"
OUTPUT_DIR="./models"
PRECISION="fp16"

# Check if running in Docker
if [ -f /.dockerenv ]; then
    echo "Running inside Docker container"
else
    echo "Running on host system"
fi

# Step 1: Deploy model
echo ""
echo "Step 1: Deploying FLUX model..."
trt-multimodal-deploy \
    --model black-forest-labs/FLUX.1-dev \
    --config ${CONFIG_FILE} \
    --output-dir ${OUTPUT_DIR} \
    --precision ${PRECISION} \
    --enable-triton \
    --verbose

# Step 2: Verify deployment
echo ""
echo "Step 2: Verifying deployment..."
if [ -f "${OUTPUT_DIR}/tensorrt/flux.engine" ]; then
    echo "✓ TensorRT engine created successfully"
else
    echo "✗ TensorRT engine not found"
    exit 1
fi

if [ -d "${OUTPUT_DIR}/triton_model_repository/flux" ]; then
    echo "✓ Triton model repository created successfully"
else
    echo "✗ Triton model repository not found"
    exit 1
fi

# Step 3: Start Triton Server (optional)
echo ""
echo "Step 3: Starting Triton Server..."
echo "Run the following command to start Triton Server:"
echo ""
echo "  tritonserver --model-repository=${OUTPUT_DIR}/triton_model_repository"
echo ""
echo "Or use Docker Compose:"
echo ""
echo "  docker-compose --profile serve up triton"
echo ""

echo "=========================================="
echo "Deployment completed successfully!"
echo "=========================================="
