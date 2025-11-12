#!/bin/bash
#
# Example: Deploy FLUX.1-dev Diffusion Model
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -e

echo "=========================================="
echo "Deploying FLUX.1-dev Diffusion Model"
echo "=========================================="
echo ""

# Configuration
MODEL="black-forest-labs/FLUX.1-dev"
REVISION="357b94aee9d50ec88e5e6dd9550fd7f957cb1baa"
OUTPUT_DIR="./output/flux"
CONFIG="configs/flux.yaml"

# Deploy model with FP16 and large workspace
trt-multimodal-deploy \
  --model "$MODEL" \
  --revision "$REVISION" \
  --config "$CONFIG" \
  --enable-triton \
  --fp16 \
  --workspace-size 8192 \
  --min-batch 1 \
  --opt-batch 1 \
  --max-batch 4 \
  --output-dir "$OUTPUT_DIR" \
  --verbose

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "Model deployed to: $OUTPUT_DIR"
echo ""
echo "To start Triton Server:"
echo "  cd $OUTPUT_DIR/triton_model_repo"
echo "  ./docker_run.sh"
echo ""
