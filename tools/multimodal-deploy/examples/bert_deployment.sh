#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Deploy BERT model with TensorRT Multi-Modal Deployment Tool

set -e

echo "=========================================="
echo "BERT Model Deployment Example"
echo "=========================================="

# Configuration
MODEL_NAME="bert-base-uncased"
OUTPUT_DIR="./deployment/bert"
PRECISION="fp16"
BATCH_SIZES="1,8,32"

# Step 1: One-click deployment
echo ""
echo "[1/1] Running one-click deployment..."
trt-multimodal-deploy deploy \
  --model ${MODEL_NAME} \
  --framework huggingface \
  --precision ${PRECISION} \
  --batch-sizes ${BATCH_SIZES} \
  --output-dir ${OUTPUT_DIR} \
  --enable-triton

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "To start Triton server:"
echo "  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
echo "    -v $(pwd)/${OUTPUT_DIR}/model_repository:/models \\"
echo "    nvcr.io/nvidia/tritonserver:24.07-py3 \\"
echo "    tritonserver --model-repository=/models"
echo ""
echo "To test inference:"
echo "  trt-multimodal-deploy validate \\"
echo "    --triton-url localhost:8001 \\"
echo "    --model-name bert_base_uncased"
