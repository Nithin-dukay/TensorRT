#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Deploy ResNet-50 Model (Simple Example)

set -e

echo "=========================================="
echo "Deploying ResNet-50 Model"
echo "=========================================="

# Using CLI arguments
trt-multimodal-deploy \
  --model microsoft/resnet-50 \
  --model-name resnet50 \
  --enable-triton \
  --fp16 \
  --work-dir ./workspace/resnet50 \
  --verbose

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "To start Triton Server:"
echo "  cd workspace/resnet50"
echo "  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
echo "    -v \$(pwd)/model_repository:/models \\"
echo "    nvcr.io/nvidia/tritonserver:24.07-py3 \\"
echo "    tritonserver --model-repository=/models"
echo ""
echo "To test the deployment:"
echo "  python workspace/resnet50/resnet50_client.py"
