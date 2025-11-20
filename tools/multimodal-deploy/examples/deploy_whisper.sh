#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Deploy Whisper Speech-to-Text Model

set -e

echo "=========================================="
echo "Deploying Whisper Large V3 Model"
echo "=========================================="

# Using configuration file
trt-multimodal-deploy \
  --config configs/whisper.yaml \
  --verbose

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "To start Triton Server:"
echo "  cd workspace/whisper"
echo "  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
echo "    -v \$(pwd)/model_repository:/models \\"
echo "    nvcr.io/nvidia/tritonserver:24.07-py3 \\"
echo "    tritonserver --model-repository=/models"
echo ""
echo "To test the deployment:"
echo "  python workspace/whisper/whisper_large_v3_client.py"
