#!/bin/bash
#
# Example: Deploy Whisper Large V3 for Speech-to-Text
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -e

echo "=========================================="
echo "Deploying Whisper Large V3"
echo "=========================================="
echo ""

# Configuration
MODEL="openai/whisper-large-v3"
OUTPUT_DIR="./output/whisper"
CONFIG="configs/whisper.yaml"

# Deploy model
trt-multimodal-deploy \
  --model "$MODEL" \
  --config "$CONFIG" \
  --enable-triton \
  --fp16 \
  --auto-profiles \
  --output-dir "$OUTPUT_DIR" \
  --verbose

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Start Triton Server:"
echo "   cd $OUTPUT_DIR/triton_model_repo"
echo "   ./start_triton.sh"
echo ""
echo "2. Test inference:"
echo "   python test_client.py"
echo ""
