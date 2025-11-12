#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

set -e

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║   TensorRT Multi-Modal Model Deployment - Quick Start        ║"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

# Check for Docker
if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker is not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

# Check for NVIDIA Docker runtime
if ! docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "ERROR: NVIDIA Container Toolkit is not properly configured."
    echo "Please install NVIDIA Container Toolkit:"
    echo "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
    exit 1
fi

echo "✓ Docker and NVIDIA Container Toolkit are properly configured"
echo ""

# Build the Docker image
echo "Building Docker image (this may take 10-15 minutes)..."
docker build -t trt-multimodal:latest .

if [ $? -eq 0 ]; then
    echo "✓ Docker image built successfully"
else
    echo "ERROR: Docker build failed"
    exit 1
fi

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                    Setup Complete!                            ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""
echo "Quick Start Examples:"
echo ""
echo "1. Deploy FLUX model with Docker Compose:"
echo "   MODEL_ID=black-forest-labs/FLUX.1-dev \\"
echo "   MODEL_TYPE=flux \\"
echo "   ENABLE_FP16=true \\"
echo "   docker-compose --profile auto-deploy up"
echo ""
echo "2. Deploy Whisper model:"
echo "   docker run --rm --gpus all \\"
echo "     -v \$(pwd)/models:/models \\"
echo "     -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
echo "     trt-multimodal:latest \\"
echo "     auto-deploy \\"
echo "     --model openai/whisper-large-v3 \\"
echo "     --model-type whisper \\"
echo "     --fp16 \\"
echo "     --auto-profiles"
echo ""
echo "3. Convert model only (no Triton):"
echo "   docker run --rm --gpus all \\"
echo "     -v \$(pwd)/output:/output \\"
echo "     trt-multimodal:latest \\"
echo "     convert \\"
echo "     --model Qwen/Qwen2-VL-7B-Instruct \\"
echo "     --model-type qwen-vl \\"
echo "     --convert-only \\"
echo "     --fp16 \\"
echo "     --output-dir /output"
echo ""
echo "For more information, see README.md"
echo ""
