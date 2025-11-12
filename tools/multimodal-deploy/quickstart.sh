#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Quick Start Script for TensorRT Multi-Modal Deployment
#

set -e

echo "=========================================="
echo "TensorRT Multi-Modal Deployment Tool"
echo "Quick Start Script"
echo "=========================================="
echo ""

# Check for NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. Please ensure NVIDIA drivers are installed."
    exit 1
fi

echo "✓ NVIDIA GPU detected:"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo ""

# Check for Docker
if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker not found. Please install Docker first."
    exit 1
fi

echo "✓ Docker found: $(docker --version)"
echo ""

# Check for NVIDIA Container Toolkit
if ! docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "ERROR: NVIDIA Container Toolkit not properly configured."
    echo "Please install it from: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
    exit 1
fi

echo "✓ NVIDIA Container Toolkit configured"
echo ""

# Build Docker image
echo "Building Docker image..."
docker build -t tensorrt-multimodal-deploy:latest .

if [ $? -eq 0 ]; then
    echo "✓ Docker image built successfully"
else
    echo "ERROR: Docker build failed"
    exit 1
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Example usage:"
echo ""
echo "1. Deploy Whisper model:"
echo "   docker run --gpus all -v \$(pwd)/workspace:/workspace/deployment_workspace \\"
echo "     tensorrt-multimodal-deploy:latest \\"
echo "     trt-multimodal-deploy --model openai/whisper-base --fp16 --enable-triton"
echo ""
echo "2. Use Docker Compose for full deployment:"
echo "   docker-compose up -d"
echo "   docker-compose exec trt-deploy trt-multimodal-deploy --model <model> --fp16 --enable-triton"
echo ""
echo "3. Start Triton Server:"
echo "   docker-compose up triton-server"
echo ""
echo "For more information, see README.md"
echo ""
