#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example: Complete Docker-based deployment workflow
#

set -e

echo "=========================================="
echo "Docker-based Multi-Modal Deployment"
echo "=========================================="

# Navigate to docker directory
cd "$(dirname "$0")/../../docker"

# Step 1: Build Docker images
echo ""
echo "Step 1: Building Docker images..."
docker-compose -f docker-compose.multimodal.yml build

# Step 2: Start services
echo ""
echo "Step 2: Starting services..."
docker-compose -f docker-compose.multimodal.yml up -d

# Wait for services to be ready
echo ""
echo "Waiting for services to start..."
sleep 10

# Step 3: Check service status
echo ""
echo "Step 3: Checking service status..."
docker-compose -f docker-compose.multimodal.yml ps

# Step 4: Example deployment inside container
echo ""
echo "Step 4: Example model deployment..."
echo ""
echo "To deploy a model, run:"
echo ""
echo "  docker exec -it trt-model-builder bash"
echo ""
echo "Inside the container:"
echo ""
echo "  # Deploy Whisper model"
echo "  trt-multimodal-deploy \\"
echo "    --config /opt/multimodal-deploy/configs/whisper.yaml \\"
echo "    --onnx-path /workspace/whisper.onnx \\"
echo "    --enable-triton \\"
echo "    --output-dir /triton_repo"
echo ""
echo "  # Exit container"
echo "  exit"
echo ""

# Step 5: Access Triton Server
echo "Step 5: Triton Server endpoints:"
echo "  HTTP:    http://localhost:8000"
echo "  gRPC:    localhost:8001"
echo "  Metrics: http://localhost:8002/metrics"
echo ""

# Step 6: Cleanup instructions
echo "To stop services:"
echo "  docker-compose -f docker-compose.multimodal.yml down"
echo ""
echo "To remove volumes:"
echo "  docker-compose -f docker-compose.multimodal.yml down -v"
echo ""

echo "=========================================="
echo "Docker Deployment Setup Complete!"
echo "=========================================="
