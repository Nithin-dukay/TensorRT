#!/bin/bash
#
# Build Docker image for TensorRT Multi-Modal Deployment
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=========================================="
echo "Building TensorRT Multi-Modal Container"
echo "=========================================="
echo ""

# Parse arguments
CUDA_VERSION="${CUDA_VERSION:-12.9.0}"
TRITON_VERSION="${TRITON_VERSION:-24.11}"
IMAGE_TAG="${IMAGE_TAG:-trt-multimodal:latest}"

echo "Configuration:"
echo "  CUDA Version: $CUDA_VERSION"
echo "  Triton Version: $TRITON_VERSION"
echo "  Image Tag: $IMAGE_TAG"
echo ""

# Build image
docker build \
  --build-arg CUDA_VERSION="$CUDA_VERSION" \
  --build-arg TRITON_VERSION="$TRITON_VERSION" \
  -t "$IMAGE_TAG" \
  -f Dockerfile \
  .

echo ""
echo "=========================================="
echo "Build Complete!"
echo "=========================================="
echo ""
echo "Image: $IMAGE_TAG"
echo ""
echo "To run the container:"
echo "  docker run --gpus all -it $IMAGE_TAG"
echo ""
echo "Or use Docker Compose:"
echo "  docker-compose run trt-multimodal"
echo ""
