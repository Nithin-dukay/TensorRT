#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
#
# Quick deployment script for TensorRT Multi-Modal Deployment Tool

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Print banner
echo -e "${CYAN}"
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  TensorRT Multi-Modal Deployment Tool                        ║"
echo "║  Quick Deployment Script                                      ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Default values
MODEL=""
FRAMEWORK="huggingface"
PRECISION="fp16"
BATCH_SIZES="1,4,8"
OUTPUT_DIR="./deployment"
USE_DOCKER=false
START_TRITON=false

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --framework)
      FRAMEWORK="$2"
      shift 2
      ;;
    --precision)
      PRECISION="$2"
      shift 2
      ;;
    --batch-sizes)
      BATCH_SIZES="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --docker)
      USE_DOCKER=true
      shift
      ;;
    --start-triton)
      START_TRITON=true
      shift
      ;;
    --help)
      echo "Usage: $0 --model MODEL_NAME [OPTIONS]"
      echo ""
      echo "Options:"
      echo "  --model MODEL_NAME          Model name or path (required)"
      echo "  --framework FRAMEWORK       Source framework (default: huggingface)"
      echo "  --precision PRECISION       Precision mode: fp32, fp16, int8 (default: fp16)"
      echo "  --batch-sizes SIZES         Batch sizes as min,opt,max (default: 1,4,8)"
      echo "  --output-dir DIR            Output directory (default: ./deployment)"
      echo "  --docker                    Use Docker for deployment"
      echo "  --start-triton              Automatically start Triton server"
      echo "  --help                      Show this help message"
      echo ""
      echo "Examples:"
      echo "  $0 --model bert-base-uncased"
      echo "  $0 --model resnet50 --framework pytorch --precision fp16"
      echo "  $0 --model bert-base-uncased --docker --start-triton"
      exit 0
      ;;
    *)
      echo -e "${RED}Unknown option: $1${NC}"
      echo "Use --help for usage information"
      exit 1
      ;;
  esac
done

# Validate required arguments
if [ -z "$MODEL" ]; then
  echo -e "${RED}Error: --model is required${NC}"
  echo "Use --help for usage information"
  exit 1
fi

# Check if running in Docker or local
if [ "$USE_DOCKER" = true ]; then
  echo -e "${YELLOW}[INFO] Using Docker deployment${NC}"
  
  # Check if Docker is installed
  if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed${NC}"
    exit 1
  fi
  
  # Build Docker image if not exists
  if ! docker image inspect trt-multimodal-deploy:latest &> /dev/null; then
    echo -e "${YELLOW}[INFO] Building Docker image...${NC}"
    docker build -f docker/Dockerfile.multimodal -t trt-multimodal-deploy:latest .
  fi
  
  # Run deployment in Docker
  echo -e "${GREEN}[INFO] Running deployment in Docker container...${NC}"
  docker run --gpus all --rm \
    -v $(pwd)/${OUTPUT_DIR}:/workspace/deployment \
    trt-multimodal-deploy:latest \
    trt-multimodal-deploy deploy \
      --model ${MODEL} \
      --framework ${FRAMEWORK} \
      --precision ${PRECISION} \
      --batch-sizes ${BATCH_SIZES} \
      --output-dir /workspace/deployment \
      --enable-triton
  
else
  echo -e "${YELLOW}[INFO] Using local deployment${NC}"
  
  # Check if tool is installed
  if ! command -v trt-multimodal-deploy &> /dev/null; then
    echo -e "${RED}Error: trt-multimodal-deploy is not installed${NC}"
    echo "Install with: pip install -e ."
    exit 1
  fi
  
  # Run deployment locally
  echo -e "${GREEN}[INFO] Running deployment...${NC}"
  trt-multimodal-deploy deploy \
    --model ${MODEL} \
    --framework ${FRAMEWORK} \
    --precision ${PRECISION} \
    --batch-sizes ${BATCH_SIZES} \
    --output-dir ${OUTPUT_DIR} \
    --enable-triton
fi

# Start Triton server if requested
if [ "$START_TRITON" = true ]; then
  echo ""
  echo -e "${GREEN}[INFO] Starting Triton Inference Server...${NC}"
  
  MODEL_REPO="${OUTPUT_DIR}/model_repository"
  
  if [ ! -d "$MODEL_REPO" ]; then
    echo -e "${RED}Error: Model repository not found at ${MODEL_REPO}${NC}"
    exit 1
  fi
  
  # Start Triton server in Docker
  docker run -d --gpus all --rm \
    --name triton-server \
    -p 8000:8000 \
    -p 8001:8001 \
    -p 8002:8002 \
    -v $(pwd)/${MODEL_REPO}:/models \
    nvcr.io/nvidia/tritonserver:24.07-py3 \
    tritonserver --model-repository=/models --log-verbose=1
  
  echo -e "${GREEN}✓ Triton server started${NC}"
  echo ""
  echo "Server endpoints:"
  echo "  HTTP:    http://localhost:8000"
  echo "  gRPC:    localhost:8001"
  echo "  Metrics: http://localhost:8002/metrics"
  echo ""
  echo "To check server status:"
  echo "  curl http://localhost:8000/v2/health/ready"
  echo ""
  echo "To stop server:"
  echo "  docker stop triton-server"
fi

echo ""
echo -e "${CYAN}╔═══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  ✓ Deployment Complete!                                       ║${NC}"
echo -e "${CYAN}╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Deployment artifacts:"
echo "  Output directory: ${OUTPUT_DIR}"
echo ""
echo "Next steps:"
if [ "$START_TRITON" = false ]; then
  echo "  1. Start Triton server:"
  echo "     docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\"
  echo "       -v $(pwd)/${OUTPUT_DIR}/model_repository:/models \\"
  echo "       nvcr.io/nvidia/tritonserver:24.07-py3 \\"
  echo "       tritonserver --model-repository=/models"
  echo ""
fi
echo "  2. Test inference:"
MODEL_NAME_CLEAN=$(echo ${MODEL} | tr '/' '_' | tr '-' '_')
echo "     trt-multimodal-deploy validate \\"
echo "       --triton-url localhost:8001 \\"
echo "       --model-name ${MODEL_NAME_CLEAN}"
echo ""
