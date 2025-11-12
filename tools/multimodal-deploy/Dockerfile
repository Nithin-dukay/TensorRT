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

# Multi-stage Dockerfile for TensorRT Multi-Modal Model Deployment
# Includes TensorRT, Triton Server, and deployment tools

ARG CUDA_VERSION=12.9.0
ARG TRITON_VERSION=24.11

# Stage 1: TensorRT Base with conversion tools
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS tensorrt-base

LABEL maintainer="NVIDIA CORPORATION"
LABEL description="TensorRT Multi-Modal Model Deployment Environment"

ENV TRT_VERSION=10.13.3.9
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    wget \
    git \
    pkg-config \
    libssl-dev \
    pbzip2 \
    pv \
    bzip2 \
    unzip \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python 3.10
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    && cd /usr/local/bin \
    && ln -sf /usr/bin/python3.10 python \
    && ln -sf /usr/bin/python3.10 python3 \
    && ln -sf /usr/bin/pip3 pip \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install TensorRT
RUN if [ "${CUDA_VERSION:0:2}" = "13" ]; then \
    wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz \
    && tar -xf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz \
    && cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/ \
    && cp -a TensorRT-10.13.3.9/bin/* /usr/local/bin/ \
    && pip install --no-cache-dir TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp310-none-linux_x86_64.whl \
    && rm -rf TensorRT-10.13.3.9* ;\
    else \
    wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz \
    && tar -xf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz \
    && cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/ \
    && cp -a TensorRT-10.13.3.9/bin/* /usr/local/bin/ \
    && pip install --no-cache-dir TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp310-none-linux_x86_64.whl \
    && rm -rf TensorRT-10.13.3.9* ;\
    fi

# Install Python packages for model conversion
RUN pip install --no-cache-dir \
    numpy \
    onnx>=1.15.0 \
    onnxruntime-gpu \
    torch \
    transformers \
    huggingface_hub \
    pyyaml \
    pillow \
    scipy \
    protobuf

# Stage 2: Add Triton Server
FROM nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3 AS triton-server

# Copy TensorRT from previous stage
COPY --from=tensorrt-base /usr/lib/x86_64-linux-gnu/libnvinfer* /usr/lib/x86_64-linux-gnu/
COPY --from=tensorrt-base /usr/lib/x86_64-linux-gnu/libnvonnxparser* /usr/lib/x86_64-linux-gnu/
COPY --from=tensorrt-base /usr/local/bin/trtexec /usr/local/bin/

# Install additional Python packages
RUN pip install --no-cache-dir \
    huggingface_hub \
    pyyaml \
    transformers

# Stage 3: Final deployment image
FROM triton-server AS final

LABEL maintainer="NVIDIA CORPORATION"
LABEL description="TensorRT Multi-Modal Model Deployment with Triton Server"

# Set environment variables
ENV TRT_LIBPATH=/usr/lib/x86_64-linux-gnu
ENV LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${TRT_LIBPATH}"
ENV PATH="${PATH}:/opt/tritonserver/bin"
ENV TRITON_MODEL_REPO=/models

# Create directories
RUN mkdir -p /workspace /models /configs

# Copy deployment tool
COPY . /workspace/trt-multimodal-deploy/
WORKDIR /workspace/trt-multimodal-deploy

# Install the deployment tool
RUN pip install --no-cache-dir -e .

# Add tool to PATH
ENV PATH="${PATH}:/workspace/trt-multimodal-deploy/bin"

# Create entrypoint script
RUN echo '#!/bin/bash\n\
set -e\n\
\n\
if [ "$1" = "triton" ]; then\n\
    echo "Starting Triton Inference Server..."\n\
    exec tritonserver --model-repository=${TRITON_MODEL_REPO} \\\n\
        --http-port=8000 \\\n\
        --grpc-port=8001 \\\n\
        --metrics-port=8002 \\\n\
        --log-verbose=1\n\
elif [ "$1" = "convert" ]; then\n\
    echo "Running model conversion..."\n\
    shift\n\
    exec trt-multimodal-deploy "$@"\n\
elif [ "$1" = "auto-deploy" ]; then\n\
    echo "Running auto-deployment..."\n\
    shift\n\
    trt-multimodal-deploy "$@" --enable-triton --triton-model-repo=${TRITON_MODEL_REPO}\n\
    echo "Starting Triton Server..."\n\
    exec tritonserver --model-repository=${TRITON_MODEL_REPO} \\\n\
        --http-port=8000 \\\n\
        --grpc-port=8001 \\\n\
        --metrics-port=8002 \\\n\
        --log-verbose=1\n\
else\n\
    exec "$@"\n\
fi\n\
' > /entrypoint.sh && chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["triton"]

# Expose Triton ports
EXPOSE 8000 8001 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/v2/health/ready || exit 1
