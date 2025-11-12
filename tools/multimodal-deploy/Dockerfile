#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# TensorRT Multi-Modal Deployment Container
# Includes TensorRT, Triton Server, and deployment tools
#

ARG CUDA_VERSION=12.9.0
ARG TENSORRT_VERSION=10.13.3.9
ARG TRITON_VERSION=24.07

# Stage 1: Build environment with TensorRT
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS builder

LABEL maintainer="NVIDIA CORPORATION"
LABEL description="TensorRT Multi-Modal Model Deployment Tool"

ENV DEBIAN_FRONTEND=noninteractive
ENV TRT_VERSION=10.13.3.9

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    wget \
    git \
    build-essential \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python
RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# Install TensorRT
RUN wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    tar -xzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/ && \
    cp -a TensorRT-10.13.3.9/bin/* /usr/local/bin/ && \
    pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp310-none-linux_x86_64.whl && \
    rm -rf TensorRT-10.13.3.9*

# Stage 2: Runtime environment
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    wget \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links
RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# Copy TensorRT from builder
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvinfer* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvonnxparser* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvparsers* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/local/bin/trtexec /usr/local/bin/
COPY --from=builder /usr/local/lib/python3.10/dist-packages/tensorrt* /usr/local/lib/python3.10/dist-packages/

# Set up working directory
WORKDIR /workspace

# Copy deployment tool
COPY . /workspace/multimodal-deploy/

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /workspace/multimodal-deploy/requirements.txt

# Set environment variables
ENV PATH="/workspace/multimodal-deploy:${PATH}"
ENV PYTHONPATH="/workspace/multimodal-deploy/src:${PYTHONPATH}"
ENV LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

# Make CLI tool executable
RUN chmod +x /workspace/multimodal-deploy/trt_multimodal_deploy.py && \
    ln -s /workspace/multimodal-deploy/trt_multimodal_deploy.py /usr/local/bin/trt-multimodal-deploy

# Create output directory
RUN mkdir -p /workspace/output

# Set default command
ENTRYPOINT ["python", "/workspace/multimodal-deploy/trt_multimodal_deploy.py"]
CMD ["--help"]
