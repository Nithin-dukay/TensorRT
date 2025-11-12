#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Dockerfile for TensorRT Multi-Modal Model Deployment
# Includes TensorRT, Triton Server, and all dependencies for one-click deployment
#

ARG CUDA_VERSION=12.9.0
ARG TENSORRT_VERSION=10.13.3.9
ARG TRITON_VERSION=24.07

# Stage 1: TensorRT Base with deployment tools
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS builder

LABEL maintainer="NVIDIA CORPORATION"
LABEL description="TensorRT Multi-Modal Model Deployment Environment"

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
RUN cd /usr/local/bin && \
    ln -sf /usr/bin/python3 python && \
    ln -sf /usr/bin/pip3 pip

# Install TensorRT
RUN if [ "${CUDA_VERSION:0:2}" = "12" ]; then \
    wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    tar -xf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/ && \
    cp -a TensorRT-10.13.3.9/bin/* /usr/local/bin/ && \
    pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp310-none-linux_x86_64.whl && \
    rm -rf TensorRT-10.13.3.9* ;\
    fi

# Upgrade pip and install Python dependencies
RUN pip install --upgrade pip setuptools wheel

# Copy requirements and install
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Install additional tools
RUN pip install --no-cache-dir \
    onnx-simplifier \
    netron \
    jupyter \
    ipython

# Stage 2: Final deployment image
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy TensorRT libraries and Python packages from builder
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvinfer* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvonnxparser* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvparsers* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/local/bin/trtexec /usr/local/bin/
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages

# Set up working directory
WORKDIR /workspace

# Copy deployment tool
COPY . /workspace/multimodal-deploy/

# Make CLI executable
RUN chmod +x /workspace/multimodal-deploy/trt_multimodal_deploy.py && \
    ln -s /workspace/multimodal-deploy/trt_multimodal_deploy.py /usr/local/bin/trt-multimodal-deploy

# Set environment variables
ENV PATH="/workspace/multimodal-deploy:${PATH}"
ENV PYTHONPATH="/workspace/multimodal-deploy:${PYTHONPATH}"
ENV LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

# Create directories for models and outputs
RUN mkdir -p /workspace/models /workspace/outputs /workspace/triton_model_repository

# Expose Triton ports (if running Triton in same container)
EXPOSE 8000 8001 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import tensorrt; print('TensorRT OK')" || exit 1

# Default command
CMD ["/bin/bash"]
