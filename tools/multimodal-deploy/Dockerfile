#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# TensorRT Multi-Modal Deployment Container
# Includes TensorRT, Triton Server, and deployment tools
#

ARG CUDA_VERSION=12.9.0
ARG TRITON_VERSION=24.11

# Stage 1: TensorRT Build Environment
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS builder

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
    cmake \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install TensorRT
RUN wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-${TRT_VERSION}.Linux.x86_64-gnu.cuda-12.9.tar.gz \
    && tar -xf TensorRT-${TRT_VERSION}.Linux.x86_64-gnu.cuda-12.9.tar.gz \
    && cp -a TensorRT-${TRT_VERSION}/lib/*.so* /usr/lib/x86_64-linux-gnu/ \
    && cp -a TensorRT-${TRT_VERSION}/include/* /usr/include/ \
    && pip3 install TensorRT-${TRT_VERSION}/python/tensorrt-${TRT_VERSION}-cp310-none-linux_x86_64.whl \
    && rm -rf TensorRT-${TRT_VERSION}*

# Install Python dependencies
RUN pip3 install --no-cache-dir \
    torch \
    transformers \
    diffusers \
    onnx \
    onnxruntime-gpu \
    huggingface_hub \
    pyyaml \
    numpy \
    pillow \
    accelerate

# Stage 2: Triton Server with Deployment Tools
FROM nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3

ENV DEBIAN_FRONTEND=noninteractive

# Copy TensorRT from builder
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvinfer* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvonnxparser* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libnvparsers* /usr/lib/x86_64-linux-gnu/

# Install additional dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    git \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip3 install --no-cache-dir \
    tensorrt \
    torch \
    transformers \
    diffusers \
    onnx \
    onnxruntime-gpu \
    huggingface_hub \
    pyyaml \
    tritonclient[all] \
    nvidia-ml-py3

# Copy deployment tool
COPY src/trt_multimodal_deploy /opt/trt_multimodal_deploy
COPY setup.py /opt/setup.py
COPY configs /opt/configs
COPY examples /opt/examples

# Install deployment tool
WORKDIR /opt
RUN pip3 install -e .

# Create workspace
RUN mkdir -p /workspace/models /workspace/output
WORKDIR /workspace

# Set environment variables
ENV PATH="/opt:${PATH}"
ENV PYTHONPATH="/opt:${PYTHONPATH}"
ENV LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

# Expose Triton ports
EXPOSE 8000 8001 8002

# Default command
CMD ["/bin/bash"]
