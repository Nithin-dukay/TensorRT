#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Multi-Modal Model Builder Image for ONNX→TensorRT conversion
ARG CUDA_VERSION=12.3.1

FROM nvidia/cuda:${CUDA_VERSION}-cudnn8-devel-ubuntu22.04

LABEL maintainer="NVIDIA CORPORATION"
LABEL description="TensorRT Multi-Modal Model Builder"

ENV TRT_VERSION=10.13.3.9
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    wget \
    git \
    curl \
    vim \
    build-essential \
    cmake \
    pkg-config \
    python3 \
    python3-pip \
    python3-dev \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python
RUN cd /usr/local/bin && \
    ln -sf /usr/bin/python3 python && \
    ln -sf /usr/bin/pip3 pip

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Install TensorRT
RUN wget -q https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-${TRT_VERSION}.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    tar -xzf TensorRT-${TRT_VERSION}.Linux.x86_64-gnu.cuda-12.9.tar.gz && \
    cp -a TensorRT-${TRT_VERSION}/lib/*.so* /usr/lib/x86_64-linux-gnu/ && \
    pip3 install TensorRT-${TRT_VERSION}/python/tensorrt-${TRT_VERSION}-cp310-none-linux_x86_64.whl && \
    rm -rf TensorRT-${TRT_VERSION}*

# Install Python packages for model conversion
RUN pip3 install --no-cache-dir \
    onnx>=1.14.0 \
    onnxruntime-gpu>=1.16.0 \
    onnx-graphsurgeon \
    torch>=2.0.0 \
    torchvision>=0.15.0 \
    transformers>=4.35.0 \
    huggingface-hub>=0.19.0 \
    diffusers>=0.24.0 \
    accelerate>=0.25.0 \
    safetensors>=0.4.0 \
    optimum>=1.14.0 \
    pyyaml>=6.0 \
    numpy>=1.24.0 \
    pillow>=10.0.0 \
    tqdm>=4.65.0 \
    colorama>=0.4.6 \
    requests>=2.31.0 \
    pycuda>=2021.1 \
    scipy>=1.10.0 \
    scikit-learn>=1.3.0

# Install Polygraphy for advanced TensorRT workflows
COPY tools/Polygraphy /opt/Polygraphy
WORKDIR /opt/Polygraphy
RUN pip3 install --no-cache-dir -e .

# Copy multimodal-deploy tool
COPY tools/multimodal-deploy /opt/multimodal-deploy
WORKDIR /opt/multimodal-deploy
RUN pip3 install --no-cache-dir -e .

# Create working directories
RUN mkdir -p /workspace /models /onnx /engines /triton_repo

# Set environment variables
ENV PATH="/opt/multimodal-deploy:/opt/Polygraphy/bin:${PATH}"
ENV PYTHONPATH="/opt/multimodal-deploy:/opt/Polygraphy:${PYTHONPATH}"
ENV LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
ENV TRT_LIBPATH="/usr/lib/x86_64-linux-gnu"

# Set working directory
WORKDIR /workspace

# Default command
CMD ["/bin/bash"]
