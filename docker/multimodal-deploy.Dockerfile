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

# Multi-Modal Model Deployment Image with TensorRT and Triton Server
ARG TRITON_VERSION=24.01
ARG CUDA_VERSION=12.3.1

FROM nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3 AS triton-base

# Install TensorRT and dependencies
ARG TRT_VERSION=10.13.3.9
ENV TRT_VERSION=${TRT_VERSION}
ENV DEBIAN_FRONTEND=noninteractive

# Update and install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    wget \
    git \
    curl \
    vim \
    build-essential \
    python3-dev \
    python3-pip \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Install TensorRT Python bindings
RUN pip3 install --no-cache-dir \
    tensorrt>=10.0.0 \
    onnx>=1.14.0 \
    onnxruntime-gpu>=1.16.0 \
    torch>=2.0.0 \
    transformers>=4.35.0 \
    huggingface-hub>=0.19.0 \
    diffusers>=0.24.0 \
    accelerate>=0.25.0 \
    safetensors>=0.4.0 \
    pyyaml>=6.0 \
    numpy>=1.24.0 \
    pillow>=10.0.0 \
    tqdm>=4.65.0 \
    colorama>=0.4.6 \
    requests>=2.31.0 \
    pycuda>=2021.1

# Copy multimodal-deploy tool
COPY tools/multimodal-deploy /opt/multimodal-deploy
WORKDIR /opt/multimodal-deploy

# Install multimodal-deploy tool
RUN pip3 install --no-cache-dir -e .

# Create directories for models and deployment
RUN mkdir -p /models /workspace /triton_repo /engines /onnx

# Set environment variables
ENV PATH="/opt/multimodal-deploy:${PATH}"
ENV PYTHONPATH="/opt/multimodal-deploy:${PYTHONPATH}"
ENV LD_LIBRARY_PATH="/usr/local/lib/python3.10/dist-packages/tensorrt_libs:${LD_LIBRARY_PATH}"

# Expose Triton Server ports
EXPOSE 8000 8001 8002

# Set working directory
WORKDIR /workspace

# Default command
CMD ["/bin/bash"]
