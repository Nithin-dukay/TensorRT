# Changelog

All notable changes to the TensorRT Multi-Modal Deployment Tool will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-11-12

### Added

#### Core Features
- **One-Click Deployment CLI**: Complete command-line interface for automated model deployment
- **ONNX Conversion Module**: Automatic model export with operator compatibility checks
- **TensorRT Engine Builder**: Optimized engine building with FP16/INT8 support
- **Triton Server Integration**: Automated deployment to Triton Inference Server
- **Configuration System**: YAML-based configuration with pre-built templates

#### Model Support
- Vision-Language Models: FLUX, Qwen-VL, LLaVA, CLIP
- Audio Models: Whisper (all variants)
- Diffusion Models: FLUX.1, Stable Diffusion
- Generic PyTorch model support

#### Optimization Features
- FP16 precision mode for faster inference
- INT8 quantization support (with calibration)
- Dynamic shape profile auto-detection
- Configurable workspace size management
- Batch size optimization

#### Docker Infrastructure
- Multi-stage Dockerfile with TensorRT and Triton Server
- Docker Compose orchestration for easy deployment
- GPU support with NVIDIA Container Toolkit
- Pre-configured volume mounts and port mappings

#### Configuration Templates
- `configs/flux.yaml` - FLUX.1-dev diffusion model
- `configs/qwen_vl.yaml` - Qwen2-VL vision-language model
- `configs/whisper.yaml` - Whisper speech-to-text model
- `configs/llava.yaml` - LLaVA vision-language model

#### Example Scripts
- `examples/deploy_whisper.sh` - Whisper deployment example
- `examples/deploy_flux.sh` - FLUX deployment example
- `scripts/build_docker.sh` - Docker build automation

#### Documentation
- Comprehensive README with usage examples
- Quick Start Guide for new users
- Implementation Summary with architecture details
- Troubleshooting guide
- API reference

#### Utilities
- Environment validation
- GPU memory checking
- Logging and debugging tools
- Model information extraction
- Automatic test client generation

### Features by Component

#### CLI (`cli.py`)
- Model source specification (HuggingFace or local)
- Pipeline stage control (ONNX, TensorRT, Triton, or all)
- TensorRT optimization flags
- Triton Server configuration
- Validation and testing options
- Comprehensive logging and debugging

#### ONNX Converter (`onnx_converter.py`)
- Automatic model type detection
- Transformers model export
- Diffusers model export
- Operator compatibility checking
- Dynamic axes configuration
- ONNX model validation
- Metadata generation

#### TensorRT Builder (`trt_builder.py`)
- ONNX parsing and validation
- Dynamic shape profile configuration
- Precision mode selection (FP32/FP16/INT8)
- Workspace size management
- Engine serialization
- Build information tracking

#### Triton Deployer (`triton_deployer.py`)
- Model repository creation
- config.pbtxt generation
- Multi-input/multi-output support
- Dynamic batching configuration
- Deployment script generation
- Test client generation
- Documentation generation

#### Configuration Manager (`config_manager.py`)
- YAML configuration loading
- Default configuration management
- Configuration merging
- Validation

#### Utilities (`utils.py`)
- Logging setup
- Environment validation
- GPU memory checking
- File size formatting
- Model information extraction

### Supported Hardware
- NVIDIA H100/H200
- NVIDIA RTX 5090
- NVIDIA B200/B300
- Any NVIDIA GPU with compute capability >= 7.0

### Supported Software
- TensorRT 10.13.3+
- CUDA 12.9, 13.0
- Triton Inference Server 24.11+
- Python 3.8 - 3.11

### Installation Methods
- Docker (recommended)
- Docker Compose
- Native pip installation
- Development installation

### Command-Line Interface
```bash
trt-multimodal-deploy [OPTIONS]

Options:
  --model TEXT              HuggingFace model ID or local path
  --revision TEXT           Model revision/commit hash
  --onnx-path TEXT         Path to existing ONNX model
  --config TEXT            Path to YAML configuration
  --output-dir TEXT        Output directory
  --stage [onnx|trt|triton|all]  Pipeline stage
  --auto-profiles          Auto-detect dynamic shapes
  --fp16                   Enable FP16 precision
  --int8                   Enable INT8 precision
  --enable-triton          Enable Triton deployment
  --verbose, -v            Verbose logging
  --debug                  Debug mode
  --help                   Show help message
```

### Known Limitations
- INT8 calibration requires manual calibration data
- Some ONNX operators may require workarounds
- Large models require significant GPU memory
- Manual export needed for unsupported model types

### Future Enhancements
- Automatic INT8 calibration
- Multi-GPU deployment support
- Cloud deployment templates (AWS, Azure, GCP)
- Performance benchmarking tools
- Web UI for deployment management
- Additional model architecture support

## [Unreleased]

### Planned Features
- Automatic calibration data generation for INT8
- Multi-GPU model parallelism
- Kubernetes deployment manifests
- Performance profiling and optimization
- Model versioning and A/B testing
- Monitoring and metrics dashboard

---

## Issue Reference

This release addresses [GitHub Issue #4640](https://github.com/NVIDIA/TensorRT/issues/4640):
"One-Click Containerized Workflow for Multi-Modal Model Deployment (ONNX→TRT + Triton Server)"

### Problem Statement
Production deployment of multi-modal models required many manual steps, causing friction, errors, and slow iteration. Users needed a streamlined, containerized ecosystem for the ONNX → TensorRT → Triton Server pipeline.

### Solution Delivered
A comprehensive, production-ready tool that automates the entire deployment pipeline with:
- Single-command deployment
- Built-in best practices
- Containerized environment
- Comprehensive documentation
- Pre-configured templates for popular models

### Community Impact
This tool significantly reduces the time and complexity of deploying multi-modal models, making TensorRT and Triton Server more accessible to researchers and engineers.

---

**Contributors**: NVIDIA TensorRT Team
**License**: Apache 2.0
**Repository**: https://github.com/NVIDIA/TensorRT
