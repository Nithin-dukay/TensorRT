# Changelog

All notable changes to the TensorRT Multi-Modal Model Deployment Tool will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-11-12

### Added
- Initial release of TensorRT Multi-Modal Model Deployment Tool
- One-click containerized workflow for ONNX → TensorRT → Triton Server pipeline
- CLI tool (`trt-multimodal-deploy`) with comprehensive options
- Pre-configured templates for popular multi-modal models:
  - FLUX (black-forest-labs/FLUX.1-dev)
  - Qwen-VL (Qwen/Qwen2-VL-7B-Instruct)
  - LLaVA (liuhaotian/llava-v1.6-vicuna-7b)
  - Whisper (openai/whisper-large-v3)
  - Wan2.2 multi-modal models
- Automated model conversion pipeline:
  - HuggingFace model download
  - ONNX export with operator compatibility checks
  - TensorRT engine building with dynamic shape profiles
  - Triton Server model repository setup
- Docker support:
  - Multi-stage Dockerfile with TensorRT 10.13.3.9 and Triton Server 24.11
  - Docker Compose configuration for easy deployment
  - Support for CUDA 12.9 and 13.0
- Quantization support:
  - FP16 precision mode
  - INT8 quantization with calibration
- Configuration management:
  - YAML-based configuration system
  - Auto-detection of dynamic shape profiles
  - Custom configuration support
- Triton Server integration:
  - Automatic config.pbtxt generation
  - Dynamic batching configuration
  - CUDA graph optimization
  - Multi-instance support
- Comprehensive documentation:
  - README with quick start guide
  - Troubleshooting guide
  - Example client code
  - Custom configuration examples
- Validation and testing utilities:
  - Environment validation
  - Model validation
  - Deployment validation
- Built-in error handling and logging

### Features
- **One-Click Deployment**: Single command to convert and deploy models
- **Multi-Modal Support**: Pre-configured for vision, language, speech, and multi-modal models
- **Production-Ready**: Optimized for H100/H200, RTX 5090, B200, B300, and other NVIDIA GPUs
- **Docker-First**: Fully containerized with all dependencies included
- **Flexible Configuration**: Support for custom models and configurations
- **Performance Optimization**: FP16/INT8 quantization, dynamic batching, CUDA graphs

### Documentation
- Comprehensive README with examples
- Troubleshooting guide covering common issues
- Example client code for Triton inference
- Configuration templates for popular models

### Supported Platforms
- Linux x86_64 (Ubuntu 22.04, Rocky Linux 8/9)
- CUDA 12.9 and 13.0
- TensorRT 10.13.3.9
- Triton Inference Server 24.11
- Python 3.8+

### Known Limitations
- Model-specific ONNX export requires custom implementation
- INT8 calibration data must be provided by user
- Some ONNX operators may require manual handling (OneHot, IsNan, etc.)
- Multi-GPU deployment requires manual configuration

### Addresses
- GitHub Issue #4640: One-Click Containerized Workflow for Multi-Modal Model Deployment

---

## Future Releases

### Planned for 1.1.0
- Automatic calibration data generation for INT8
- Multi-GPU deployment support
- Model ensemble pipelines
- Performance benchmarking tools
- Additional model templates (Stable Diffusion, CLIP, etc.)

### Planned for 1.2.0
- Web UI for deployment management
- Model versioning and A/B testing
- Automatic model optimization recommendations
- Integration with MLOps platforms

---

For more information, see the [README](README.md) and [TROUBLESHOOTING](docs/TROUBLESHOOTING.md) guides.
