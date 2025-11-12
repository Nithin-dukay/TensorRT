# Changelog

All notable changes to the TensorRT Multi-Modal Deployment Tool will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-11-12

### Added
- Initial release of TensorRT Multi-Modal Deployment Tool
- One-click containerized workflow for ONNX→TensorRT→Triton Server pipeline
- Support for multi-modal models (FLUX, Qwen-VL, LLaVA, Whisper)
- Automated model download from HuggingFace
- Model-specific ONNX converters
- Automatic TensorRT engine optimization
- Triton Inference Server configuration generator
- Docker and Docker Compose support
- FP16 and INT8 quantization support
- Dynamic shape profile handling
- Comprehensive documentation and troubleshooting guide
- Example configuration files for popular models
- Model profiles for FLUX, Qwen-VL, LLaVA, Whisper, and generic models

### Features
- **CLI Tool**: `trt-multimodal-deploy` command-line interface
- **Model Profiles**: Pre-configured templates for popular architectures
- **Converters**: Specialized ONNX export handlers for different model types
- **Triton Integration**: Automatic config.pbtxt generation
- **Validation**: Built-in deployment validation and testing
- **Docker Support**: Production-ready containerization
- **Troubleshooting**: Comprehensive error detection and solutions

### Documentation
- README.md with quick start guide
- TROUBLESHOOTING.md with common issues and solutions
- Example configurations for Whisper, FLUX, and Qwen-VL
- Model profile documentation

### Infrastructure
- Dockerfile for deployment environment
- docker-compose.yml for one-click deployment
- Quick start script for easy setup
- Python package setup with setuptools

### Supported Models
- Audio: Whisper (all variants)
- Vision-Language: LLaVA, Qwen-VL, CLIP, BLIP-2
- Diffusion: FLUX.1-dev, Stable Diffusion
- Language: BERT, GPT-2, T5

### Known Limitations
- INT8 calibration requires manual setup
- Some complex model architectures may need custom converters
- Multi-GPU deployment requires manual configuration

## [Unreleased]

### Planned Features
- Automatic INT8 calibration
- Support for more model architectures (Gemma, Mistral)
- Multi-GPU deployment automation
- Kubernetes deployment templates
- Performance profiling dashboard
- Model compression techniques
- Cloud deployment integrations (AWS, Azure, GCP)

---

For more information, see [README.md](README.md)
