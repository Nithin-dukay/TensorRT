# Integration Guide for TensorRT Repository

This document describes how the Multi-Modal Deployment Tool integrates with the TensorRT OSS repository.

## Overview

The `tools/multimodal-deploy` directory contains a complete, production-ready solution for deploying multi-modal models using the ONNX→TensorRT→Triton Server pipeline. This addresses GitHub Issue #4640.

## Repository Structure

```
TensorRT/
├── tools/
│   └── multimodal-deploy/          # NEW: Multi-modal deployment tool
│       ├── multimodal_deploy/      # Python package
│       │   ├── __init__.py
│       │   ├── cli.py              # Main CLI interface
│       │   ├── model_converter.py  # ONNX/TRT conversion
│       │   ├── model_downloader.py # HuggingFace integration
│       │   ├── triton_config.py    # Triton config generation
│       │   └── utils.py            # Utilities
│       ├── configs/                # Model configurations
│       │   ├── flux.yaml
│       │   ├── qwen.yaml
│       │   ├── llava.yaml
│       │   └── whisper.yaml
│       ├── examples/               # Usage examples
│       │   ├── deploy_flux.sh
│       │   └── test_triton_client.py
│       ├── Dockerfile.multimodal   # Docker image
│       ├── docker-compose.yml      # Orchestration
│       ├── setup.py                # Package setup
│       ├── requirements.txt        # Dependencies
│       ├── README.md               # Main documentation
│       ├── QUICKSTART.md           # Quick start guide
│       ├── TROUBLESHOOTING.md      # Troubleshooting guide
│       └── INTEGRATION.md          # This file
```

## Key Features

### 1. One-Click Deployment
- Single command to deploy models: `trt-multimodal-deploy --model flux --enable-triton`
- Automated pipeline: Download → ONNX → TensorRT → Triton
- Docker Compose for containerized deployment

### 2. Multi-Modal Support
- **Diffusion Models**: FLUX, Stable Diffusion
- **Language Models**: Qwen, GPT-style models
- **Vision-Language**: LLaVA, Qwen-VL
- **Speech**: Whisper ASR
- **Extensible**: Easy to add new models

### 3. Production-Ready
- Triton Inference Server integration
- Dynamic shape support
- FP16/INT8 quantization
- Health checks and validation
- Comprehensive error handling

### 4. Developer-Friendly
- Python API and CLI
- Configuration-based workflow
- Extensive documentation
- Example scripts and clients

## Integration Points

### With Existing TensorRT Tools

1. **Polygraphy**: Can be used alongside for advanced debugging
   ```bash
   polygraphy inspect model model.onnx
   ```

2. **trtexec**: Used internally for engine building
   ```python
   # In model_converter.py
   cmd = ['trtexec', '--onnx=model.onnx', '--saveEngine=model.engine']
   ```

3. **ONNX Parser**: Leverages TensorRT's ONNX parser
   - Automatic operator compatibility checking
   - Opset version management

### With TensorRT Build System

The tool is designed to work with the existing TensorRT installation:

```python
# Uses system TensorRT
import tensorrt as trt

# Or uses TensorRT from container
FROM nvcr.io/nvidia/tensorrt:24.12-py3
```

### With Docker Infrastructure

Extends existing Docker setup:
- Based on `nvidia/tensorrt` base images
- Compatible with existing `docker/` directory structure
- Uses same CUDA/TensorRT versions

## Usage Patterns

### Pattern 1: Research & Development

```bash
# Quick experimentation
trt-multimodal-deploy \
  --model my-model \
  --config my-config.yaml \
  --output-dir ./experiments/run1
```

### Pattern 2: Production Deployment

```bash
# Docker Compose for production
docker-compose --profile all up -d

# Monitor
docker-compose logs -f triton
```

### Pattern 3: CI/CD Integration

```yaml
# .github/workflows/deploy.yml
- name: Deploy Model
  run: |
    trt-multimodal-deploy \
      --model ${{ matrix.model }} \
      --config configs/${{ matrix.model }}.yaml \
      --enable-triton \
      --validate
```

### Pattern 4: Custom Models

```python
# Python API
from multimodal_deploy import ModelDeployer

deployer = ModelDeployer(
    model_name="custom",
    config=custom_config,
    output_dir="./output"
)
deployer.deploy(enable_triton=True)
```

## Configuration System

### Hierarchical Configuration

1. **Base Config** (YAML file)
   ```yaml
   model:
     name: "flux"
     type: "diffusion"
   ```

2. **CLI Overrides**
   ```bash
   --precision fp16  # Overrides config
   ```

3. **Environment Variables**
   ```bash
   MODEL_NAME=flux docker-compose up
   ```

### Configuration Schema

```yaml
model:
  name: string              # Model identifier
  type: string              # Model type (diffusion, language, etc.)
  framework: string         # pytorch, tensorflow
  huggingface_id: string    # HF model ID (optional)
  input_names: [string]     # Input tensor names
  output_names: [string]    # Output tensor names

conversion:
  opset_version: int        # ONNX opset version
  dynamic_axes: dict        # Dynamic shape configuration

tensorrt:
  precision: string         # fp32, fp16, int8
  max_workspace_size: int   # Bytes
  profiles: [dict]          # Optimization profiles

triton:
  max_batch_size: int       # Maximum batch size
  inputs: [dict]            # Input specifications
  outputs: [dict]           # Output specifications
  instance_group: [dict]    # Instance configuration
  dynamic_batching: dict    # Batching configuration
  optimization: dict        # Optimization settings
```

## Extension Points

### Adding New Models

1. **Create Configuration**
   ```yaml
   # configs/my_model.yaml
   model:
     name: "my_model"
     type: "custom"
     # ... configuration
   ```

2. **Deploy**
   ```bash
   trt-multimodal-deploy --config configs/my_model.yaml --enable-triton
   ```

### Custom Export Logic

```python
# Extend ModelConverter
class CustomConverter(ModelConverter):
    def _export_custom_to_onnx(self, output_path):
        # Custom export logic
        pass
```

### Custom Triton Configuration

```python
# Extend TritonConfigGenerator
class CustomTritonConfig(TritonConfigGenerator):
    def _build_config_content(self, **kwargs):
        # Custom config generation
        pass
```

## Testing

### Unit Tests

```bash
cd tools/multimodal-deploy
pytest tests/
```

### Integration Tests

```bash
# Test full pipeline
./examples/deploy_flux.sh

# Test Triton client
python examples/test_triton_client.py --model flux --test-inference
```

### Docker Tests

```bash
# Test Docker build
docker build -f Dockerfile.multimodal -t trt-multimodal:test .

# Test Docker Compose
docker-compose --profile all up --abort-on-container-exit
```

## Performance Benchmarking

### Using trtexec

```bash
trtexec \
  --loadEngine=models/tensorrt/flux.engine \
  --iterations=100 \
  --avgRuns=10
```

### Using Triton perf_analyzer

```bash
perf_analyzer \
  -m flux \
  -u localhost:8001 \
  --concurrency-range 1:4 \
  --measurement-interval 5000
```

## Maintenance

### Updating Dependencies

```bash
# Update requirements.txt
pip install --upgrade tensorrt tritonclient onnx

# Rebuild Docker image
docker-compose build --no-cache
```

### Version Compatibility

| Component | Version | Notes |
|-----------|---------|-------|
| TensorRT | 10.13.3.9+ | Current release |
| CUDA | 12.x, 13.x | As per TensorRT |
| Triton | 2.30.0+ | Latest stable |
| Python | 3.8-3.11 | Tested versions |
| ONNX | 1.12.0+ | Opset 13-17 |

## Documentation

### For Users
- **README.md**: Comprehensive user guide
- **QUICKSTART.md**: 5-minute getting started
- **TROUBLESHOOTING.md**: Common issues and solutions

### For Developers
- **INTEGRATION.md**: This file
- **Code Comments**: Inline documentation
- **Examples**: Working code samples

## Contributing

### Adding Features

1. Follow TensorRT [CONTRIBUTING.md](../../CONTRIBUTING.md)
2. Add tests for new features
3. Update documentation
4. Submit PR with clear description

### Code Style

- Follow [CODING-GUIDELINES.md](../../CODING-GUIDELINES.md)
- Use type hints
- Add docstrings
- Format with black/flake8

## Roadmap

### Current (v1.0)
- ✅ ONNX export automation
- ✅ TensorRT engine building
- ✅ Triton Server integration
- ✅ Docker deployment
- ✅ Popular model configs

### Future (v1.1+)
- [ ] Automatic quantization calibration
- [ ] Model ensemble support
- [ ] Multi-GPU deployment
- [ ] Kubernetes deployment
- [ ] Web UI for monitoring
- [ ] More model templates

## Support

### Internal Support
- TensorRT team: tensorrt@nvidia.com
- Documentation: docs.nvidia.com/deeplearning/tensorrt/

### Community Support
- GitHub Issues: github.com/NVIDIA/TensorRT/issues
- Forums: forums.developer.nvidia.com/c/ai/tensorrt/
- Discord: (if available)

## License

Apache 2.0 - Same as TensorRT OSS

## Acknowledgments

This tool builds upon:
- TensorRT and its ecosystem
- Triton Inference Server
- ONNX and ONNX Runtime
- HuggingFace Hub
- Community feedback and contributions

---

**Note**: This tool is part of TensorRT OSS and follows the same development practices, coding standards, and release cycle as the main repository.
