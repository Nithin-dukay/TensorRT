# TensorRT Examples

This directory contains example code and solutions for common TensorRT use cases.

## Available Examples

### TTS Dynamic Shapes (Issue #4230)

**Location**: [`tts_dynamic_shapes/`](tts_dynamic_shapes/)

**Problem**: Output shape always returns `(1,)` instead of actual dynamic shape when using TTS models with HiFi-GAN vocoder.

**Solution**: Complete fix with optimized implementation for production use.

**Quick Start**:
```bash
cd tts_dynamic_shapes
python inference_fixed.py
```

**Documentation**:
- [INDEX.md](tts_dynamic_shapes/INDEX.md) - Start here for navigation
- [QUICK_START.md](tts_dynamic_shapes/QUICK_START.md) - 2-minute quick reference
- [README.md](tts_dynamic_shapes/README.md) - Complete documentation

**Status**: ✅ Production Ready

---

## Contributing

For more examples or to contribute, please see the main [TensorRT repository](https://github.com/NVIDIA/TensorRT).
