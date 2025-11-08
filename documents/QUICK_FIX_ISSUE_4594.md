# Quick Fix for Issue #4594: Memory Allocation Failures

## Problem
```
Error: Could not find any implementation for node {ForeignNode[/model/Unsqueeze + ...]}
Error: region allocation failed
```

## Root Cause
**Memory exhaustion during engine building**, not a missing operator. The "Could not find implementation" error is a secondary symptom.

## Quick Solutions (Try in Order)

### 1. Reduce Optimization Level ⚡ (Fastest Fix)
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --builderOptimizationLevel=0
```

### 2. Limit Workspace Memory 💾
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1
```

### 3. Use FP16 Precision 🎯 (Recommended)
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --fp16 \
        --memPoolSize=workspace:8G \
        --builderOptimizationLevel=1
```

### 4. Limit Tactics Evaluation ⏱️
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --fp16 \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1 \
        --maxTactics=20
```

## Recommended Command for RTX 3090 (24GB)

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --fp16 \
        --memPoolSize=workspace:8G \
        --builderOptimizationLevel=1 \
        --maxTactics=20 \
        --timingCacheFile=llava.cache
```

## Using the Helper Scripts

### Check GPU Memory & Get Recommendations
```bash
python scripts/check_gpu_memory.py --onnx model.onnx
```

### Automated Build with Optimal Settings
```bash
./scripts/build_large_model_engine.sh model.onnx --gpu-memory 24
```

## Key Parameters Explained

| Parameter | What It Does | When to Use |
|-----------|--------------|-------------|
| `--builderOptimizationLevel=0` | Minimal optimization, fastest build, least memory | Out of memory errors |
| `--memPoolSize=workspace:4G` | Limits GPU memory for tactics | Memory allocation failures |
| `--fp16` | Half precision (50% memory reduction) | Always recommended |
| `--maxTactics=20` | Limits tactic evaluation | Slow builds or OOM |
| `--timingCacheFile=cache.bin` | Reuses timing data | Repeated builds |

## Troubleshooting Checklist

- [ ] Check available GPU memory: `nvidia-smi`
- [ ] Close other GPU applications
- [ ] Try optimization level 0 or 1
- [ ] Limit workspace to 4-8GB
- [ ] Use FP16 precision
- [ ] Limit max tactics to 10-20
- [ ] Monitor memory during build: `watch -n 1 nvidia-smi`

## Still Having Issues?

See detailed guide: `documents/troubleshooting_memory_issues.md`

## Memory Requirements by GPU

| GPU Model | VRAM | Max Model Size | Recommended Workspace |
|-----------|------|----------------|----------------------|
| RTX 3060 | 12GB | ~2GB | 3-4GB |
| RTX 3080 | 10GB | ~2GB | 3-4GB |
| RTX 3090 | 24GB | ~7GB | 6-8GB |
| RTX 4090 | 24GB | ~7GB | 6-8GB |
| A100 | 40GB | ~13GB | 12-16GB |
| A100 | 80GB | ~26GB | 24-32GB |

*Model sizes are approximate for FP16 precision with optimization level 1*
