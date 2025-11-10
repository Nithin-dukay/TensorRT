# Issue #4589 Solution - File Index

## Quick Navigation

### 🚀 Start Here
- **[QUICKSTART.md](QUICKSTART.md)** - Fast-track implementation (5 minutes read)
- **[README.md](README.md)** - Complete guide with troubleshooting

### 📜 Implementation Scripts
1. **[build_engine_optimized.sh](build_engine_optimized.sh)** - Rebuild TensorRT-LLM engine
   - Runtime: 30-60 minutes
   - Purpose: Optimize engine for high throughput
   - Key changes: Batch size 32→128, KV cache optimization

2. **[modify_config_optimized.sh](modify_config_optimized.sh)** - Update Triton config
   - Runtime: <1 minute
   - Purpose: Enable request batching and queuing
   - Key changes: Queue size, batching window, instance count

3. **[kserve_inference_service_optimized.yaml](kserve_inference_service_optimized.yaml)** - Kubernetes deployment
   - Runtime: 5-10 minutes
   - Purpose: Deploy optimized service
   - Key changes: Resources, environment variables, health checks

4. **[load_test.py](load_test.py)** - Performance testing
   - Runtime: 2-5 minutes per test
   - Purpose: Validate performance improvements
   - Features: Concurrent requests, metrics, reporting

### 📚 Documentation
- **[README.md](README.md)** - Comprehensive guide
  - Configuration parameters explained
  - Monitoring and metrics
  - Troubleshooting guide
  - Expected results

- **[QUICKSTART.md](QUICKSTART.md)** - Quick implementation
  - 4-step process
  - What changed summary
  - Verification checklist
  - Quick troubleshooting

- **[../ISSUE_4589_PERFORMANCE_FIX.md](../ISSUE_4589_PERFORMANCE_FIX.md)** - Technical deep-dive
  - Root cause analysis
  - Multiple solution approaches
  - Performance tuning guidelines
  - Advanced optimizations

## Implementation Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    QUICKSTART.md                            │
│              (Read this first - 5 min)                      │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              build_engine_optimized.sh                      │
│           (Run this first - 30-60 min)                      │
│   Rebuilds engine with batch_size=128, KV cache opts       │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│            modify_config_optimized.sh                       │
│              (Run this second - 1 min)                      │
│   Updates Triton config with batching settings             │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│      kserve_inference_service_optimized.yaml                │
│              (Deploy this third - 5-10 min)                 │
│   kubectl apply -f kserve_inference_service_optimized.yaml  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   load_test.py                              │
│              (Test performance - 2-5 min)                   │
│   python load_test.py --requests 100 --concurrency 32      │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Expected Result:                           │
│         20-50 RPS (vs <1 RPS before)                        │
│         20-50x performance improvement                      │
└─────────────────────────────────────────────────────────────┘
```

## File Purposes

### build_engine_optimized.sh
**What it does:**
- Rebuilds TensorRT-LLM engine with optimized parameters
- Increases max_batch_size from 32 to 128
- Configures KV cache to use 90% of free GPU memory
- Enables paged context FMHA and multiple profiles

**When to use:**
- First time implementing the fix
- After changing model or quantization
- When adjusting batch size or memory settings

**Output:**
- Optimized engine files in OUTPUT_DIR
- Config.json with new settings
- Build log for verification

### modify_config_optimized.sh
**What it does:**
- Updates all Triton model config.pbtxt files
- Sets TRITON_MAX_BATCH_SIZE=128
- Enables request queuing (512 requests)
- Configures 10ms batching window
- Sets up 2 instances for parallelism

**When to use:**
- After rebuilding the engine
- When changing batching parameters
- When adjusting instance count

**Output:**
- Updated config.pbtxt files
- Configuration summary
- Verification of paths

### kserve_inference_service_optimized.yaml
**What it does:**
- Defines optimized Kubernetes InferenceService
- Configures resource limits (48 CPU, 256Gi memory)
- Sets up NCCL for multi-GPU communication
- Adds health checks and monitoring

**When to use:**
- Deploying to Kubernetes/KServe
- Updating resource allocation
- Changing environment variables

**Output:**
- Running InferenceService pod
- Exposed HTTP/gRPC/metrics endpoints
- Prometheus metrics integration

### load_test.py
**What it does:**
- Sends concurrent requests to test throughput
- Measures latency (avg, median, P95, P99)
- Calculates RPS and tokens/second
- Generates detailed performance report

**When to use:**
- After deploying optimized service
- To verify performance improvements
- For ongoing performance monitoring
- To test different load patterns

**Output:**
- Performance metrics (RPS, latency)
- Success/failure statistics
- JSON results file
- Performance assessment

## Usage Examples

### Basic Implementation
```bash
# 1. Navigate to scripts directory
cd /vercel/sandbox/documents/issue_4589_scripts

# 2. Make scripts executable (already done)
chmod +x *.sh *.py

# 3. Run in sequence
./build_engine_optimized.sh
./modify_config_optimized.sh
kubectl apply -f kserve_inference_service_optimized.yaml

# 4. Test
python load_test.py --url http://localhost:8080 --requests 100 --concurrency 32
```

### Custom Configuration
```bash
# Edit scripts before running
vim build_engine_optimized.sh
# Change: MAX_BATCH_SIZE=64 (if OOM issues)

vim modify_config_optimized.sh
# Change: MAX_QUEUE_DELAY_MS=5000 (for lower latency)

# Then run as normal
./build_engine_optimized.sh
./modify_config_optimized.sh
```

### Testing Different Loads
```bash
# Light load
python load_test.py --requests 50 --concurrency 8

# Medium load
python load_test.py --requests 100 --concurrency 32

# Heavy load
python load_test.py --requests 500 --concurrency 64

# Long sequences
python load_test.py --requests 50 --max-tokens 500
```

## Troubleshooting Quick Reference

| Issue | File to Check | Solution |
|-------|--------------|----------|
| OOM errors | build_engine_optimized.sh | Reduce MAX_BATCH_SIZE to 64 |
| High latency | modify_config_optimized.sh | Reduce MAX_QUEUE_DELAY_MS to 5000 |
| Low GPU util | modify_config_optimized.sh | Increase MAX_QUEUE_SIZE to 1024 |
| Pod not starting | kserve_inference_service_optimized.yaml | Check resource limits |
| Test failures | load_test.py | Increase --timeout to 300 |

## Key Metrics to Monitor

After implementation, monitor these metrics:

1. **Throughput (RPS)**
   - Target: >20 RPS
   - Excellent: >30 RPS
   - Check: `python load_test.py`

2. **GPU Utilization**
   - Target: >60%
   - Excellent: >70%
   - Check: `nvidia-smi dmon`

3. **Latency (P99)**
   - Target: <10s
   - Excellent: <6s
   - Check: `python load_test.py` output

4. **Queue Depth**
   - Target: 10-50 requests
   - Check: `curl localhost:8002/metrics | grep queue`

5. **KV Cache Usage**
   - Target: 60-80% of allocated
   - Check: `curl localhost:8002/metrics | grep kv_cache`

## Support Resources

### Documentation
- **QUICKSTART.md** - Fast implementation
- **README.md** - Complete guide
- **ISSUE_4589_PERFORMANCE_FIX.md** - Technical details

### External Resources
- [TensorRT-LLM Docs](https://github.com/NVIDIA/TensorRT-LLM)
- [Triton Server Docs](https://github.com/triton-inference-server/server)
- [H100 Performance Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)

### Getting Help
1. Check README.md troubleshooting section
2. Review server logs: `kubectl logs -n russianblue <pod-name>`
3. Check metrics: `curl localhost:8002/metrics`
4. Verify configuration: `cat model_repo/*/config.pbtxt`

## Version History

- **v1.0** (2025-11-10) - Initial solution for Issue #4589
  - Optimized engine build script
  - Optimized Triton configuration
  - KServe deployment manifest
  - Load testing tool
  - Comprehensive documentation

## License

Apache 2.0 (same as TensorRT OSS project)
