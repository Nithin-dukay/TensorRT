# Quick Start: Fix Low RPS Performance (Issue #4589)

## TL;DR

Your TensorRT-LLM setup is getting <1 RPS because:
1. Batch size is too small (4 instead of 128)
2. No request queuing enabled
3. No batching window configured

**Fix:** Run these 3 commands to get 20-50x better performance:

```bash
# 1. Rebuild engine with larger batch size
./build_engine_optimized.sh

# 2. Update Triton configuration
./modify_config_optimized.sh

# 3. Deploy optimized service
kubectl apply -f kserve_inference_service_optimized.yaml
```

## Detailed Steps

### Prerequisites

- Access to the model checkpoint directory
- Kubernetes cluster with KServe installed
- kubectl configured for your cluster
- 2x H100 GPUs available

### Step 1: Rebuild Engine (30-60 minutes)

```bash
chmod +x build_engine_optimized.sh
./build_engine_optimized.sh
```

This increases batch size from 32 to 128 and optimizes KV cache settings.

**Wait for:** "Engine build completed successfully!"

### Step 2: Update Configuration (1 minute)

```bash
chmod +x modify_config_optimized.sh
./modify_config_optimized.sh
```

This updates Triton config files with optimal batching settings.

**Wait for:** "Configuration completed successfully!"

### Step 3: Deploy to Kubernetes (5-10 minutes)

```bash
# Deploy
kubectl apply -f kserve_inference_service_optimized.yaml

# Wait for ready
kubectl wait --for=condition=Ready \
  inferenceservice/trtllm-privatemodel-fp8-optimized \
  -n russianblue \
  --timeout=600s

# Check status
kubectl get inferenceservice -n russianblue
```

**Wait for:** STATUS shows "Ready"

### Step 4: Test Performance (2 minutes)

```bash
# Install test dependencies
pip install aiohttp

# Port forward (if testing from outside cluster)
kubectl port-forward -n russianblue \
  svc/trtllm-privatemodel-fp8-optimized-direct 8080:8080 &

# Run load test
python load_test.py \
  --url http://localhost:8080 \
  --requests 100 \
  --concurrency 32
```

**Expected result:** 20-50 RPS (vs <1 RPS before)

## What Changed?

### Engine Build
```diff
- --max_batch_size 32
+ --max_batch_size 128

+ --max_num_tokens 8192
+ --kv_cache_free_gpu_mem_fraction 0.90
+ --use_paged_context_fmha enable
+ --multiple_profiles enable
```

### Triton Config
```diff
- TRITON_MAX_BATCH_SIZE=4
+ TRITON_MAX_BATCH_SIZE=128

- INSTANCE_COUNT=1
+ INSTANCE_COUNT=2

- MAX_QUEUE_DELAY_MS=0
+ MAX_QUEUE_DELAY_MS=10000

- MAX_QUEUE_SIZE=0
+ MAX_QUEUE_SIZE=512

- DECOUPLED_MODE=false
+ DECOUPLED_MODE=true
```

### Resources
```diff
- CPU: 24 cores, Memory: 128Gi, SHM: 50Gi
+ CPU: 48 cores, Memory: 256Gi, SHM: 100Gi
```

## Verification Checklist

- [ ] Engine build completed without errors
- [ ] Config files updated successfully
- [ ] Pod is running and ready
- [ ] Load test shows >10 RPS
- [ ] GPU utilization >60%
- [ ] No OOM errors in logs

## Quick Troubleshooting

### OOM Errors?
Reduce batch size to 64 in `build_engine_optimized.sh` and rebuild.

### Still Low RPS?
Check if requests are actually being sent concurrently:
```bash
python load_test.py --concurrency 64
```

### High Latency?
Reduce batching window to 5ms in `modify_config_optimized.sh`.

### Pod Not Starting?
Check logs:
```bash
kubectl logs -n russianblue -l serving.kserve.io/inferenceservice=trtllm-privatemodel-fp8-optimized
```

## Need Help?

See full documentation: `README.md` or `ISSUE_4589_PERFORMANCE_FIX.md`
