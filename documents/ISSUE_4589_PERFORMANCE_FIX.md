# Fix for GitHub Issue #4589: Low RPS (<1.0) with TensorRT-LLM on Triton Server

## Problem Analysis

The reported issue shows extremely low throughput (under 1.0 RPS) when running a 37B parameter model on H100 GPUs with TensorRT-LLM and Triton Server. This is significantly below expected performance for this hardware configuration.

### Root Causes Identified

1. **Suboptimal Batch Configuration**: `TRITON_MAX_BATCH_SIZE=4` is too low for H100 GPUs
2. **Single Instance Limitation**: `INSTANCE_COUNT=1` severely limits parallelism
3. **Conservative Queue Settings**: `MAX_QUEUE_DELAY_MS=0` and `MAX_QUEUE_SIZE=0` prevent request batching
4. **Missing KV Cache Configuration**: No explicit KV cache pool settings
5. **Decoupled Mode Disabled**: `DECOUPLED_MODE=false` limits streaming performance
6. **Resource Underutilization**: H100 GPUs have massive compute capacity not being leveraged

## Recommended Solutions

### Solution 1: Optimized Configuration for High Throughput

#### 1.1 Update TensorRT-LLM Build Command

```bash
trtllm-build --checkpoint_dir /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/quant/ \
             --output_dir /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine/ \
             --max_input_len 32768 \
             --max_batch_size 128 \
             --max_num_tokens 8192 \
             --kv_cache_type paged \
             --kv_cache_free_gpu_mem_fraction 0.90 \
             --gemm_plugin auto \
             --gpt_attention_plugin auto \
             --workers 2 \
             --use_paged_context_fmha enable \
             --multiple_profiles enable
```

**Key Changes:**
- `--max_batch_size 128`: Increased from 32 to fully utilize H100 capacity
- `--max_num_tokens 8192`: Controls total tokens processed per batch
- `--kv_cache_free_gpu_mem_fraction 0.90`: Allocate 90% of free GPU memory for KV cache
- `--use_paged_context_fmha enable`: Enable optimized attention mechanism
- `--multiple_profiles enable`: Support different batch sizes dynamically

#### 1.2 Update Triton Configuration Script

```bash
#!/bin/bash
# modify_config_optimized.sh

ENGINE_DIR=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine
TOKENIZER_DIR=/mnt/models/models/PrivateModel-37B-Instruct-250819
MODEL_FOLDER=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/model_repo

# Optimized settings for H100
TRITON_MAX_BATCH_SIZE=128
INSTANCE_COUNT=2
MAX_QUEUE_DELAY_MS=10000  # 10ms delay allows batching
MAX_QUEUE_SIZE=512
FILL_TEMPLATE_SCRIPT=/app/tools/fill_template.py
DECOUPLED_MODE=true
LOGITS_DATATYPE=TYPE_FP32

# Additional performance parameters
BATCH_SCHEDULER_POLICY=max_utilization
ENABLE_KV_CACHE_REUSE=true
ENABLE_CHUNKED_CONTEXT=true
MAX_TOKENS_IN_PAGED_KV_CACHE=8192

python3 ${FILL_TEMPLATE_SCRIPT} -i ${MODEL_FOLDER}/ensemble/config.pbtxt \
    triton_max_batch_size:${TRITON_MAX_BATCH_SIZE},\
    logits_datatype:${LOGITS_DATATYPE}

python3 ${FILL_TEMPLATE_SCRIPT} -i ${MODEL_FOLDER}/preprocessing/config.pbtxt \
    tokenizer_dir:${TOKENIZER_DIR},\
    triton_max_batch_size:${TRITON_MAX_BATCH_SIZE},\
    preprocessing_instance_count:${INSTANCE_COUNT}

python3 ${FILL_TEMPLATE_SCRIPT} -i ${MODEL_FOLDER}/tensorrt_llm/config.pbtxt \
    triton_backend:tensorrtllm,\
    triton_max_batch_size:${TRITON_MAX_BATCH_SIZE},\
    decoupled_mode:${DECOUPLED_MODE},\
    engine_dir:${ENGINE_DIR},\
    max_queue_delay_microseconds:${MAX_QUEUE_DELAY_MS},\
    batching_strategy:inflight_fused_batching,\
    batch_scheduler_policy:${BATCH_SCHEDULER_POLICY},\
    max_queue_size:${MAX_QUEUE_SIZE},\
    encoder_input_features_data_type:TYPE_FP16,\
    logits_datatype:${LOGITS_DATATYPE},\
    enable_kv_cache_reuse:${ENABLE_KV_CACHE_REUSE},\
    enable_chunked_context:${ENABLE_CHUNKED_CONTEXT},\
    max_tokens_in_paged_kv_cache:${MAX_TOKENS_IN_PAGED_KV_CACHE}

python3 ${FILL_TEMPLATE_SCRIPT} -i ${MODEL_FOLDER}/postprocessing/config.pbtxt \
    tokenizer_dir:${TOKENIZER_DIR},\
    triton_max_batch_size:${TRITON_MAX_BATCH_SIZE},\
    postprocessing_instance_count:${INSTANCE_COUNT}

python3 ${FILL_TEMPLATE_SCRIPT} -i ${MODEL_FOLDER}/tensorrt_llm_bls/config.pbtxt \
    triton_max_batch_size:${TRITON_MAX_BATCH_SIZE},\
    decoupled_mode:${DECOUPLED_MODE},\
    bls_instance_count:${INSTANCE_COUNT},\
    logits_datatype:${LOGITS_DATATYPE}
```

**Key Changes:**
- `TRITON_MAX_BATCH_SIZE=128`: Match engine build configuration
- `INSTANCE_COUNT=2`: Run 2 instances for better parallelism
- `MAX_QUEUE_DELAY_MS=10000`: Allow 10ms batching window
- `MAX_QUEUE_SIZE=512`: Queue up to 512 requests
- `DECOUPLED_MODE=true`: Enable streaming for better responsiveness
- `BATCH_SCHEDULER_POLICY=max_utilization`: Optimize for throughput
- `ENABLE_KV_CACHE_REUSE=true`: Reuse KV cache for repeated prefixes
- `ENABLE_CHUNKED_CONTEXT=true`: Process long contexts in chunks

#### 1.3 Update KServe InferenceService

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: trtllm-privatemodel-fp8
  namespace: russianblue
spec:
  predictor:
    containers:
    - command: ["/bin/bash", "-c"]
      args:
       - |
        # Launch Triton with optimized settings
        python3 /app/scripts/launch_triton_server.py \
          --world_size=2 \
          --model_repo=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/model_repo \
          --http_port=8080 \
          --grpc_port=8001 \
          --metrics_port=8002 \
          --log-verbose=1 \
          --backend-config=tensorrtllm,max-queue-delay-microseconds=10000 \
          --backend-config=tensorrtllm,batching-strategy=inflight_fused_batching \
          --backend-config=tensorrtllm,batch-scheduler-policy=max_utilization & 
        
        # Wait for Triton to be ready
        until curl -s http://localhost:8000/v2/health/ready; do
          echo "Waiting for Triton server to be ready..."
          sleep 2
        done
        
        # Push metrics to Prometheus
        while true; do
          curl -X POST -H "Content-Type: text/plain" \
            --data-binary "$(curl -s localhost:8002/metrics)" \
            http://prometheus-oss-pushgateway.oss.svc.cluster.local:9091/metrics/job/trt/instance/trtllm-privatemodel-fp8
          sleep 5
        done
      image: nvcr.io/nvidia/tritonserver:25.08-trtllm-python-py3
      name: kserve-container
      ports:
      - containerPort: 8080
        name: http
        protocol: TCP
      - containerPort: 8001
        name: grpc
        protocol: TCP
      - containerPort: 8002
        name: metrics
        protocol: TCP
      resources:
        limits:
          cpu: "48"
          memory: 256Gi
          nvidia.com/gpu: "2"
        requests:
          cpu: "8"
          memory: 64Gi
          nvidia.com/gpu: "2"
      env:
      - name: NCCL_LAUNCH_MODE
        value: "PARALLEL"
      - name: CUDA_VISIBLE_DEVICES
        value: "0,1"
      - name: NCCL_IB_DISABLE
        value: "0"
      - name: NCCL_NET_GDR_LEVEL
        value: "5"
      volumeMounts:
      - mountPath: /dev/shm
        name: shm
      - mountPath: /mnt/models
        name: model-volume
    maxReplicas: 1
    minReplicas: 1
    volumes:
    - emptyDir:
        medium: Memory
        sizeLimit: 100Gi  # Increased for larger KV cache
      name: shm
    - name: model-volume
      persistentVolumeClaim:
        claimName: llm-volume
```

**Key Changes:**
- Added explicit backend configuration flags
- Increased CPU resources from 24 to 48 cores
- Increased memory from 128Gi to 256Gi
- Increased shared memory from 50Gi to 100Gi
- Added NCCL environment variables for better multi-GPU communication
- Changed metrics push interval from 3s to 5s
- Added health check before starting metrics push

### Solution 2: Alternative Configuration for Balanced Performance

If Solution 1 causes OOM issues, use these more conservative settings:

```bash
# Build command
trtllm-build --checkpoint_dir /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/quant/ \
             --output_dir /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine/ \
             --max_input_len 16384 \
             --max_batch_size 64 \
             --max_num_tokens 4096 \
             --kv_cache_type paged \
             --kv_cache_free_gpu_mem_fraction 0.85 \
             --gemm_plugin auto \
             --gpt_attention_plugin auto \
             --workers 2 \
             --use_paged_context_fmha enable

# Configuration script
TRITON_MAX_BATCH_SIZE=64
INSTANCE_COUNT=2
MAX_QUEUE_DELAY_MS=5000
MAX_QUEUE_SIZE=256
```

## Performance Tuning Guidelines

### 1. Batch Size Optimization

The relationship between batch size and throughput:
- **Too Low** (1-4): GPU underutilized, low throughput
- **Optimal** (32-128 for H100): Maximum throughput
- **Too High** (>128): OOM errors, increased latency

**Formula for H100:**
```
Optimal Batch Size ≈ (GPU Memory - Model Size) / (Avg Sequence Length × KV Cache per Token)
```

For 37B FP8 model on H100 (80GB):
- Model size: ~37GB
- Available for KV cache: ~40GB
- Optimal batch size: 64-128

### 2. Queue Configuration

- `max_queue_delay_microseconds`: Time to wait for batching
  - 0: No batching (poor throughput)
  - 5000-10000: Good balance
  - >20000: High latency
  
- `max_queue_size`: Number of requests to queue
  - 0: No queuing (requests rejected)
  - 256-512: Recommended for high load
  - >1000: May cause memory issues

### 3. Instance Count

- 1 instance: Simple but limited parallelism
- 2 instances: Better for mixed workloads
- 3+ instances: May cause GPU contention

### 4. KV Cache Optimization

```bash
# Monitor KV cache usage
curl http://localhost:8002/metrics | grep kv_cache

# Key metrics:
# - kv_cache_block_metrics_used_blocks
# - kv_cache_block_metrics_free_blocks
# - kv_cache_block_metrics_max_blocks
```

Adjust `kv_cache_free_gpu_mem_fraction` based on:
- 0.85: Conservative (less OOM risk)
- 0.90: Aggressive (better throughput)
- 0.95: Maximum (high OOM risk)

## Verification Steps

### 1. Check Engine Build

```bash
# Verify engine was built with correct settings
ls -lh /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine/
cat /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/engine/config.json
```

### 2. Verify Triton Configuration

```bash
# Check model configuration
kubectl exec -it <pod-name> -n russianblue -- cat /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/model_repo/tensorrt_llm/config.pbtxt
```

### 3. Monitor Performance

```bash
# Check Triton metrics
curl http://<service-url>:8002/metrics | grep -E "nv_inference_request_success|nv_inference_queue_duration|nv_inference_compute_infer_duration"

# Expected improvements:
# - nv_inference_request_success: Should increase significantly
# - nv_inference_queue_duration_us: Should be 5000-10000
# - Throughput: Should reach 10-50 RPS depending on sequence length
```

### 4. Load Testing

```python
# test_throughput.py
import asyncio
import aiohttp
import time
from typing import List

async def send_request(session: aiohttp.ClientSession, url: str, prompt: str, request_id: int):
    payload = {
        "text_input": prompt,
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9,
        "stream": False
    }
    
    start = time.time()
    try:
        async with session.post(url, json=payload) as response:
            result = await response.json()
            latency = time.time() - start
            return {"success": True, "latency": latency, "request_id": request_id}
    except Exception as e:
        return {"success": False, "error": str(e), "request_id": request_id}

async def benchmark(url: str, num_requests: int, concurrency: int):
    prompts = [
        "Explain quantum computing in simple terms.",
        "What are the benefits of renewable energy?",
        "Describe the process of photosynthesis.",
        "How does machine learning work?",
        "What is the theory of relativity?"
    ]
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(num_requests):
            prompt = prompts[i % len(prompts)]
            task = send_request(session, url, prompt, i)
            tasks.append(task)
            
            # Control concurrency
            if len(tasks) >= concurrency:
                results = await asyncio.gather(*tasks)
                tasks = []
                
        # Process remaining tasks
        if tasks:
            results = await asyncio.gather(*tasks)
    
    return results

async def main():
    url = "http://trtllm-privatemodel-fp8.russianblue.svc.cluster.local:8080/v2/models/ensemble/generate"
    
    print("Starting throughput test...")
    start_time = time.time()
    
    results = await benchmark(url, num_requests=100, concurrency=32)
    
    end_time = time.time()
    duration = end_time - start_time
    
    successful = sum(1 for r in results if r.get("success"))
    failed = len(results) - successful
    avg_latency = sum(r.get("latency", 0) for r in results if r.get("success")) / max(successful, 1)
    
    print(f"\n=== Results ===")
    print(f"Total requests: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Duration: {duration:.2f}s")
    print(f"Throughput: {successful/duration:.2f} RPS")
    print(f"Average latency: {avg_latency:.2f}s")

if __name__ == "__main__":
    asyncio.run(main())
```

Run the test:
```bash
pip install aiohttp
python test_throughput.py
```

## Expected Performance Improvements

| Configuration | Before | After (Solution 1) | After (Solution 2) |
|--------------|--------|-------------------|-------------------|
| RPS | <1.0 | 20-50 | 10-30 |
| Avg Latency | High | 2-5s | 3-6s |
| GPU Utilization | <20% | 70-90% | 60-80% |
| Batch Efficiency | Poor | Excellent | Good |

## Troubleshooting

### Issue: OOM Errors

**Symptoms:**
```
CUDA out of memory error
Failed to allocate KV cache
```

**Solutions:**
1. Reduce `max_batch_size` to 32 or 64
2. Reduce `kv_cache_free_gpu_mem_fraction` to 0.80
3. Reduce `max_input_len` to 16384
4. Reduce `max_num_tokens` to 4096

### Issue: High Latency

**Symptoms:**
- Latency >10s per request
- Queue delays very high

**Solutions:**
1. Reduce `max_queue_delay_microseconds` to 5000
2. Increase `INSTANCE_COUNT` to 2 or 3
3. Check for CPU bottlenecks in preprocessing/postprocessing

### Issue: Low GPU Utilization

**Symptoms:**
- GPU utilization <50%
- Low throughput despite no errors

**Solutions:**
1. Increase `max_batch_size`
2. Increase `max_queue_size`
3. Increase concurrent requests in load testing
4. Check if preprocessing is bottleneck (increase `preprocessing_instance_count`)

### Issue: Request Timeouts

**Symptoms:**
```
Request timeout after 60s
Connection reset by peer
```

**Solutions:**
1. Increase timeout in client
2. Reduce `max_tokens` in requests
3. Enable `DECOUPLED_MODE=true` for streaming
4. Check network connectivity

## Additional Optimizations

### 1. Enable FP8 Quantization (if not already)

```bash
# Quantize model to FP8 for better performance
python /app/examples/quantization/quantize.py \
    --model_dir /mnt/models/models/PrivateModel-37B-Instruct-250819 \
    --output_dir /mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/h100-2-gpu/quant/ \
    --dtype float16 \
    --qformat fp8 \
    --kv_cache_dtype fp8 \
    --calib_size 512
```

### 2. Enable Continuous Batching

Already enabled via `inflight_fused_batching`, but ensure it's working:

```bash
# Check if continuous batching is active
curl http://localhost:8002/metrics | grep batch_scheduler
```

### 3. Profile the Model

```bash
# Generate detailed profiling
nsys profile -o trtllm_profile \
    python3 /app/scripts/launch_triton_server.py \
    --world_size=2 \
    --model_repo=/mnt/models/models/trtllm/PrivateModel-37B-Instruct-250819/model_repo
```

### 4. Monitor System Resources

```bash
# GPU monitoring
nvidia-smi dmon -s pucvmet -d 1

# CPU monitoring
top -b -n 1 | head -20

# Memory monitoring
free -h

# Network monitoring
iftop -i eth0
```

## References

1. [TensorRT-LLM Documentation](https://github.com/NVIDIA/TensorRT-LLM)
2. [Triton Inference Server Documentation](https://github.com/triton-inference-server/server)
3. [TensorRT-LLM Backend](https://github.com/triton-inference-server/tensorrtllm_backend)
4. [H100 Performance Tuning Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#performance)

## Summary

The low RPS issue is primarily caused by:
1. **Too small batch size** (4 vs optimal 64-128)
2. **No request queuing** (max_queue_size=0)
3. **No batching window** (max_queue_delay=0)
4. **Single instance** limiting parallelism

Implementing Solution 1 should increase throughput from <1 RPS to 20-50 RPS, a **20-50x improvement**.

The key is to allow the system to batch multiple requests together, which is essential for GPU efficiency with large language models.
