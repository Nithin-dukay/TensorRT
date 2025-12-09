# Test Plan for Issue #4654 Fix

## Overview
This document provides a comprehensive test plan to verify that the fix for repeated `configurePlugin()` calls is working correctly.

## Test Environment Setup

### Prerequisites
- TensorRT with plugin support
- cuDNN frontend v1.16.0+
- cuDNN backend 9.16.0.29_cuda12+
- CUDA 12.8+
- Test GPU (RTX 5060Ti or similar)

### Instrumentation
Add logging to track when graph rebuilds occur:

```cpp
void SdpaCudnn::configurePlugin(...) {
    // ... dimension extraction ...
    
    if (!current_config.isValid()) {
        std::cout << "[SDPA] Skipping configuration - dimensions not valid" << std::endl;
        return;
    }
    
    if (graph_built_ && current_config == cached_config_) {
        std::cout << "[SDPA] ✓ Cache hit - skipping graph rebuild" << std::endl;
        return;
    }
    
    std::cout << "[SDPA] ⚠ Building graph for dimensions: "
              << "b=" << current_config.b 
              << " h_q=" << current_config.h_q 
              << " s_q=" << current_config.s_q 
              << " d_qk=" << current_config.d_qk << std::endl;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // ... graph building ...
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "[SDPA] Graph build took " << duration.count() << "ms" << std::endl;
    
    cached_config_ = current_config;
    graph_built_ = true;
}
```

## Test Cases

### Test 1: Fixed Shape Inference (Primary Use Case)

**Objective**: Verify graph is built only once for repeated inferences with same dimensions

**Setup**:
```cpp
// Create engine with fixed input shapes
// B=1, H=8, S=512, D=64
```

**Test Steps**:
1. Run inference #1
2. Run inference #2 (same dimensions)
3. Run inference #3 (same dimensions)
4. Run inference #4 (same dimensions)
5. Run inference #5 (same dimensions)

**Expected Output**:
```
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] Graph build took 87ms
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ✓ Cache hit - skipping graph rebuild
```

**Success Criteria**:
- ✅ Graph built exactly once
- ✅ Subsequent calls skip rebuild
- ✅ All inferences produce correct results
- ✅ Total time for 5 inferences < 150ms (vs 500ms+ without fix)

---

### Test 2: Dynamic Batch Size

**Objective**: Verify graph rebuilds when batch size changes

**Setup**:
```cpp
// Create engine with dynamic batch size
// B=[1,4], H=8, S=512, D=64
```

**Test Steps**:
1. Run inference with B=1
2. Run inference with B=1 (same)
3. Run inference with B=2 (changed)
4. Run inference with B=2 (same)
5. Run inference with B=1 (changed back)
6. Run inference with B=1 (same)

**Expected Output**:
```
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ⚠ Building graph for dimensions: b=2 h_q=8 s_q=512 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
```

**Success Criteria**:
- ✅ Graph rebuilt when batch size changes
- ✅ Graph NOT rebuilt when batch size stays same
- ✅ All inferences produce correct results
- ✅ 3 rebuilds total (not 6)

---

### Test 3: Dynamic Sequence Length

**Objective**: Verify graph rebuilds when sequence length changes

**Setup**:
```cpp
// Create engine with dynamic sequence length
// B=1, H=8, S=[128,1024], D=64
```

**Test Steps**:
1. Run inference with S=128
2. Run inference with S=128 (same)
3. Run inference with S=256 (changed)
4. Run inference with S=512 (changed)
5. Run inference with S=512 (same)
6. Run inference with S=512 (same)

**Expected Output**:
```
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=128 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=256 d_qk=64
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ✓ Cache hit - skipping graph rebuild
```

**Success Criteria**:
- ✅ Graph rebuilt for each new sequence length
- ✅ Graph NOT rebuilt when sequence length stays same
- ✅ All inferences produce correct results
- ✅ 3 rebuilds total (not 6)

---

### Test 4: Multiple Optimization Profiles

**Objective**: Verify correct behavior with multiple optimization profiles

**Setup**:
```cpp
// Create engine with 2 profiles:
// Profile 0: B=1, H=8, S=512, D=64
// Profile 1: B=4, H=8, S=1024, D=64
```

**Test Steps**:
1. Set profile 0, run inference
2. Set profile 0, run inference (same profile)
3. Set profile 1, run inference (profile changed)
4. Set profile 1, run inference (same profile)
5. Set profile 0, run inference (profile changed back)

**Expected Output**:
```
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ⚠ Building graph for dimensions: b=4 h_q=8 s_q=1024 d_qk=64
[SDPA] ✓ Cache hit - skipping graph rebuild
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
```

**Success Criteria**:
- ✅ Graph rebuilt when profile changes
- ✅ Graph NOT rebuilt within same profile
- ✅ All inferences produce correct results

---

### Test 5: Plugin Clone

**Objective**: Verify cloned plugin maintains cache state

**Setup**:
```cpp
// Create plugin, configure it, then clone
```

**Test Steps**:
1. Create original plugin
2. Configure with dimensions B=1, H=8, S=512, D=64
3. Clone the plugin
4. Run inference on cloned plugin with same dimensions

**Expected Output**:
```
[SDPA Original] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA Clone] ✓ Cache hit - skipping graph rebuild
```

**Success Criteria**:
- ✅ Cloned plugin has cache state
- ✅ Cloned plugin skips rebuild for cached dimensions
- ✅ Both plugins produce identical results

---

### Test 6: Wildcard Dimensions During Build

**Objective**: Verify plugin handles wildcard dimensions correctly

**Setup**:
```cpp
// During engine build, dimensions may be -1 (wildcard)
```

**Test Steps**:
1. Call configurePlugin with wildcard dimensions (B=-1)
2. Call configurePlugin with concrete dimensions (B=1)
3. Run inference

**Expected Output**:
```
[SDPA] Skipping configuration - dimensions not valid
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
```

**Success Criteria**:
- ✅ Plugin doesn't crash with wildcard dimensions
- ✅ Plugin skips build until dimensions are concrete
- ✅ Graph built successfully with concrete dimensions

---

### Test 7: Initialize/Terminate Lifecycle

**Objective**: Verify proper resource management

**Setup**:
```cpp
// Test full plugin lifecycle
```

**Test Steps**:
1. Create plugin
2. Call initialize()
3. Configure and run inference
4. Call terminate()
5. Call initialize() again
6. Configure and run inference again

**Expected Output**:
```
[SDPA] initialize() called
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
[SDPA] terminate() called
[SDPA] initialize() called
[SDPA] ⚠ Building graph for dimensions: b=1 h_q=8 s_q=512 d_qk=64
```

**Success Criteria**:
- ✅ No memory leaks
- ✅ Resources properly cleaned up in terminate()
- ✅ Plugin can be reinitialized after terminate()
- ✅ Cache properly reset after terminate()

---

## Performance Benchmarks

### Benchmark 1: Fixed Shape Throughput

**Test**: Run 100 inferences with fixed dimensions

**Metrics**:
- Total time
- Average time per inference
- Graph rebuild count

**Expected Results**:
```
Without fix:
- Total time: ~10,000ms (100ms rebuild × 100)
- Avg per inference: 100ms
- Rebuilds: 100

With fix:
- Total time: ~100ms (100ms rebuild × 1)
- Avg per inference: 1ms
- Rebuilds: 1

Speedup: 100x
```

---

### Benchmark 2: Dynamic Shape Throughput

**Test**: Run 100 inferences with 10 different sequence lengths (10 inferences each)

**Metrics**:
- Total time
- Average time per inference
- Graph rebuild count

**Expected Results**:
```
Without fix:
- Total time: ~10,000ms (100ms rebuild × 100)
- Avg per inference: 100ms
- Rebuilds: 100

With fix:
- Total time: ~1,000ms (100ms rebuild × 10)
- Avg per inference: 10ms
- Rebuilds: 10

Speedup: 10x
```

---

## Validation Tests

### Correctness Test 1: Output Comparison

**Objective**: Verify fix doesn't change output

**Test Steps**:
1. Run inference with original (broken) implementation
2. Save output
3. Run inference with fixed implementation
4. Compare outputs

**Success Criteria**:
- ✅ Outputs are bit-exact identical
- ✅ No numerical differences

---

### Correctness Test 2: Stress Test

**Objective**: Verify stability under heavy load

**Test Steps**:
1. Run 10,000 inferences with random dimensions
2. Monitor for crashes, memory leaks, errors

**Success Criteria**:
- ✅ No crashes
- ✅ No memory leaks
- ✅ All inferences complete successfully
- ✅ Memory usage stable

---

## Automated Test Script

```python
#!/usr/bin/env python3
"""
Automated test script for Issue #4654 fix
"""

import tensorrt as trt
import numpy as np
import time

def test_fixed_shape_inference():
    """Test 1: Fixed shape inference"""
    print("=" * 60)
    print("Test 1: Fixed Shape Inference")
    print("=" * 60)
    
    # Setup
    engine = create_engine_with_sdpa_plugin(
        batch_size=1, heads=8, seq_len=512, dim=64
    )
    context = engine.create_execution_context()
    
    # Prepare inputs
    inputs = prepare_inputs(batch_size=1, heads=8, seq_len=512, dim=64)
    
    # Run multiple inferences
    times = []
    for i in range(5):
        start = time.time()
        outputs = context.execute_v2(inputs)
        end = time.time()
        times.append((end - start) * 1000)  # Convert to ms
        print(f"Inference {i+1}: {times[-1]:.2f}ms")
    
    # Verify
    assert times[0] > 50, "First inference should include graph build"
    assert all(t < 20 for t in times[1:]), "Subsequent inferences should be fast"
    
    print("✓ Test 1 PASSED")
    print()

def test_dynamic_batch_size():
    """Test 2: Dynamic batch size"""
    print("=" * 60)
    print("Test 2: Dynamic Batch Size")
    print("=" * 60)
    
    # Setup
    engine = create_engine_with_sdpa_plugin(
        batch_size_range=(1, 4), heads=8, seq_len=512, dim=64
    )
    context = engine.create_execution_context()
    
    # Test sequence: B=1, B=1, B=2, B=2, B=1, B=1
    batch_sizes = [1, 1, 2, 2, 1, 1]
    rebuild_count = 0
    
    for i, batch_size in enumerate(batch_sizes):
        inputs = prepare_inputs(batch_size=batch_size, heads=8, seq_len=512, dim=64)
        
        start = time.time()
        outputs = context.execute_v2(inputs)
        end = time.time()
        
        elapsed = (end - start) * 1000
        
        # Heuristic: >50ms likely means rebuild
        if elapsed > 50:
            rebuild_count += 1
            print(f"Inference {i+1} (B={batch_size}): {elapsed:.2f}ms [REBUILD]")
        else:
            print(f"Inference {i+1} (B={batch_size}): {elapsed:.2f}ms [CACHED]")
    
    # Should rebuild 3 times: B=1 (first), B=2 (change), B=1 (change back)
    assert rebuild_count == 3, f"Expected 3 rebuilds, got {rebuild_count}"
    
    print("✓ Test 2 PASSED")
    print()

def test_performance_benchmark():
    """Performance benchmark"""
    print("=" * 60)
    print("Performance Benchmark")
    print("=" * 60)
    
    engine = create_engine_with_sdpa_plugin(
        batch_size=1, heads=8, seq_len=512, dim=64
    )
    context = engine.create_execution_context()
    inputs = prepare_inputs(batch_size=1, heads=8, seq_len=512, dim=64)
    
    # Warmup
    context.execute_v2(inputs)
    
    # Benchmark
    num_iterations = 100
    start = time.time()
    for _ in range(num_iterations):
        context.execute_v2(inputs)
    end = time.time()
    
    total_time = (end - start) * 1000
    avg_time = total_time / num_iterations
    
    print(f"Total time for {num_iterations} inferences: {total_time:.2f}ms")
    print(f"Average time per inference: {avg_time:.2f}ms")
    
    # Should be fast (< 5ms per inference on average)
    assert avg_time < 5, f"Average time too high: {avg_time:.2f}ms"
    
    print("✓ Performance Benchmark PASSED")
    print()

if __name__ == "__main__":
    test_fixed_shape_inference()
    test_dynamic_batch_size()
    test_performance_benchmark()
    
    print("=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
```

---

## Manual Verification Checklist

- [ ] Code compiles without warnings
- [ ] Plugin loads successfully in TensorRT
- [ ] Test 1 (Fixed Shape) passes
- [ ] Test 2 (Dynamic Batch) passes
- [ ] Test 3 (Dynamic Sequence) passes
- [ ] Test 4 (Multiple Profiles) passes
- [ ] Test 5 (Plugin Clone) passes
- [ ] Test 6 (Wildcard Dimensions) passes
- [ ] Test 7 (Initialize/Terminate) passes
- [ ] Benchmark 1 shows expected speedup
- [ ] Benchmark 2 shows expected speedup
- [ ] No memory leaks detected (valgrind/cuda-memcheck)
- [ ] Outputs match original implementation
- [ ] Performance improvement documented

---

## Troubleshooting

### Issue: Graph still rebuilding every time

**Possible causes**:
1. Cache comparison not working correctly
2. Dimensions being extracted incorrectly
3. `graph_built_` flag not being set

**Debug steps**:
```cpp
// Add detailed logging
std::cout << "Current: b=" << current_config.b << " cached: b=" << cached_config_.b << std::endl;
std::cout << "graph_built_=" << graph_built_ << std::endl;
std::cout << "Configs equal? " << (current_config == cached_config_) << std::endl;
```

### Issue: Incorrect results after fix

**Possible causes**:
1. Graph not being rebuilt when it should
2. Output tensor not being reallocated correctly
3. Cache state corrupted

**Debug steps**:
1. Verify dimension comparison logic
2. Check output tensor allocation
3. Add assertions for cache validity

### Issue: Memory leak

**Possible causes**:
1. Output tensor not freed in terminate()
2. Graph not reset properly
3. Handle not released

**Debug steps**:
```bash
cuda-memcheck --leak-check full ./test_program
valgrind --leak-check=full ./test_program
```

---

## Success Criteria Summary

The fix is considered successful if:

1. ✅ Graph built only once for fixed shapes (100x speedup)
2. ✅ Graph rebuilt only when dimensions change
3. ✅ All correctness tests pass
4. ✅ No memory leaks
5. ✅ No performance regression
6. ✅ Code is maintainable and well-documented

---

## Sign-off

- [ ] Developer: Code reviewed and tested
- [ ] QA: All tests passed
- [ ] Performance: Benchmarks meet expectations
- [ ] Documentation: Updated and complete
