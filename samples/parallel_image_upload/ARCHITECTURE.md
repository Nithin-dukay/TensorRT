# Parallel Image Upload Architecture

## Overview

This document provides a visual and conceptual overview of the parallel image upload and inference architecture.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          HOST (CPU) MEMORY                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐│
│  │ Pinned Buf 0 │  │ Pinned Buf 1 │  │ Pinned Buf 2 │  │ Pinned Buf 3 ││
│  │  (Images 0-3)│  │  (Images 4-7)│  │ (Images 8-11)│  │(Images 12-15)││
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘│
│         │                 │                 │                 │         │
└─────────┼─────────────────┼─────────────────┼─────────────────┼─────────┘
          │                 │                 │                 │
          │ cudaMemcpyAsync │ cudaMemcpyAsync │ cudaMemcpyAsync │ cudaMemcpyAsync
          │   (Stream 0)    │   (Stream 1)    │   (Stream 2)    │   (Stream 3)
          │                 │                 │                 │
          ▼                 ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        DEVICE (GPU) MEMORY                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐│
│  │ Device Buf 0 │  │ Device Buf 1 │  │ Device Buf 2 │  │ Device Buf 3 ││
│  │  (Images 0-3)│  │  (Images 4-7)│  │ (Images 8-11)│  │(Images 12-15)││
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘│
│         │                 │                 │                 │         │
│         │ Event 0         │ Event 1         │ Event 2         │ Event 3 │
│         │ (Sync Point)    │ (Sync Point)    │ (Sync Point)    │ (Sync Point)
│         │                 │                 │                 │         │
│         ▼                 ▼                 ▼                 ▼         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐│
│  │  Context 0   │  │  Context 1   │  │  Context 2   │  │  Context 3   ││
│  │ enqueueV3()  │  │ enqueueV3()  │  │ enqueueV3()  │  │ enqueueV3()  ││
│  │ (Stream 0)   │  │ (Stream 1)   │  │ (Stream 2)   │  │ (Stream 3)   ││
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘│
│         │                 │                 │                 │         │
│         ▼                 ▼                 ▼                 ▼         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐│
│  │ Output Buf 0 │  │ Output Buf 1 │  │ Output Buf 2 │  │ Output Buf 3 ││
│  │ (Results 0-3)│  │ (Results 4-7)│  │(Results 8-11)│  │(Results12-15)││
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘│
│                                                                           │
└─────────────────────────────────────────────────────────────────────────┘
```

## Timeline Comparison

### ❌ Serial Execution (Original Code)

```
Time ──────────────────────────────────────────────────────────────────►

Stream 0: [Upload 0-3]                [Inference 0-3]
Stream 1:              [Upload 4-7]                   [Inference 4-7]
Stream 2:                           [Upload 8-11]                      [Inference 8-11]
Stream 3:                                         [Upload 12-15]                        [Inference 12-15]

Total Time: ████████████████████████████████████████████████████████████
```

### ✅ Parallel Execution (Corrected Code)

```
Time ──────────────────────────────────────────────────────────────────►

Stream 0: [Upload 0-3]     [Inference 0-3]
Stream 1:   [Upload 4-7]     [Inference 4-7]
Stream 2:     [Upload 8-11]    [Inference 8-11]
Stream 3:       [Upload 12-15]   [Inference 12-15]

Total Time: ████████████████████████
            ↑ 2-4x faster!
```

## Memory Layout

### Incorrect Approach (Serial)

```
┌─────────────────────────────────────────────────────────────┐
│              Single Pinned Buffer (Host)                     │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ Offset 0     │ Offset 1     │ Offset 2     │ Offset 3       │
│ Images 0-3   │ Images 4-7   │ Images 8-11  │ Images 12-15   │
└──────┬───────┴──────┬───────┴──────┬───────┴──────┬─────────┘
       │              │              │              │
       │ All streams access same buffer with offsets │
       │ → Memory controller may serialize access    │
       │                                              │
       ▼              ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────┐
│              Single Device Buffer (GPU)                      │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ Offset 0     │ Offset 1     │ Offset 2     │ Offset 3       │
│ Images 0-3   │ Images 4-7   │ Images 8-11  │ Images 12-15   │
└──────────────┴──────────────┴──────────────┴────────────────┘
```

### Correct Approach (Parallel)

```
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Pinned Buf 0 │  │ Pinned Buf 1 │  │ Pinned Buf 2 │  │ Pinned Buf 3 │
│ Images 0-3   │  │ Images 4-7   │  │ Images 8-11  │  │ Images 12-15 │
└──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
       │                 │                 │                 │
       │ Independent buffers → Parallel access possible      │
       │                                                      │
       ▼                 ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Device Buf 0 │  │ Device Buf 1 │  │ Device Buf 2 │  │ Device Buf 3 │
│ Images 0-3   │  │ Images 4-7   │  │ Images 8-11  │  │ Images 12-15 │
└──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
```

## Synchronization Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    Upload Phase                                  │
└─────────────────────────────────────────────────────────────────┘

Stream 0: cudaMemcpyAsync() ──► cudaEventRecord(event0)
                                         │
Stream 1: cudaMemcpyAsync() ──► cudaEventRecord(event1)
                                         │
Stream 2: cudaMemcpyAsync() ──► cudaEventRecord(event2)
                                         │
Stream 3: cudaMemcpyAsync() ──► cudaEventRecord(event3)
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Synchronization Point                           │
└─────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Inference Phase                                │
└─────────────────────────────────────────────────────────────────┘

Stream 0: cudaStreamWaitEvent(event0) ──► context0->enqueueV3()

Stream 1: cudaStreamWaitEvent(event1) ──► context1->enqueueV3()

Stream 2: cudaStreamWaitEvent(event2) ──► context2->enqueueV3()

Stream 3: cudaStreamWaitEvent(event3) ──► context3->enqueueV3()
```

## Resource Allocation Pattern

### Per-Stream Resources

```
For each stream i in [0, MAX_STREAMS):
    ┌─────────────────────────────────────┐
    │         Stream i Resources          │
    ├─────────────────────────────────────┤
    │ • Pinned Buffer (Host)              │
    │   - Size: buffer_size_per_stream    │
    │   - Flags: cudaHostAllocPortable |  │
    │            cudaHostAllocWriteCombined│
    │                                     │
    │ • Device Buffer (GPU)               │
    │   - Size: buffer_size_per_stream    │
    │                                     │
    │ • CUDA Stream                       │
    │   - For async operations            │
    │                                     │
    │ • CUDA Event                        │
    │   - For synchronization             │
    │                                     │
    │ • TensorRT Context (optional)       │
    │   - For parallel inference          │
    └─────────────────────────────────────┘
```

## PCIe Bandwidth Utilization

### Serial Transfer (Inefficient)

```
PCIe Bandwidth
100% ┤ ████
 75% ┤ ████
 50% ┤ ████
 25% ┤ ████
  0% ┤ ████░░░░████░░░░████░░░░████
     └────────────────────────────────► Time
     Stream 0  Stream 1  Stream 2  Stream 3
     
     Utilization: ~25% average
```

### Parallel Transfer (Efficient)

```
PCIe Bandwidth
100% ┤ ████████████
 75% ┤ ████████████
 50% ┤ ████████████
 25% ┤ ████████████
  0% ┤ ████████████░░░░░░░░░░░░░░░░
     └────────────────────────────────► Time
     All Streams
     
     Utilization: ~90% average
```

## Code Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                      Initialization                              │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────────────────────┐
        │ Allocate per-stream resources:    │
        │ • Pinned buffers                  │
        │ • Device buffers                  │
        │ • CUDA streams                    │
        │ • CUDA events                     │
        │ • TensorRT contexts               │
        └───────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Image Distribution                            │
└─────────────────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │ Distribute images across streams: │
        │ • Stream 0: Images 0-3            │
        │ • Stream 1: Images 4-7            │
        │ • Stream 2: Images 8-11           │
        │ • Stream 3: Images 12-15          │
        └───────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Parallel Upload                               │
└─────────────────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │ For each stream in parallel:      │
        │ 1. Copy images to pinned buffer   │
        │ 2. cudaMemcpyAsync to device      │
        │ 3. cudaEventRecord                │
        └───────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Parallel Inference                            │
└─────────────────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │ For each stream in parallel:      │
        │ 1. cudaStreamWaitEvent            │
        │ 2. Set tensor addresses           │
        │ 3. context->enqueueV3()           │
        └───────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Synchronization                               │
└─────────────────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌───────────────────────────────────┐
        │ Wait for all streams to complete: │
        │ • cudaEventSynchronize            │
        │ • Retrieve results                │
        └───────────────────────────────────┘
```

## Performance Characteristics

### Speedup vs Number of Streams (PCIe 4.0)

```
Speedup
  4x ┤                     ████
     │                 ████
  3x ┤             ████
     │         ████
  2x ┤     ████
     │ ████
  1x ┤ ████
     └─────────────────────────────
       1    2    3    4    5    6
           Number of Streams
           
Optimal: 3-4 streams for PCIe 4.0
```

### Memory Overhead

```
Configuration          Memory Usage
─────────────────────────────────────────
Single Buffer          1x base memory
2 Streams              2x base memory
4 Streams              4x base memory
8 Streams              8x base memory

Trade-off: Memory vs Performance
```

## Best Practices Summary

1. **✓ DO**: Allocate separate buffers per stream
2. **✓ DO**: Use cudaHostAllocPortable | cudaHostAllocWriteCombined
3. **✓ DO**: Synchronize with events between upload and inference
4. **✓ DO**: Profile with Nsight Systems to verify parallelism
5. **✓ DO**: Start with 3-4 streams and adjust based on profiling

6. **✗ DON'T**: Use offsets in a single buffer
7. **✗ DON'T**: Use more streams than PCIe can support
8. **✗ DON'T**: Skip event synchronization
9. **✗ DON'T**: Assume more streams = better performance
10. **✗ DON'T**: Forget to profile and verify

## Conclusion

The key to achieving parallel image uploads is **resource independence**:
- Each stream must have its own pinned memory buffer
- Each stream must have its own device memory buffer
- Proper synchronization must be used between dependent operations

This architecture enables true parallel execution, maximizing PCIe bandwidth utilization and reducing overall latency.
