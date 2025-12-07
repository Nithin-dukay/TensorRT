# TensorRT Plugin Lifecycle Diagram - Issue #4654

## Complete Plugin Lifecycle Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ENGINE BUILD PHASE                            │
└─────────────────────────────────────────────────────────────────────┘

    IBuilder creates engine
            │
            ├──> Plugin Constructor
            │    └─> Initialize member variables
            │
            ├──> configurePlugin() [Build Phase]
            │    ├─> Called once per optimization profile
            │    ├─> Input: min/max/opt dimensions
            │    └─> ✅ Store configuration parameters
            │
            ├──> getWorkspaceSize()
            │    └─> Return workspace size needed
            │
            ├──> initialize() ⭐ ONE-TIME INITIALIZATION
            │    ├─> ✅ Create cuDNN handle
            │    ├─> ✅ Build cuDNN graph (EXPENSIVE!)
            │    ├─> ✅ Allocate persistent buffers
            │    └─> Set mInitialized = true
            │
            └──> Engine serialized to file

┌─────────────────────────────────────────────────────────────────────┐
│                      ENGINE EXECUTION PHASE                          │
└─────────────────────────────────────────────────────────────────────┘

    Load engine from file
            │
            ├──> Plugin Constructor (from serialized data)
            │    └─> Restore member variables
            │
            ├──> initialize() ⭐ ONE-TIME INITIALIZATION
            │    └─> Build graph once for this engine instance
            │
            ├──> Create IExecutionContext
            │
            ├──> enqueue() [First inference]
            │    └─> Execute pre-built graph ✅
            │
            ├──> enqueue() [Second inference]
            │    └─> Execute pre-built graph ✅
            │
            ├──> setInputShape() ⚠️ SHAPE CHANGE
            │    │
            │    └──> configurePlugin() [Execution Phase] ⚠️
            │         ├─> Called because shape changed!
            │         ├─> Input: concrete dimensions
            │         └─> ✅ Update configuration parameters
            │              ❌ Do NOT rebuild graph here!
            │
            ├──> enqueue() [After shape change]
            │    └─> Execute same pre-built graph ✅
            │
            ├──> setOptimizationProfileAsync() ⚠️ PROFILE CHANGE
            │    │
            │    └──> configurePlugin() [Execution Phase] ⚠️
            │         └─> Called again!
            │
            ├──> enqueue()
            │    └─> Execute same pre-built graph ✅
            │
            └──> Destroy engine
                 │
                 └──> terminate()
                      ├─> Free allocated buffers
                      ├─> Destroy cuDNN handle
                      └─> Reset graph pointer
```

---

## Problem: Wrong Implementation

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ❌ INCORRECT IMPLEMENTATION                       │
└─────────────────────────────────────────────────────────────────────┘

    configurePlugin() [Build Phase]
            │
            └──> ❌ Build cuDNN graph (100ms)

    initialize()
            │
            └──> (empty or minimal)

    enqueue() [First inference]
            │
            └──> Execute graph (5ms)

    setInputShape() ⚠️ SHAPE CHANGE
            │
            └──> configurePlugin() [Execution Phase]
                 │
                 └──> ❌ Build cuDNN graph AGAIN! (100ms) ⚠️
                      └─> PERFORMANCE BOTTLENECK!

    enqueue() [After shape change]
            │
            └──> Execute graph (5ms)

    setInputShape() ⚠️ ANOTHER SHAPE CHANGE
            │
            └──> configurePlugin() [Execution Phase]
                 │
                 └──> ❌ Build cuDNN graph AGAIN! (100ms) ⚠️
                      └─> REPEATED OVERHEAD!

    enqueue()
            │
            └──> Execute graph (5ms)

┌─────────────────────────────────────────────────────────────────────┐
│  Result: 100ms overhead on EVERY shape change!                      │
│  Total time: 100ms + 5ms = 105ms per inference with shape change    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Solution: Correct Implementation

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ✅ CORRECT IMPLEMENTATION                         │
└─────────────────────────────────────────────────────────────────────┘

    configurePlugin() [Build Phase]
            │
            └──> ✅ Store parameters (0.01ms)
                 ├─> mBatch = batch
                 ├─> mSeqQ = seq_q
                 └─> mDimQK = dim_qk

    initialize() ⭐ ONE-TIME INITIALIZATION
            │
            └──> ✅ Build cuDNN graph ONCE (100ms)
                 └─> mInitialized = true

    enqueue() [First inference]
            │
            └──> Execute pre-built graph (5ms)

    setInputShape() ⚠️ SHAPE CHANGE
            │
            └──> configurePlugin() [Execution Phase]
                 │
                 └──> ✅ Store parameters (0.01ms)
                      └─> No graph rebuild! ✅

    enqueue() [After shape change]
            │
            └──> Execute same pre-built graph (5ms)

    setInputShape() ⚠️ ANOTHER SHAPE CHANGE
            │
            └──> configurePlugin() [Execution Phase]
                 │
                 └──> ✅ Store parameters (0.01ms)
                      └─> No graph rebuild! ✅

    enqueue()
            │
            └──> Execute same pre-built graph (5ms)

┌─────────────────────────────────────────────────────────────────────┐
│  Result: No overhead on shape changes!                              │
│  Total time: 0.01ms + 5ms = 5.01ms per inference                    │
│  Speedup: 21x faster! (105ms → 5ms)                                 │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Method Call Frequency Comparison

### ❌ Wrong Implementation
```
Method              │ Calls │ Time per call │ Total Time
────────────────────┼───────┼───────────────┼────────────
configurePlugin()   │   10  │    100ms      │  1000ms ❌
initialize()        │    1  │      0ms      │     0ms
enqueue()           │   10  │      5ms      │    50ms
────────────────────┴───────┴───────────────┴────────────
TOTAL                                       │  1050ms ❌
```

### ✅ Correct Implementation
```
Method              │ Calls │ Time per call │ Total Time
────────────────────┼───────┼───────────────┼────────────
configurePlugin()   │   10  │    0.01ms     │   0.1ms ✅
initialize()        │    1  │    100ms      │   100ms ✅
enqueue()           │   10  │      5ms      │    50ms
────────────────────┴───────┴───────────────┴────────────
TOTAL                                       │   150ms ✅

Improvement: 7x faster overall! (1050ms → 150ms)
```

---

## State Machine View

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Plugin State Machine                          │
└─────────────────────────────────────────────────────────────────────┘

    ┌──────────────┐
    │ CONSTRUCTED  │  mInitialized = false
    │              │  Resources = null
    └──────┬───────┘
           │
           │ configurePlugin()
           │ (store params)
           ▼
    ┌──────────────┐
    │ CONFIGURED   │  mInitialized = false
    │              │  Resources = null
    │              │  Parameters stored ✅
    └──────┬───────┘
           │
           │ initialize()
           │ (build graph, allocate)
           ▼
    ┌──────────────┐
    │ INITIALIZED  │  mInitialized = true ✅
    │              │  Resources allocated ✅
    │              │  Graph built ✅
    └──────┬───────┘
           │
           │ enqueue()
           │ (execute graph)
           ▼
    ┌──────────────┐
    │  EXECUTING   │  Graph execution in progress
    └──────┬───────┘
           │
           │ Complete
           ▼
    ┌──────────────┐
    │ INITIALIZED  │  Ready for next enqueue()
    │              │  ◄─────────────────────┐
    └──────┬───────┘                        │
           │                                 │
           │ configurePlugin()               │
           │ (shape change)                  │
           ▼                                 │
    ┌──────────────┐                        │
    │ RECONFIGURED │  mInitialized = true   │
    │              │  Resources still valid ✅│
    │              │  Parameters updated ✅  │
    └──────┬───────┘                        │
           │                                 │
           │ enqueue()                       │
           │ (execute same graph)            │
           └─────────────────────────────────┘
           
           │ terminate()
           │ (cleanup)
           ▼
    ┌──────────────┐
    │ TERMINATED   │  mInitialized = false
    │              │  Resources freed ✅
    └──────────────┘
```

---

## Memory Lifecycle

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Memory Allocation                            │
└─────────────────────────────────────────────────────────────────────┘

Time  │ Method              │ Memory State
──────┼─────────────────────┼──────────────────────────────────────
  0   │ Constructor         │ Stack: Plugin object
      │                     │ Heap:  (none)
──────┼─────────────────────┼──────────────────────────────────────
  1   │ configurePlugin()   │ Stack: Plugin object + params
      │                     │ Heap:  (none) ✅
──────┼─────────────────────┼──────────────────────────────────────
  2   │ initialize()        │ Stack: Plugin object + params
      │                     │ Heap:  cuDNN handle ✅
      │                     │        cuDNN graph ✅
      │                     │        Output buffer ✅
──────┼─────────────────────┼──────────────────────────────────────
  3   │ enqueue() #1        │ Stack: Plugin object + params
      │                     │ Heap:  cuDNN handle (reused)
      │                     │        cuDNN graph (reused)
      │                     │        Output buffer (reused)
──────┼─────────────────────┼──────────────────────────────────────
  4   │ configurePlugin()   │ Stack: Plugin object + new params
      │ (shape change)      │ Heap:  cuDNN handle (reused) ✅
      │                     │        cuDNN graph (reused) ✅
      │                     │        Output buffer (reused) ✅
──────┼─────────────────────┼──────────────────────────────────────
  5   │ enqueue() #2        │ Stack: Plugin object + new params
      │                     │ Heap:  cuDNN handle (reused)
      │                     │        cuDNN graph (reused)
      │                     │        Output buffer (reused)
──────┼─────────────────────┼──────────────────────────────────────
  6   │ terminate()         │ Stack: Plugin object
      │                     │ Heap:  (all freed) ✅
──────┴─────────────────────┴──────────────────────────────────────

Key: ✅ = Correct behavior
     ❌ = Incorrect behavior (if allocating in configurePlugin)
```

---

## Thread Safety Considerations

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Multi-Context Execution                           │
└─────────────────────────────────────────────────────────────────────┘

Engine (shared)
    │
    ├──> ExecutionContext 1
    │    ├──> Plugin Instance 1
    │    │    ├──> initialize() [Thread 1]
    │    │    └──> enqueue() [Thread 1]
    │    │
    │    └──> Plugin Instance 1 (same)
    │         └──> enqueue() [Thread 1]
    │
    └──> ExecutionContext 2
         ├──> Plugin Instance 2 (separate)
         │    ├──> initialize() [Thread 2]
         │    └──> enqueue() [Thread 2]
         │
         └──> Plugin Instance 2 (same)
              └──> enqueue() [Thread 2]

Note: Each execution context gets its own plugin instance
      Each instance calls initialize() once
      Resources are NOT shared between instances
```

---

## Summary

### Key Takeaways

1. **configurePlugin()** is called multiple times → Store params only
2. **initialize()** is called once → Build graph here
3. **enqueue()** is called many times → Execute pre-built graph
4. **terminate()** is called once → Clean up resources

### Performance Impact

- **Before**: 100ms overhead per shape change
- **After**: 0.01ms overhead per shape change
- **Speedup**: 10,000x for configuration overhead!

### Remember

> "Build once, execute many times"
> 
> The cuDNN graph should be built in `initialize()` and reused
> in every `enqueue()` call, regardless of shape changes.
