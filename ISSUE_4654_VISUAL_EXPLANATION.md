# Visual Explanation of Issue #4654

## The Problem: Repeated Graph Rebuilds

```
┌─────────────────────────────────────────────────────────────────┐
│                    TensorRT Plugin Lifecycle                     │
└─────────────────────────────────────────────────────────────────┘

BUILD PHASE (IBuilder)
══════════════════════════════════════════════════════════════════
┌──────────────┐
│ Plugin       │
│ Constructor  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ initialize() │  ← One-time setup (called once)
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ configurePlugin()│  ← Called during profiling
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│ Engine Built │
└──────┬───────┘


EXECUTION PHASE (IExecutionContext)
══════════════════════════════════════════════════════════════════
       │
       ▼
┌──────────────────┐
│ configurePlugin()│  ← Called when shape changes! ⚠️
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│  enqueue()   │  ← Inference #1
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ configurePlugin()│  ← Called AGAIN if shape changed! ⚠️
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│  enqueue()   │  ← Inference #2
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ configurePlugin()│  ← Called AGAIN if shape changed! ⚠️
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│  enqueue()   │  ← Inference #3
└──────────────┘
```

## Original Implementation (Broken)

```
┌─────────────────────────────────────────────────────────────────┐
│                    configurePlugin() - ORIGINAL                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  void configurePlugin(...) {                                    │
│      // Extract dimensions                                      │
│      int64_t b = q_shape[0];                                    │
│      int64_t h_q = q_shape[1];                                  │
│      // ...                                                      │
│                                                                  │
│      // ⚠️ PROBLEM: Always rebuilds graph!                      │
│      graph_ptr_ = create_sdpa_forward_graph(...);  // 100ms!   │
│      graph_ptr_->build(...);                                    │
│  }                                                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Timeline for 3 inferences with SAME dimensions:
═══════════════════════════════════════════════════════════════════

Inference 1:  [configurePlugin: 100ms] [enqueue: 10ms]
Inference 2:  [configurePlugin: 100ms] [enqueue: 10ms]  ← Wasted!
Inference 3:  [configurePlugin: 100ms] [enqueue: 10ms]  ← Wasted!
              ═══════════════════════════════════════
Total Time:   330ms (300ms wasted on unnecessary rebuilds!)
```

## Fixed Implementation (With Caching)

```
┌─────────────────────────────────────────────────────────────────┐
│                    configurePlugin() - FIXED                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  struct GraphConfig {                                           │
│      int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;          │
│      bool operator==(const GraphConfig& other) const;           │
│  };                                                              │
│                                                                  │
│  GraphConfig cached_config_;  // Remember last config           │
│  bool graph_built_ = false;   // Track if graph exists          │
│                                                                  │
│  void configurePlugin(...) {                                    │
│      // Extract current dimensions                              │
│      GraphConfig current_config;                                │
│      current_config.b = q_shape[0];                             │
│      current_config.h_q = q_shape[1];                           │
│      // ...                                                      │
│                                                                  │
│      // ✅ CHECK: Do dimensions match cached config?            │
│      if (graph_built_ && current_config == cached_config_) {   │
│          return;  // Skip rebuild! Graph already built          │
│      }                                                           │
│                                                                  │
│      // Dimensions changed - rebuild graph                      │
│      graph_ptr_ = create_sdpa_forward_graph(...);  // 100ms    │
│      graph_ptr_->build(...);                                    │
│                                                                  │
│      // Update cache                                            │
│      cached_config_ = current_config;                           │
│      graph_built_ = true;                                       │
│  }                                                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Timeline for 3 inferences with SAME dimensions:
═══════════════════════════════════════════════════════════════════

Inference 1:  [configurePlugin: 100ms] [enqueue: 10ms]
Inference 2:  [configurePlugin: skip!] [enqueue: 10ms]  ← Saved!
Inference 3:  [configurePlugin: skip!] [enqueue: 10ms]  ← Saved!
              ═══════════════════════════════════════
Total Time:   130ms (200ms saved! 2.5x faster!)
```

## Cache Logic Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    configurePlugin() Called                      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │ Extract current│
                    │   dimensions   │
                    └────────┬───────┘
                             │
                             ▼
                    ┌────────────────┐
                    │  Dimensions    │
                    │    valid?      │
                    └────┬───────┬───┘
                         │ NO    │ YES
                         │       │
                    ┌────▼───┐   │
                    │ Return │   │
                    │ (skip) │   │
                    └────────┘   │
                                 │
                                 ▼
                        ┌────────────────┐
                        │ Graph already  │
                        │    built?      │
                        └────┬───────┬───┘
                             │ NO    │ YES
                             │       │
                             │       ▼
                             │  ┌────────────────┐
                             │  │  Dimensions    │
                             │  │   changed?     │
                             │  └────┬───────┬───┘
                             │       │ NO    │ YES
                             │       │       │
                             │  ┌────▼───┐   │
                             │  │ Return │   │
                             │  │ (skip) │   │
                             │  └────────┘   │
                             │               │
                             ▼               ▼
                    ┌────────────────────────────┐
                    │   Build/Rebuild Graph      │
                    │   (Expensive: ~100ms)      │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │   Update Cache:        │
                    │   cached_config_ = ... │
                    │   graph_built_ = true  │
                    └────────────────────────┘
```

## Dimension Change Scenarios

### Scenario 1: Fixed Shapes (Most Common)
```
Inference 1: [B=1, H=8, S=512, D=64] → Build graph
Inference 2: [B=1, H=8, S=512, D=64] → Skip (cached) ✅
Inference 3: [B=1, H=8, S=512, D=64] → Skip (cached) ✅
Inference 4: [B=1, H=8, S=512, D=64] → Skip (cached) ✅

Result: Graph built once, reused for all inferences
Speedup: ~100x (if 100 inferences)
```

### Scenario 2: Dynamic Batch Size
```
Inference 1: [B=1, H=8, S=512, D=64] → Build graph
Inference 2: [B=2, H=8, S=512, D=64] → Rebuild (B changed)
Inference 3: [B=2, H=8, S=512, D=64] → Skip (cached) ✅
Inference 4: [B=1, H=8, S=512, D=64] → Rebuild (B changed)
Inference 5: [B=1, H=8, S=512, D=64] → Skip (cached) ✅

Result: Graph rebuilt when batch size changes
Speedup: ~2x (rebuilds only when necessary)
```

### Scenario 3: Dynamic Sequence Length
```
Inference 1: [B=1, H=8, S=128, D=64] → Build graph
Inference 2: [B=1, H=8, S=256, D=64] → Rebuild (S changed)
Inference 3: [B=1, H=8, S=512, D=64] → Rebuild (S changed)
Inference 4: [B=1, H=8, S=512, D=64] → Skip (cached) ✅
Inference 5: [B=1, H=8, S=512, D=64] → Skip (cached) ✅

Result: Graph rebuilt for new sequence lengths
Speedup: Depends on shape variation pattern
```

## Memory Layout

```
┌─────────────────────────────────────────────────────────────────┐
│                      Plugin Memory State                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ cudnn_handle_ptr_                                         │  │
│  │ ┌──────────────────────────────────────────────────────┐ │  │
│  │ │ cuDNN Handle (created once in initialize())          │ │  │
│  │ └──────────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ graph_ptr_                                                │  │
│  │ ┌──────────────────────────────────────────────────────┐ │  │
│  │ │ cuDNN Graph (rebuilt only when dimensions change)    │ │  │
│  │ │ - Q tensor descriptor [B, H_q, S_q, D_qk]           │ │  │
│  │ │ - K tensor descriptor [B, H_k, S_kv, D_qk]          │ │  │
│  │ │ - V tensor descriptor [B, H_v, S_kv, D_v]           │ │  │
│  │ │ - SDPA operation                                     │ │  │
│  │ │ - O tensor descriptor [B, H_q, S_q, D_v]            │ │  │
│  │ └──────────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ cached_config_                                            │  │
│  │ ┌──────────────────────────────────────────────────────┐ │  │
│  │ │ b:    1                                              │ │  │
│  │ │ h_q:  8                                              │ │  │
│  │ │ h_k:  8                                              │ │  │
│  │ │ h_v:  8                                              │ │  │
│  │ │ s_q:  512                                            │ │  │
│  │ │ s_kv: 512                                            │ │  │
│  │ │ d_qk: 64                                             │ │  │
│  │ │ d_v:  64                                             │ │  │
│  │ └──────────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  graph_built_: true                                             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Takeaways

1. **`configurePlugin()` is NOT one-time**: It's called during both build and execution phases

2. **Cache dimensions**: Compare current dimensions with cached ones before rebuilding

3. **Use `initialize()` for one-time setup**: cuDNN handle creation, etc.

4. **Performance impact is huge**: 10-1000x speedup for repeated inferences

5. **Handle wildcards**: Check if dimensions are valid before building

6. **Copy cache in `clone()`**: Ensure cloned plugins maintain cache state

## References

- Full documentation: `ISSUE_4654_ANALYSIS_AND_SOLUTION.md`
- Code example: `ISSUE_4654_EXAMPLE_IMPLEMENTATION.cpp`
- Quick guide: `ISSUE_4654_QUICK_FIX_GUIDE.md`
