# Quick Reference: TensorRT Plugin Lifecycle for Issue #4654

## The Problem
User placed expensive graph construction in `configurePlugin()`, which gets called repeatedly, causing performance issues.

## The Solution
Move one-time initialization to `initialize()` method.

---

## Plugin Lifecycle Methods - Quick Reference

| Method | Called When | Call Frequency | Purpose | What to Do | What NOT to Do |
|--------|-------------|----------------|---------|------------|----------------|
| **configurePlugin()** | Build phase + Runtime (on shape changes) | **Multiple times** | Configure plugin based on input shapes | • Store shape info<br>• Validate formats<br>• Calculate sizes | ❌ Build graphs<br>❌ Allocate GPU memory<br>❌ Expensive operations |
| **initialize()** | After configuration, before first execution | **Once** | One-time setup | • Build graphs<br>• Allocate resources<br>• Create handles | ❌ Nothing - this is where expensive ops go! |
| **enqueue()** | Every inference call | **Many times** | Execute inference | • Run pre-built graph<br>• Fast execution only | ❌ Build/rebuild graphs<br>❌ Allocate memory |
| **terminate()** | Plugin cleanup | **Once** | Free resources | • Free GPU memory<br>• Destroy handles<br>• Cleanup | ❌ Nothing special |

---

## Code Pattern: Before vs After

### ❌ WRONG (Original Code)
```cpp
void configurePlugin(...) {
    // This gets called MULTIPLE times!
    cudnn_handle_ptr_ = create_cudnn_handle();  // ❌ Created repeatedly
    graph_ptr_ = create_sdpa_forward_graph(...); // ❌ Built repeatedly
    graph_ptr_->build(*cudnn_handle_ptr_, ...);  // ❌ EXPENSIVE!
    cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);    // ❌ Memory leak risk
}

int32_t enqueue(...) {
    // Just execute
    graph_ptr_->execute(...);
}
```

### ✅ CORRECT (Fixed Code)
```cpp
void configurePlugin(...) {
    // Store configuration only
    b_ = q_shape[0];
    h_q_ = q_shape[1];
    // ... store other params
    o_tensor_sz_ = b_ * h_q_ * s_q_ * d_v_ * sizeof(__nv_bfloat16);
}

int32_t initialize() {
    // One-time setup - called ONCE
    cudnn_handle_ptr_ = create_cudnn_handle();  // ✅ Created once
    graph_ptr_ = create_sdpa_forward_graph(...); // ✅ Built once
    graph_ptr_->build(*cudnn_handle_ptr_, ...);  // ✅ Expensive but only once!
    cudaMalloc(&o_tensor_ptr_, o_tensor_sz_);    // ✅ Allocated once
    is_initialized_ = true;
}

int32_t enqueue(...) {
    // Fast execution with pre-built graph
    graph_ptr_->execute(...);
}

void terminate() {
    // Cleanup
    cudaFree(o_tensor_ptr_);
    graph_ptr_.reset();
    cudnn_handle_ptr_.reset();
}
```

---

## When configurePlugin() Gets Called

### Build Phase (IBuilder):
- Once per optimization profile
- With kOPT dimensions from profile
- Before any execution

### Runtime Phase (IExecutionContext):
- When batch size changes (implicit batch mode)
- When optimization profile changes (`setOptimizationProfileAsync()`)
- When input shape changes (`setInputShape()`)

**Key Point:** Runtime calls happen during `enqueue()`/`execute()` - this is timing-critical!

---

## Handling Dynamic Shapes

If your plugin needs to support different shapes at runtime:

```cpp
class MyPlugin {
private:
    struct Config {
        int64_t b, h, s, d;
        bool operator==(const Config& other) const { /* compare */ }
    };
    
    Config current_config_;
    Config last_built_config_;
    bool graph_built_;

public:
    void configurePlugin(...) {
        // Store new configuration
        current_config_ = extract_config_from_inputs(...);
    }
    
    int32_t initialize() {
        // Build only if config changed
        if (!graph_built_ || current_config_ != last_built_config_) {
            build_graph(current_config_);
            last_built_config_ = current_config_;
            graph_built_ = true;
        }
        return 0;
    }
};
```

---

## Common Mistakes to Avoid

1. **❌ Building graphs in configurePlugin()**
   - Gets called multiple times
   - Causes performance bottleneck at runtime

2. **❌ Allocating GPU memory in configurePlugin()**
   - Can cause memory leaks
   - Called multiple times

3. **❌ Not tracking initialization state**
   - May rebuild unnecessarily
   - Or fail to rebuild when needed

4. **❌ Assuming configurePlugin() is called once**
   - It's called in both build and runtime phases
   - Can be called multiple times per phase

5. **❌ Doing expensive work in enqueue()**
   - Called for every inference
   - Must be fast

---

## Checklist for Your Plugin

- [ ] Configuration stored in `configurePlugin()`
- [ ] Graph building moved to `initialize()`
- [ ] Resource allocation in `initialize()`
- [ ] Initialization state tracked (bool flag)
- [ ] Resources freed in `terminate()`
- [ ] For dynamic shapes: config comparison implemented
- [ ] No expensive operations in `enqueue()`

---

## Performance Impact

### Before (Incorrect):
```
Time per inference: ~100ms
  - configurePlugin: 50ms (graph rebuild)
  - enqueue: 50ms (execution)
```

### After (Correct):
```
First inference: ~100ms
  - initialize: 50ms (graph build - once!)
  - enqueue: 50ms (execution)

Subsequent inferences: ~50ms
  - enqueue: 50ms (execution only)
```

**Result: 2x speedup after first inference!**

---

## Additional Resources

- **TensorRT Documentation**: `include/NvInferRuntime.h` lines 481-515
- **Example Plugins**: 
  - `plugin/efficientNMSPlugin/efficientNMSPlugin.cpp`
  - `plugin/bertQKVToContextPlugin/qkvToContextPlugin.cpp`
- **cuDNN Frontend**: https://github.com/NVIDIA/cudnn-frontend

---

## Summary

**The Golden Rule:**
- `configurePlugin()` = Configuration (fast, called multiple times)
- `initialize()` = Initialization (expensive, called once)
- `enqueue()` = Execution (fast, called many times)

**Remember:** TensorRT's design is intentional. The plugin lifecycle is optimized for performance when used correctly!
