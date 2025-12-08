# TensorRT Plugin Best Practices: Handling configurePlugin() Correctly

## Understanding the Plugin Lifecycle

### Phase 1: Engine Build Time (IBuilder)
```
1. Plugin Constructor
2. initialize()
3. configurePlugin() - called multiple times with min/opt/max dimensions
4. getWorkspaceSize()
5. [Profiling/Timing occurs]
6. serialize()
```

### Phase 2: Engine Runtime (IExecutionContext)
```
1. Deserialize Constructor
2. initialize()
3. configurePlugin() - called when dimensions change
4. enqueue() - called for each inference
5. [On dimension change: configurePlugin() called again]
6. terminate()
7. destroy()
```

## Common Misconceptions

### ❌ WRONG: Assuming configurePlugin() is called only once
```cpp
void MyPlugin::configurePlugin(...) {
    // This will be called MANY times!
    expensiveGraphBuild();  // BAD: Rebuilds every time
}
```

### ✅ CORRECT: Cache and check before rebuilding
```cpp
void MyPlugin::configurePlugin(...) {
    if (is_configured_ && dimensions_unchanged) {
        return;  // Reuse existing configuration
    }
    expensiveGraphBuild();  // Only rebuild when needed
    is_configured_ = true;
}
```

## Best Practices

### 1. Use initialize() for One-Time Setup
```cpp
int32_t MyPlugin::initialize() noexcept {
    // Create handles, load weights, etc.
    cudnn_handle_ = createCudnnHandle();
    cublas_handle_ = createCublasHandle();
    
    // Load static resources
    loadWeights();
    
    return 0;
}
```

### 2. Implement Dimension Caching in configurePlugin()
```cpp
void MyPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in, int32_t nbInputs,
    const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {
    
    // Extract dimensions
    auto new_dims = extractDimensions(in);
    
    // Check for wildcards (build phase)
    if (hasWildcards(new_dims)) {
        return;  // Skip configuration during build phase
    }
    
    // Check if reconfiguration needed
    if (is_configured_ && cached_dims_ == new_dims) {
        return;  // Reuse existing configuration
    }
    
    // Rebuild only when necessary
    buildComputeGraph(new_dims);
    allocateBuffers(new_dims);
    
    cached_dims_ = new_dims;
    is_configured_ = true;
}
```

### 3. Proper Resource Management in terminate()
```cpp
void MyPlugin::terminate() noexcept {
    // Free GPU memory
    if (device_buffer_) {
        cudaFree(device_buffer_);
        device_buffer_ = nullptr;
    }
    
    // Reset shared pointers
    graph_.reset();
    handle_.reset();
    
    // Reset state
    is_configured_ = false;
}
```

### 4. Handle Wildcards Correctly
```cpp
bool hasWildcards(const Dims& dims) {
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return true;  // Wildcard dimension
        }
    }
    return false;
}
```

### 5. Avoid Synchronization in enqueue()
```cpp
int32_t MyPlugin::enqueue(..., cudaStream_t stream) noexcept {
    // Execute kernel
    myKernel<<<grid, block, 0, stream>>>(...);
    
    // ❌ DON'T DO THIS:
    // cudaStreamSynchronize(stream);  // TensorRT manages this!
    
    // ✅ DO THIS:
    return 0;  // Let TensorRT handle synchronization
}
```

### 6. Clone Without Copying Runtime State
```cpp
IPluginV2DynamicExt* MyPlugin::clone() const noexcept {
    auto* plugin = new MyPlugin(serializable_params_);
    plugin->setPluginNamespace(namespace_.c_str());
    
    // ❌ DON'T copy runtime state:
    // plugin->graph_ = graph_;  // Will be recreated
    // plugin->handle_ = handle_;  // Will be recreated
    
    // ✅ DO copy serializable configuration:
    plugin->config_params_ = config_params_;
    
    return plugin;
}
```

## Performance Optimization Patterns

### Pattern 1: Lazy Initialization
```cpp
void MyPlugin::configurePlugin(...) {
    if (!handle_) {
        handle_ = createHandle();  // Create on first use
    }
    
    if (dimensions_changed) {
        rebuildGraph();
    }
}
```

### Pattern 2: Buffer Reuse
```cpp
void MyPlugin::allocateBuffer(size_t new_size) {
    if (buffer_size_ >= new_size) {
        return;  // Reuse existing buffer
    }
    
    // Only reallocate if needed
    if (buffer_) {
        cudaFree(buffer_);
    }
    cudaMalloc(&buffer_, new_size);
    buffer_size_ = new_size;
}
```

### Pattern 3: Graph Caching with Hash Map
```cpp
class MyPlugin {
private:
    struct DimKey {
        std::vector<int64_t> dims;
        bool operator==(const DimKey& other) const;
        size_t hash() const;
    };
    
    std::unordered_map<DimKey, GraphPtr> graph_cache_;
    
    void configurePlugin(...) {
        auto key = makeDimKey(in);
        
        if (graph_cache_.find(key) != graph_cache_.end()) {
            current_graph_ = graph_cache_[key];
            return;
        }
        
        auto graph = buildGraph(key);
        graph_cache_[key] = graph;
        current_graph_ = graph;
    }
};
```

## Debugging Tips

### 1. Add Logging to Track Calls
```cpp
void MyPlugin::configurePlugin(...) {
    static int call_count = 0;
    printf("[configurePlugin] Call #%d, dims=[%d,%d,%d,%d]\n",
           ++call_count, dims.d[0], dims.d[1], dims.d[2], dims.d[3]);
    
    // Your implementation...
}
```

### 2. Validate State Transitions
```cpp
int32_t MyPlugin::enqueue(...) {
    if (!is_configured_) {
        logError("enqueue() called before configurePlugin()");
        return -1;
    }
    
    if (!graph_) {
        logError("Graph not initialized");
        return -1;
    }
    
    // Execute...
}
```

### 3. Use Environment Variables for Debug Mode
```cpp
MyPlugin::MyPlugin() {
    debug_mode_ = (getenv("TENSORRT_PLUGIN_DEBUG") != nullptr);
}

void MyPlugin::configurePlugin(...) {
    if (debug_mode_) {
        printf("Dimensions: b=%ld, h=%ld, s=%ld, d=%ld\n", ...);
        printf("Rebuilding graph: %s\n", needs_rebuild ? "yes" : "no");
    }
}
```

## Common Pitfalls and Solutions

| Pitfall | Problem | Solution |
|---------|---------|----------|
| Rebuilding graph every time | Performance degradation | Cache dimensions and check before rebuild |
| Not handling wildcards | Crashes during build | Check for dims.d[i] <= 0 and skip |
| Synchronizing in enqueue() | Reduced throughput | Remove cudaStreamSynchronize() |
| Copying runtime state in clone() | Memory leaks, crashes | Only copy serializable parameters |
| Not validating state | Silent failures | Add assertions and error checks |
| Memory leaks | GPU OOM | Properly free resources in terminate() |

## Testing Checklist

- [ ] Test with fixed batch size
- [ ] Test with dynamic batch sizes
- [ ] Test with multiple optimization profiles
- [ ] Test with setInputShape() calls
- [ ] Profile memory usage (nvidia-smi, nsys)
- [ ] Benchmark inference latency
- [ ] Test engine serialization/deserialization
- [ ] Test with multiple execution contexts
- [ ] Verify no memory leaks (cuda-memcheck)
- [ ] Test error handling paths

## Performance Metrics to Track

```cpp
class PluginProfiler {
    std::chrono::high_resolution_clock::time_point start_;
    int configure_count_ = 0;
    int enqueue_count_ = 0;
    
public:
    void onConfigureStart() {
        configure_count_++;
        start_ = std::chrono::high_resolution_clock::now();
    }
    
    void onConfigureEnd() {
        auto duration = std::chrono::high_resolution_clock::now() - start_;
        printf("configurePlugin took %ld us (call #%d)\n",
               std::chrono::duration_cast<std::chrono::microseconds>(duration).count(),
               configure_count_);
    }
    
    void printStats() {
        printf("Total configurePlugin calls: %d\n", configure_count_);
        printf("Total enqueue calls: %d\n", enqueue_count_);
        printf("Ratio: %.2f enqueues per configure\n",
               (float)enqueue_count_ / configure_count_);
    }
};
```

## Expected Behavior

### Good Plugin (Optimized)
```
[Build Phase]
configurePlugin() called 3 times (min/opt/max)
  - Skipped (wildcards present)

[First Inference]
configurePlugin() called 1 time
  - Graph built (100ms)
enqueue() called 1 time (5ms)

[Subsequent Inferences]
enqueue() called 1000 times (5ms each)
Total time: 5000ms

Efficiency: 99.8% (5000ms / 5100ms)
```

### Bad Plugin (Unoptimized)
```
[Build Phase]
configurePlugin() called 3 times
  - Graph built 3 times (300ms)

[Inferences]
configurePlugin() called 1000 times
  - Graph rebuilt 1000 times (100,000ms)
enqueue() called 1000 times (5ms each)
Total time: 105,000ms

Efficiency: 4.8% (5000ms / 105,000ms)
```

## Migration Guide: IPluginV2 → IPluginV3

For new plugins, consider using IPluginV3 which provides:
- Better separation of build and runtime phases
- Explicit capability system
- Improved resource management
- Better error handling

```cpp
// IPluginV3 has separate interfaces for build and runtime
class MyPluginV3 : public IPluginV3,
                   public IPluginV3OneCore,
                   public IPluginV3OneBuild,
                   public IPluginV3OneRuntime {
    // Build phase methods
    int32_t configurePlugin(...) override {
        // Only called during build
    }
    
    // Runtime phase methods
    int32_t enqueue(...) override {
        // Only called during execution
    }
};
```

## References

- TensorRT Plugin API: `include/NvInferRuntime.h`
- TensorRT Developer Guide: Plugin chapter
- Sample plugins: `plugin/` directory
- Best practices: `CODING-GUIDELINES.md`

## Summary

The key insight is that **configurePlugin() is designed to be called multiple times**. Your plugin must:

1. ✅ Cache configuration state
2. ✅ Check if reconfiguration is needed
3. ✅ Handle wildcard dimensions
4. ✅ Only rebuild when dimensions change
5. ✅ Use initialize() for one-time setup
6. ✅ Clean up properly in terminate()

Following these patterns will ensure your plugin performs optimally in production environments.
