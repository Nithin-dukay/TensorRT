# Implementation Guide: Fix for Issue #4654

## 🎯 Goal
Prevent CUDNN graph from being rebuilt on every inference by implementing conditional initialization in `configurePlugin()`.

## ⚡ Quick Implementation (Copy-Paste Ready)

### Step 1: Add to Your Plugin Class Header

```cpp
class SdpaCudnn {
private:
    // ADD THESE THREE MEMBERS:
    
    // 1. Initialization flag
    bool is_graph_initialized_;
    
    // 2. Shape configuration structure
    struct ShapeConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
    };
    
    // 3. Current shape cache
    ShapeConfig current_shape_config_;
    
    // ADD THIS METHOD:
    void initializeGraph(const ShapeConfig& config);
};
```

### Step 2: Initialize in Constructor

```cpp
SdpaCudnn::SdpaCudnn(/* your params */)
    : /* your initializers */
    , is_graph_initialized_(false)  // ADD THIS
    , current_shape_config_{}        // ADD THIS
{
    // your constructor code
}
```

### Step 3: Replace Your configurePlugin() Implementation

```cpp
void SdpaCudnn::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* inputDesc,
    int32_t nbInputs,
    const nvinfer1::DynamicPluginTensorDesc* out,
    int32_t nbOutputs) noexcept 
{
    // Extract shape information (YOUR EXISTING CODE)
    std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
    std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
    std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

    // Create shape configuration
    ShapeConfig new_config;
    new_config.b = q_shape[0];
    new_config.h_q = q_shape[1];
    new_config.h_k = k_shape[1];
    new_config.h_v = v_shape[1];
    new_config.s_q = q_shape[2];
    new_config.s_kv = k_shape[2];
    new_config.d_qk = q_shape[3];
    new_config.d_v = v_shape[3];

    // ============================================================
    // KEY FIX: Only initialize when necessary
    // ============================================================
    if (!is_graph_initialized_ || new_config != current_shape_config_) {
        initializeGraph(new_config);
        current_shape_config_ = new_config;
        is_graph_initialized_ = true;
    }
    // else: Skip expensive rebuild!
}
```

### Step 4: Create initializeGraph() Method

```cpp
void SdpaCudnn::initializeGraph(const ShapeConfig& config) {
    // Calculate attention scale
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(config.d_qk));
    
    // Create CUDNN handle if needed
    if (cudnn_handle_ptr_ == nullptr) {
        cudnn_handle_ptr_ = create_cudnn_handle();
    }

    // Build the graph (YOUR EXISTING CODE)
    graph_ptr_ = create_sdpa_forward_graph(
        config.b, config.h_q, config.h_k, config.h_v,
        config.s_q, config.s_kv, config.d_qk, config.d_v,
        attn_scale, true
    );
    
    if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
        LFATAL("Graph build failed.");
    }

    // Allocate/reallocate output tensor
    size_t new_o_tensor_sz = config.b * config.h_q * config.s_q * config.d_v * sizeof(half);
    
    if (o_tensor_ptr_ != nullptr && new_o_tensor_sz != o_tensor_sz_) {
        CUDA_CHECK(cudaFree(o_tensor_ptr_));
        o_tensor_ptr_ = nullptr;
    }
    
    if (o_tensor_ptr_ == nullptr) {
        o_tensor_sz_ = new_o_tensor_sz;
        CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
    }
}
```

### Step 5: (Optional) Remove Unnecessary Sync from enqueue()

```cpp
int32_t SdpaCudnn::enqueue(...) noexcept {
    // ... your existing code ...
    
    if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
        LFATAL("SDPA CUDNN graph execution failed.");
        return -1;
    }

    // REMOVE THIS LINE (let TensorRT handle synchronization):
    // CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                               o_tensor_ptr_,
                               o_tensor_sz_,
                               cudaMemcpyDeviceToDevice,
                               stream));
    return 0;
}
```

## ✅ Verification

### Add Logging (Temporary)

```cpp
void SdpaCudnn::initializeGraph(const ShapeConfig& config) {
    std::cout << "[SDPA] Building graph for shape: b=" << config.b 
              << " h_q=" << config.h_q << " s_q=" << config.s_q 
              << " d_qk=" << config.d_qk << std::endl;
    
    // ... rest of initialization
}

void SdpaCudnn::configurePlugin(...) {
    // ... shape extraction ...
    
    if (!is_graph_initialized_ || new_config != current_shape_config_) {
        std::cout << "[SDPA] Initializing graph" << std::endl;
        initializeGraph(new_config);
        current_shape_config_ = new_config;
        is_graph_initialized_ = true;
    } else {
        std::cout << "[SDPA] Skipping graph rebuild (optimization working!)" << std::endl;
    }
}
```

### Expected Output

First inference:
```
[SDPA] Initializing graph
[SDPA] Building graph for shape: b=2 h_q=8 s_q=128 d_qk=64
```

Second inference (same shape):
```
[SDPA] Skipping graph rebuild (optimization working!)
```

Third inference (different shape):
```
[SDPA] Initializing graph
[SDPA] Building graph for shape: b=4 h_q=8 s_q=128 d_qk=64
```

## 📊 Expected Results

### Before Fix
- Graph built: Every inference
- Time per inference: ~105ms (100ms build + 5ms exec)
- 100 inferences: ~10,500ms

### After Fix
- Graph built: Once (or when shape changes)
- Time per inference: ~5ms (0ms build + 5ms exec) after first
- 100 inferences: ~600ms

### Improvement
**17.5x faster** for repeated inferences! 🚀

## 🔍 Troubleshooting

### Problem: Still rebuilding every time
**Check**: Is `operator==` comparing all fields correctly?
```cpp
// Make sure ALL fields are compared:
return b == other.b && h_q == other.h_q && h_k == other.h_k && 
       h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
       d_qk == other.d_qk && d_v == other.d_v;
```

### Problem: Crashes with different shapes
**Check**: Are you reallocating the output tensor?
```cpp
// Must check size and reallocate if needed:
if (o_tensor_ptr_ != nullptr && new_size != o_tensor_sz_) {
    cudaFree(o_tensor_ptr_);
    o_tensor_ptr_ = nullptr;
}
```

### Problem: Memory leaks
**Check**: Are you freeing in destructor?
```cpp
~SdpaCudnn() {
    if (o_tensor_ptr_ != nullptr) {
        cudaFree(o_tensor_ptr_);
        o_tensor_ptr_ = nullptr;
    }
}
```

## 📝 Checklist

- [ ] Added 3 member variables to class
- [ ] Created ShapeConfig struct with operators
- [ ] Initialized flag in constructor
- [ ] Modified configurePlugin() to check before rebuilding
- [ ] Created initializeGraph() method
- [ ] Moved graph building logic to initializeGraph()
- [ ] Moved tensor allocation to initializeGraph()
- [ ] Removed cudaStreamSynchronize from enqueue()
- [ ] Added temporary logging
- [ ] Tested with same shape (should skip)
- [ ] Tested with different shapes (should rebuild)
- [ ] Measured performance improvement
- [ ] Removed temporary logging
- [ ] Checked for memory leaks

## 🎓 What This Does

1. **First call**: Builds graph, sets flag, saves shape
2. **Subsequent calls (same shape)**: Skips rebuild ✓
3. **Subsequent calls (different shape)**: Rebuilds graph ✓

## 📚 More Information

- **Complete documentation**: See `ISSUE_4654_INDEX.md`
- **Detailed explanation**: See `ISSUE_4654_SOLUTION.md`
- **Visual diagrams**: See `ISSUE_4654_DIAGRAM.md`
- **Full example code**: See `sdpa_plugin_example.cpp`

## 🚀 Summary

**Changes**: ~50 lines of code  
**Time to implement**: 15-30 minutes  
**Performance gain**: 2-20x faster  
**Risk**: Very low (minimal changes)  
**Compatibility**: No impact  

This is a **simple, effective fix** that dramatically improves performance with minimal code changes!
