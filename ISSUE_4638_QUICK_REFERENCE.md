# Quick Reference: Fix for cuModuleLoadData Illegal Address Error

## The Problem
```cpp
// ❌ WRONG - This will occasionally fail with CUDA_ERROR_ILLEGAL_ADDRESS
FaPlugin::FaPlugin(std::string asset_prefix)
{
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize();
    
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    cuModuleLoadData(&mod, ptx.c_str());  // FAILS!
}
```

## The Fix (Choose One)

### Option 1: Two-Line Fix (Simplest)
```cpp
// ✅ CORRECT - Add these 2 lines before cuModuleLoadData
FaPlugin::FaPlugin(std::string asset_prefix)
{
    cudaGetDevice(&device_id_);
    
    cudaFree(0);  // Force context creation
    cuInit(0);    // Initialize Driver API
    
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    cuModuleLoadData(&mod, ptx.c_str());  // Now works!
}
```

### Option 2: Using CUDADriverWrapper (Recommended)
```cpp
// ✅ CORRECT - Use the framework helper
FaPlugin::FaPlugin(std::string asset_prefix)
{
    cudaGetDevice(&device_id_);
    
    nvinfer1::CUDADriverWrapper wrapper;
    wrapper.ensureContextForDevice(device_id_);
    
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    wrapper.cuModuleLoadData(&mod, ptx.c_str());  // Now works!
}
```

## Why This Happens

- **CUDA Runtime API** (`cuda*` functions) auto-initializes
- **CUDA Driver API** (`cu*` functions) requires manual initialization
- `cuModuleLoadData` is a Driver API function
- Without initialization, you get `CUDA_ERROR_ILLEGAL_ADDRESS`

## When to Apply This Fix

Apply this fix if your plugin uses ANY of these functions:
- `cuModuleLoadData`
- `cuModuleLoadDataEx`
- `cuModuleLoad`
- `cuModuleGetFunction`
- Any other `cu*` Driver API function

## Testing Your Fix

```bash
# Run your plugin creation in a loop
for i in {1..100}; do
    ./your_plugin_test
done

# Or test with multiple threads
# The error should no longer occur
```

## Key Points

1. ✅ `cuInit(0)` is safe to call multiple times
2. ✅ `cudaFree(0)` forces context creation (common idiom)
3. ✅ These operations have minimal overhead
4. ✅ The fix is thread-safe
5. ✅ Works with all CUDA versions

## Need More Details?

See the complete documentation:
- `ISSUE_4638_FIX.md` - Full explanation
- `ISSUE_4638_SOLUTION_SUMMARY.md` - Complete solution
- `ISSUE_4638_EXAMPLE_FIX.cpp` - Code examples
- `ISSUE_4638_TEST.cpp` - Test suite
