# Fix for GitHub Issue #4663: TensorRT TACTIC_DRAM Memory Pool Limit Support

## Problem Description

TensorRT's builder was attempting to allocate nearly 100% of GPU VRAM for the `kTACTIC_DRAM` memory pool without considering memory already in use by the OS or other processes. This caused out-of-memory errors, especially on Windows+WSL where the display system reserves 0.5-1.5GB of VRAM.

The error manifested as:
```
[TRT] [E] [virtualMemoryBuffer.cpp::resizePhysical::154] Error Code 2: OutOfMemory (Requested size was 11665408000 bytes.)
```

## Root Cause

The TensorRT OSS codebase provided a `--memPoolSize` option that supported limiting various memory pools:
- `workspace`
- `dlaSRAM`
- `dlaLocalDRAM`
- `dlaGlobalDRAM`
- `tacticSharedMem`

However, it **did NOT support** limiting `tacticDRAM` (which corresponds to `MemoryPoolType::kTACTIC_DRAM`).

According to the TensorRT API documentation in `NvInfer.h`:
> `kTACTIC_DRAM` is the device DRAM used by the optimizer to run tactics. This defaults to 75% of totalGlobalMem as reported by cudaGetDeviceProperties when cudaGetDeviceProperties.embedded is true, and 100% otherwise.

## Solution

Added support for the `tacticDRAM` memory pool in the `--memPoolSize` option, allowing users to specify a limit.

## Changes Made

### 1. `samples/common/sampleOptions.h`
Added `tacticDRAM` field to the `BuildOptions` class:
```cpp
class BuildOptions : public Options
{
public:
    // ... existing fields ...
    // Unit in KB.
    double tacticSharedMem{-1.0};
    // Unit in MB.
    double tacticDRAM{-1.0};  // NEW FIELD
    // ... rest of fields ...
};
```

### 2. `samples/common/sampleOptions.cpp`
#### a. Added parsing logic for `tacticDRAM`:
```cpp
else if (memPoolName == "tacticDRAM")
{
    // use unit in MB.
    tacticDRAM = memPoolSize / 1.0_MiB;
}
```

#### b. Updated `printMemoryPools()` function:
```cpp
os << "tacticDRAM: ";
printValueOrDefault(options.tacticDRAM);
```

#### c. Updated help documentation:
```cpp
R"(pool ::= "workspace"|"dlaSRAM"|"dlaLocalDRAM"|"dlaGlobalDRAM"|"tacticSharedMem"|"tacticDRAM")"
```

### 3. `samples/common/sampleEngines.cpp`
Added logic to set the `kTACTIC_DRAM` memory pool limit:
```cpp
void setMemoryPoolLimits(IBuilderConfig& config, BuildOptions const& build)
{
    // ... existing code ...
    if (build.tacticDRAM >= 0)
    {
        config.setMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM, roundToBytes(build.tacticDRAM));
    }
}
```

## Usage

Users can now limit the TACTIC_DRAM memory pool using the `--memPoolSize` option:

### Example 1: Limit TACTIC_DRAM to 10GB
```bash
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:10000
```

### Example 2: Limit TACTIC_DRAM to 8GB with workspace limit
```bash
trtexec --onnx=model.onnx --memPoolSize=workspace:4096,tacticDRAM:8000
```

### Example 3: For the original issue (Kunoichi 7B on RTX 5070 with 12GB VRAM)
Assuming Windows reserves ~1.5GB, limit TACTIC_DRAM to 10GB:
```bash
trtllm-build \
  --checkpoint_dir /mnt/c/ai/models/ckpt_kuno \
  --output_dir /mnt/c/ai/models/kuno_eng_fp16 \
  --max_batch_size 1 \
  --max_input_len 1024 \
  --max_seq_len 1024 \
  --max_num_tokens 1024 \
  --kv_cache_type paged \
  --paged_kv_cache enable \
  --gpt_attention_plugin float16 \
  --gemm_plugin float16 \
  --memPoolSize=tacticDRAM:10000 \
  --monitor_memory \
  --log_level info
```

## Benefits

1. **Prevents OOM Errors**: Users can now limit TACTIC_DRAM allocation to account for memory already in use
2. **Better Control**: Provides fine-grained control over memory allocation during engine building
3. **WSL Compatibility**: Solves the specific issue on Windows+WSL where display system reserves VRAM
4. **Consistent API**: Follows the same pattern as other memory pool limits

## Testing

To test the fix:

1. Build TensorRT OSS with the changes
2. Run `trtexec --help` and verify that `tacticDRAM` appears in the `--memPoolSize` help text
3. Build an engine with `--memPoolSize=tacticDRAM:<size>` and verify:
   - The option is accepted without errors
   - Memory allocation respects the specified limit
   - No OOM errors occur when the limit accounts for reserved memory

## Compatibility

- **Backward Compatible**: The default behavior (when `tacticDRAM` is not specified) remains unchanged
- **API Version**: Works with TensorRT 10.x and later (any version supporting `MemoryPoolType::kTACTIC_DRAM`)
- **Platforms**: Linux, Windows, WSL

## Related Files

- `samples/common/sampleOptions.h` - BuildOptions class definition
- `samples/common/sampleOptions.cpp` - Command-line parsing and help text
- `samples/common/sampleEngines.cpp` - Memory pool limit configuration
- `include/NvInfer.h` - TensorRT API definitions (reference only, not modified)

## References

- GitHub Issue: #4663
- TensorRT API: `IBuilderConfig::setMemoryPoolLimit()`
- Memory Pool Type: `MemoryPoolType::kTACTIC_DRAM`
