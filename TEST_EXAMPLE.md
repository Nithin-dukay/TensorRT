# Testing the tacticDRAM Fix for Issue #4663

## Prerequisites

1. Build TensorRT OSS with the applied patch
2. Have a model ready for testing (ONNX or TensorRT checkpoint)
3. Know your GPU's total VRAM and how much is reserved by the system

## Test Scenarios

### Scenario 1: Basic Functionality Test

Test that the `--memPoolSize=tacticDRAM:<size>` option is accepted and works correctly.

```bash
# Build an engine with tacticDRAM limit of 8GB
trtexec --onnx=model.onnx \
        --saveEngine=engine.trt \
        --memPoolSize=tacticDRAM:8000 \
        --verbose
```

**Expected Result**: 
- Command executes without errors
- Engine builds successfully
- No "Unknown memory pool" error

### Scenario 2: Original Issue Reproduction (Windows+WSL)

Reproduce the original issue scenario with RTX 5070 (12GB VRAM) on Windows+WSL.

**Without the fix** (would fail):
```bash
trtllm-build \
  --checkpoint_dir /path/to/checkpoint \
  --output_dir /path/to/output \
  --max_batch_size 1 \
  --max_input_len 1024 \
  --max_seq_len 1024
```

**With the fix** (should succeed):
```bash
trtllm-build \
  --checkpoint_dir /path/to/checkpoint \
  --output_dir /path/to/output \
  --max_batch_size 1 \
  --max_input_len 1024 \
  --max_seq_len 1024 \
  --memPoolSize=tacticDRAM:10000
```

**Expected Result**:
- No OutOfMemory error
- Engine builds successfully
- Memory allocation stays within the specified limit

### Scenario 3: Multiple Memory Pool Limits

Test combining tacticDRAM with other memory pool limits.

```bash
trtexec --onnx=model.onnx \
        --saveEngine=engine.trt \
        --memPoolSize=workspace:4096,tacticDRAM:8000,tacticSharedMem:48 \
        --verbose
```

**Expected Result**:
- All memory pool limits are applied correctly
- No conflicts between different pool settings

### Scenario 4: Help Text Verification

Verify that the help text includes tacticDRAM.

```bash
trtexec --help | grep -A 5 "memPoolSize"
```

**Expected Output** should include:
```
pool ::= "workspace"|"dlaSRAM"|"dlaLocalDRAM"|"dlaGlobalDRAM"|"tacticSharedMem"|"tacticDRAM"
```

### Scenario 5: Memory Pool Display

Verify that tacticDRAM is displayed in the build configuration output.

```bash
trtexec --onnx=model.onnx \
        --saveEngine=engine.trt \
        --memPoolSize=tacticDRAM:8000 \
        --verbose 2>&1 | grep -i "memory pool"
```

**Expected Output** should include:
```
Memory Pools: workspace: default, dlaSRAM: default, dlaLocalDRAM: default, dlaGlobalDRAM: default, tacticSharedMem: default, tacticDRAM: 8000 MiB
```

### Scenario 6: Edge Cases

#### Test with 0 value:
```bash
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:0
```
**Expected**: Should accept 0 as a valid value (though not practical)

#### Test with very large value:
```bash
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:100000
```
**Expected**: Should accept the value (may fail later if exceeds available memory)

#### Test with decimal value:
```bash
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:8192.5
```
**Expected**: Should accept and round down to nearest integer bytes

#### Test with unit suffixes:
```bash
# Using G suffix for GB
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:8G

# Using K suffix for KB
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:8388608K
```
**Expected**: Should parse unit suffixes correctly

## Validation Checklist

- [ ] `--memPoolSize=tacticDRAM:<size>` option is accepted without errors
- [ ] Engine builds successfully with tacticDRAM limit
- [ ] Memory allocation respects the specified limit
- [ ] No OutOfMemory errors when limit accounts for reserved memory
- [ ] Help text includes tacticDRAM in the pool options
- [ ] Build configuration output displays tacticDRAM value
- [ ] Works in combination with other memory pool limits
- [ ] Handles edge cases (0, large values, decimals, unit suffixes)
- [ ] Default behavior (without tacticDRAM) remains unchanged
- [ ] Works on Linux, Windows, and WSL

## Calculating Appropriate tacticDRAM Value

To determine the right tacticDRAM value for your system:

1. **Check total GPU VRAM**:
   ```bash
   nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits
   ```

2. **Check currently used VRAM**:
   ```bash
   nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
   ```

3. **Calculate available VRAM**:
   ```
   Available = Total - Used - Safety Margin
   ```
   
   Recommended safety margin: 1-2GB for system/display

4. **Set tacticDRAM**:
   ```bash
   --memPoolSize=tacticDRAM:<available_in_MB>
   ```

### Example Calculation for RTX 5070 (12GB) on Windows+WSL:
- Total VRAM: 12288 MB
- System reserved: ~1500 MB
- Safety margin: 500 MB
- Available: 12288 - 1500 - 500 = 10288 MB
- **Recommended setting**: `--memPoolSize=tacticDRAM:10000`

## Troubleshooting

### Issue: "Unknown memory pool: tacticDRAM"
**Solution**: The fix has not been applied or the binary was not rebuilt with the changes.

### Issue: Still getting OutOfMemory errors
**Solution**: 
1. Check if the tacticDRAM value is too high
2. Reduce the value further to account for more reserved memory
3. Check other memory pools (workspace, etc.) are not consuming too much

### Issue: Build is slower with tacticDRAM limit
**Explanation**: This is expected. Limiting TACTIC_DRAM restricts the optimizer's ability to test all tactics, which may result in longer build times or slightly less optimal engines. This is a trade-off for preventing OOM errors.

## Performance Considerations

- **Build Time**: May increase slightly due to memory constraints
- **Engine Performance**: Should be minimal impact if tacticDRAM is set reasonably
- **Memory Usage**: Will stay within specified limits during build

## Reporting Results

When reporting test results, please include:
1. GPU model and total VRAM
2. Operating system (Linux/Windows/WSL)
3. TensorRT version
4. Model being tested
5. tacticDRAM value used
6. Success/failure status
7. Any error messages
8. Build time comparison (with/without limit)

## Example Test Report

```
GPU: NVIDIA RTX 5070 (12GB)
OS: Windows 11 + WSL2
TensorRT: 10.13.3.9
Model: Kunoichi-DPO-v2-7B
tacticDRAM: 10000 MB
Status: ✓ SUCCESS
Build Time: 15 minutes (vs 12 minutes without limit)
Notes: No OOM errors, engine builds successfully
```
