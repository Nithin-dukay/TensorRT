import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # initializes CUDA driver and context
import time

class HostDeviceMem(object):
    '''
    Helper class to record host-device memory pointer pairs
    '''
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem

# Define constants for input dimensions
hidden_dim, style_dim = 512, 128
min_time_dim, max_time_dim, opt_time_dim = 28, 1106, 56

# Define dynamic shapes for the inputs
min_shape = {
    'asr': (1, hidden_dim, min_time_dim),
    'f0': (1, min_time_dim * 2),
    'n': (1, min_time_dim * 2),
    'ref': (1, style_dim)
}
opt_shape = {
    'asr': (1, hidden_dim, opt_time_dim),
    'f0': (1, opt_time_dim * 2),
    'n': (1, opt_time_dim * 2),
    'ref': (1, style_dim)
}
max_shape = {
    'asr': (1, hidden_dim, max_time_dim),
    'f0': (1, max_time_dim * 2),
    'n': (1, max_time_dim * 2),
    'ref': (1, style_dim)
}

# Create random example inputs matching optimal shape
asr = torch.randn(opt_shape['asr']).numpy()
f0 = torch.randn(opt_shape['f0']).numpy()
n = torch.randn(opt_shape['n']).numpy()
ref = torch.randn(opt_shape['ref']).numpy()

logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)

with open("sample.engine", "rb") as f:
    serialized_engine = f.read()

engine = runtime.deserialize_cuda_engine(serialized_engine)
context = engine.create_execution_context()
stream = cuda.Stream()

for i in range(engine.num_io_tensors):
    tensor_name = engine.get_tensor_name(i)
    print("Tensor:", tensor_name, "Shape:", engine.get_tensor_shape(tensor_name))

# Pre-allocate memory for maximum shapes to avoid repeated allocations
max_input_shapes = [max_shape['asr'], max_shape['f0'], max_shape['n'], max_shape['ref']]
max_output_shape = (1, 1, max_time_dim * 2)  # Assuming output is (1, 1, time_dim * 2) based on typical vocoder output

inputs = []
outputs = []
bindings = []

input_idx = 0
for i in range(engine.num_io_tensors):
    tensor_name = engine.get_tensor_name(i)
    dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))

    if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
        shape = max_input_shapes[input_idx]
        input_idx += 1
        size = trt.volume(shape)
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        inputs.append(HostDeviceMem(host_mem, device_mem))
        bindings.append(int(device_mem))
    else:
        # Pre-allocate for maximum output size
        size = trt.volume(max_output_shape)
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        outputs.append(HostDeviceMem(host_mem, device_mem))
        bindings.append(int(device_mem))

def infer(asr, f0, n, ref):
    # Set input shapes
    context.set_input_shape("asr", asr.shape)
    context.set_input_shape("f0", f0.shape)
    context.set_input_shape("n", n.shape)
    context.set_input_shape("ref", ref.shape)

    # Copy input data
    np.copyto(inputs[0].host, asr.ravel())
    np.copyto(inputs[1].host, f0.ravel())
    np.copyto(inputs[2].host, n.ravel())
    np.copyto(inputs[3].host, ref.ravel())

    # Transfer inputs to device
    for inp in inputs:
        cuda.memcpy_htod_async(inp.device, inp.host, stream)

    # Set tensor address for each input/output
    for i in range(engine.num_io_tensors):
        context.set_tensor_address(engine.get_tensor_name(i), bindings[i])

    # Execute inference
    context.execute_async_v3(stream_handle=stream.handle)

    # Transfer predictions back
    cuda.memcpy_dtoh_async(outputs[0].host, outputs[0].device, stream)

    # Synchronize the stream
    stream.synchronize()

    # Get actual output shape and reshape
    output_shape = context.get_tensor_shape("output")
    return outputs[0].host[:trt.volume(output_shape)].reshape(output_shape)

# Run inference
start_time = time.time()
output = infer(asr, f0, n, ref)
end_time = time.time()
# print time in milliseconds
print("Time taken:", (end_time - start_time) * 1000, "ms")
print("Output shape:", output.shape)

# Clean up memory after all inferences
for inp in inputs:
    inp.device.free()
for out in outputs:
    out.device.free()