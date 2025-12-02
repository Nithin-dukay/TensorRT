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

class InferenceEngine:
    def __init__(self, engine_path, max_shapes):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            serialized_engine = f.read()

        self.engine = self.runtime.deserialize_cuda_engine(serialized_engine)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Pre-allocate max buffers
        self.max_shapes = max_shapes
        self.inputs = {}
        self.outputs = {}
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                shape = max_shapes[tensor_name]
                size = trt.volume(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                self.inputs[tensor_name] = HostDeviceMem(host_mem, device_mem)
                self.bindings.append(int(device_mem))
            else:
                # For output, allocate max
                shape = max_shapes[tensor_name]
                size = trt.volume(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                self.outputs[tensor_name] = HostDeviceMem(host_mem, device_mem)
                self.bindings.append(int(device_mem))

        # Set tensor addresses (they don't change since pre-allocated)
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(tensor_name, self.bindings[i])

    def infer(self, input_data):
        # Set input shapes
        for tensor_name, data in input_data.items():
            self.context.set_input_shape(tensor_name, data.shape)

        # Copy inputs to device
        for tensor_name, mem in self.inputs.items():
            np.copyto(mem.host, input_data[tensor_name].ravel())
            cuda.memcpy_htod_async(mem.device, mem.host, self.stream)

        # Execute
        self.context.execute_async_v3(self.stream.handle)

        # Synchronize
        self.stream.synchronize()

        # Get actual output shape and copy back
        output_tensor_name = list(self.outputs.keys())[0]  # Assuming single output
        actual_output_shape = self.context.get_tensor_shape(output_tensor_name)
        output_mem = self.outputs[output_tensor_name]
        cuda.memcpy_dtoh_async(output_mem.host, output_mem.device, self.stream)
        self.stream.synchronize()

        # Reshape to actual shape
        output_size = trt.volume(actual_output_shape)
        output_flat = output_mem.host[:output_size]
        output = output_flat.reshape(actual_output_shape)

        return output

    def cleanup(self):
        for mem in self.inputs.values():
            mem.device.free()
        for mem in self.outputs.values():
            mem.device.free()
        self.stream = None

# Define constants for input dimensions
hidden_dim, style_dim = 512, 128
min_time_dim, max_time_dim, opt_time_dim = 28, 1106, 56

# Define max shapes for pre-allocation
max_shapes = {
    'asr': (1, hidden_dim, max_time_dim),
    'f0': (1, max_time_dim * 2),
    'n': (1, max_time_dim * 2),
    'ref': (1, style_dim),
    'output': (1, 1, max_time_dim * 256)  # Assuming output is (1, 1, time*256) or similar, adjust based on model
}

# Create engine
engine = InferenceEngine("sample.engine", max_shapes)

# Example inputs (use actual data)
asr = torch.randn((1, hidden_dim, 56)).numpy()  # Example shape
f0 = torch.randn((1, 56 * 2)).numpy()
n = torch.randn((1, 56 * 2)).numpy()
ref = torch.randn((1, style_dim)).numpy()

input_data = {'asr': asr, 'f0': f0, 'n': n, 'ref': ref}

# Run inference
start_time = time.time()
output = engine.infer(input_data)
end_time = time.time()

print("Time taken:", (end_time - start_time) * 1000, "ms")
print("Output shape:", output.shape)

# Clean up at the end
engine.cleanup()