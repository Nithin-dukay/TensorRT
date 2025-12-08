import argparse
import tensorrt as trt

def build_engine(onnx_path, engine_path, fp32_layers=None, fp32_ops=None, fp16=True, list_only=False):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise ValueError("Failed to parse ONNX")

    if list_only:
        print("Layers in the network:")
        for layer in network:
            print(f"  {layer.name}: {layer.type}")
        return

    # Set precision
    for layer in network:
        if fp32_layers and layer.name in fp32_layers:
            network.mark_output_for_layers(layer.get_output(0), trt.DataType.FLOAT)
            print(f"Forced {layer.name} to fp32")
        elif fp32_ops and layer.type.name in fp32_ops:
            network.mark_output_for_layers(layer.get_output(0), trt.DataType.FLOAT)
            print(f"Forced {layer.name} ({layer.type.name}) to fp32")

    config = builder.create_builder_config()
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise ValueError("Failed to build engine")

    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)

    print(f"Engine saved to {engine_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build TensorRT engine with safe fp16 conversion")
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--engine', required=True, help='Path to save TensorRT engine')
    parser.add_argument('--fp32-layers', nargs='*', default=[], help='Layer names to keep in fp32')
    parser.add_argument('--fp32-ops', nargs='*', default=[], help='Operation types to keep in fp32')
    parser.add_argument('--no-fp16', action='store_true', help='Disable fp16 globally')
    parser.add_argument('--list-layers', action='store_true', help='List all layers and exit')

    args = parser.parse_args()
    build_engine(args.onnx, args.engine, args.fp32_layers, args.fp32_ops, not args.no_fp16, args.list_layers)