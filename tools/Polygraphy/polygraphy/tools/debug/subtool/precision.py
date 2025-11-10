#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
import math
import os

from polygraphy import mod
from polygraphy.mod.trt_importer import lazy_import_trt
from polygraphy.logger import G_LOGGER
from polygraphy.tools.args import ModelArgs, TrtConfigArgs
from polygraphy.tools.debug.subtool.base import BaseCheckerSubtool

trt = lazy_import_trt()
trt_util = mod.lazy_import("polygraphy.backend.trt.util")


class BaseMarker:
    def __init__(self, max_layers, direction, num_layers_to_mark):
        self.max_layers = max_layers
        self.direction = direction
        self.num_layers_to_mark = num_layers_to_mark
        self.good = (
            max_layers + 1
        )  # Pretend marking all the layers gives us good accuracy.
        self.layer_info = {}  # Store layer information for better reporting

    def set_layer_info(self, layer_info):
        """Store layer information for detailed reporting."""
        self.layer_info = layer_info

    def select_layers(self):
        if self.direction == "forward":
            G_LOGGER.info(
                f"Selecting first {self.num_layers_to_mark} layer(s) to run in higher precision"
            )
            return range(0, self.num_layers_to_mark)
        else:
            G_LOGGER.info(
                f"Selecting last {self.num_layers_to_mark} layer(s) to run in higher precision"
            )
            return range(self.max_layers - self.num_layers_to_mark, self.max_layers)

    def success_message(self):
        which_layers = "first" if self.direction == "forward" else "last"
        G_LOGGER.finish(
            f"To achieve acceptable accuracy, try running the {which_layers} {self.good} layer(s) in higher precision"
        )
        
        # Provide detailed layer information
        if self.layer_info:
            G_LOGGER.info("=" * 80)
            G_LOGGER.info("LAYER MAPPING INFORMATION")
            G_LOGGER.info("=" * 80)
            
            # Determine which layers to show
            if self.direction == "forward":
                layers_to_show = range(0, min(self.good, self.max_layers))
            else:
                layers_to_show = range(max(0, self.max_layers - self.good), self.max_layers)
            
            # Show first few and last few if there are many layers
            layers_list = list(layers_to_show)
            if len(layers_list) > 20:
                G_LOGGER.info(f"\nShowing first 10 and last 10 layers (total: {len(layers_list)} layers):\n")
                display_layers = layers_list[:10] + layers_list[-10:]
            else:
                G_LOGGER.info(f"\nLayers that need higher precision (total: {len(layers_list)} layers):\n")
                display_layers = layers_list
            
            for idx in display_layers:
                if idx in self.layer_info:
                    info = self.layer_info[idx]
                    G_LOGGER.info(f"  [{idx:4d}] {info['name']:50s} | Type: {info['type']}")
            
            if len(layers_list) > 20:
                G_LOGGER.info(f"\n  ... ({len(layers_list) - 20} more layers) ...")
            
            # Provide example command
            G_LOGGER.info("\n" + "=" * 80)
            G_LOGGER.info("HOW TO APPLY THESE PRECISION CONSTRAINTS")
            G_LOGGER.info("=" * 80)
            
            # Generate layer precision arguments
            layer_names = [self.layer_info[idx]['name'] for idx in layers_list if idx in self.layer_info]
            
            if layer_names:
                # Show example with first few layer names
                example_layers = layer_names[:5]
                example_str = " \\\n    ".join([f'"{name}:float32"' for name in example_layers])
                
                G_LOGGER.info("\nOption 1: Use --layer-precisions flag with layer names:")
                G_LOGGER.info(f"\n  polygraphy run model.onnx --trt --fp16 \\")
                G_LOGGER.info(f"    --layer-precisions \\")
                G_LOGGER.info(f"    {example_str}")
                if len(layer_names) > 5:
                    G_LOGGER.info(f"    ... (and {len(layer_names) - 5} more layers)")
                
                G_LOGGER.info("\nOption 2: Save layer names to a file and use it:")
                G_LOGGER.info(f"\n  # Layer names have been saved to 'precision_layer_mapping.json'")
                G_LOGGER.info(f"  # You can extract layer names and use them with --layer-precisions")
                
            G_LOGGER.info("\n" + "=" * 80)


class BisectMarker(BaseMarker):
    def __init__(self, max_layers, direction) -> None:
        super().__init__(max_layers, direction, max_layers)
        self.bad = 0

    def step(self, success):
        if success:
            self.good = self.num_layers_to_mark
            # On successes, we want num_layers_to_mark to go closer to self.bad
            round_func = math.floor
        else:
            self.bad = self.num_layers_to_mark
            round_func = math.ceil

        old_num_layers_to_mark = self.num_layers_to_mark
        self.num_layers_to_mark = int(round_func((self.good + self.bad) / 2.0))

        # Prevent infinite looping:
        if old_num_layers_to_mark == self.num_layers_to_mark:
            return True

        # If good and bad are within 1 layer of each other,
        # then we already have the information we need.
        if abs(self.good - self.bad) <= 1:
            if self.good >= self.max_layers:
                G_LOGGER.error(
                    "Could not find a configuration that satisfied accuracy requirements."
                )
            else:
                self.success_message()
            return True

        if self.num_layers_to_mark > self.max_layers:
            G_LOGGER.error(
                "Could not find a configuration that satisfied accuracy requirements."
            )
            return True

        return False

    def remaining(self):
        return int(math.ceil(math.log2(self.good - self.bad)))


class LinearMarker(BaseMarker):
    def __init__(self, max_layers, direction) -> None:
        super().__init__(max_layers, direction, 0)

    def step(self, success):
        if success:
            self.good = self.num_layers_to_mark
        self.num_layers_to_mark += 1

        if success:
            self.success_message()
            return True

        if self.num_layers_to_mark > self.max_layers:
            G_LOGGER.error(
                "Could not find a configuration that satisfied accuracy requirements."
            )
            return True

        return False

    def remaining(self):
        return self.max_layers - self.num_layers_to_mark


class Precision(BaseCheckerSubtool):
    """
    [EXPERIMENTAL] Iteratively mark layers to run in a higher precision to find a compromise between performance and quality.

    `debug precision` follows the same general process as other `debug` subtools (refer to the help output
    of the `debug` tool for more background information and details).

    Each iteration will generate an engine called 'polygraphy_debug.engine' in the current directory.
    """

    def __init__(self):
        super().__init__(
            "precision",
            precision_constraints_default="obey",
            allow_no_artifacts_warning=False,
        )

    def add_parser_args(self, parser):
        parser.add_argument(
            "--mode",
            help="How layers are selected to run in higher precision. "
            "'bisect' will use binary search, and 'linear' will iteratively mark one extra layer at a time",
            choices=["bisect", "linear"],
            default="bisect",
        )
        parser.add_argument(
            "--dir",
            "--direction",
            help="Order in which layers are marked to run in higher precision. "
            "'forward' will start marking layers from network inputs, and 'reverse' will start "
            "from the network outputs",
            choices=["forward", "reverse"],
            default="forward",
            dest="direction",
        )
        parser.add_argument(
            "-p",
            "--precision",
            help="Precision to use when marking layers to run in higher precision",
            choices=["float32", "float16"],
            default="float32",
        )
        parser.add_argument(
            "--save-layer-info",
            help="Path to save detailed layer mapping information as JSON. "
            "This file will contain the mapping between layer indices, names, types, and tensors. "
            "Default: precision_layer_mapping.json",
            default="precision_layer_mapping.json",
        )

    def setup(self, args, network):
        self.precision = {"float32": trt.float32, "float16": trt.float16}[
            args.precision
        ]
        self.save_layer_info_path = args.save_layer_info

        if self.precision == trt.float16 and not self.arg_groups[TrtConfigArgs].fp16:
            G_LOGGER.critical(
                "Cannot mark layers to run in float16 if it is not enabled in the builder configuration.\n"
                "Please also specify `--fp16` as a command-line option"
            )

        if self.precision == trt.float16 and not self.arg_groups[TrtConfigArgs].int8:
            G_LOGGER.warning(
                "Using float16 as the higher precision, but float16 is also the lowest precision available. "
                "Did you mean to set --int8 as well?"
            )

        if not any(
            [
                self.arg_groups[TrtConfigArgs].tf32,
                self.arg_groups[TrtConfigArgs].fp16,
                self.arg_groups[TrtConfigArgs].int8,
            ]
        ):
            G_LOGGER.critical(
                "Please enable at least one precision besides float32 (e.g. --int8, --fp16, --tf32)"
            )

        if self.arg_groups[ModelArgs].model_type == "engine":
            G_LOGGER.critical(
                "The precision tool cannot work with engines, as they cannot be modified. "
                "Please provide a different format, such as an ONNX model or TensorRT network script."
            )

        G_LOGGER.start(f"Using {self.precision} as higher precision")

        # Collect layer information for better reporting
        self.layer_info = {}
        G_LOGGER.info(f"Collecting information for {len(network)} layers...")
        for index, layer in enumerate(network):
            input_names, _ = trt_util.get_layer_input_names_meta(layer)
            output_names, _ = trt_util.get_layer_output_names_meta(layer)
            
            self.layer_info[index] = {
                "index": index,
                "name": layer.name if layer.name else f"unnamed_layer_{index}",
                "type": str(layer.type).split(".")[-1],  # Get just the type name
                "inputs": input_names,
                "outputs": output_names,
            }

        if args.mode == "linear":
            self.layer_marker = LinearMarker(len(network), args.direction)
        elif args.mode == "bisect":
            self.layer_marker = BisectMarker(len(network), args.direction)
        
        # Pass layer info to the marker for better reporting
        self.layer_marker.set_layer_info(self.layer_info)

        self.original_precisions = {}
        for index, layer in enumerate(network):
            if layer.precision_is_set:
                self.original_precisions[index] = layer.precision
        
        # Save layer information to file
        self._save_layer_mapping()

    def _save_layer_mapping(self):
        """Save layer mapping information to a JSON file."""
        try:
            output_data = {
                "total_layers": len(self.layer_info),
                "layers": list(self.layer_info.values())
            }
            
            with open(self.save_layer_info_path, "w") as f:
                json.dump(output_data, f, indent=2)
            
            G_LOGGER.info(f"Layer mapping information saved to: {os.path.abspath(self.save_layer_info_path)}")
        except Exception as e:
            G_LOGGER.warning(f"Failed to save layer mapping information: {e}")

    def mark_layers(self, network, indices):
        EXCLUDE_LAYER_NAMES = ["CONSTANT"]
        EXCLUDE_LAYERS = [
            getattr(trt.LayerType, attr)
            for attr in EXCLUDE_LAYER_NAMES
            if hasattr(trt.LayerType, attr)
        ]

        # First, reset, since changes from the previous call will persist.
        for index, layer in enumerate(network):
            if index in self.original_precisions:
                layer.precision = self.original_precisions[index]
            else:
                layer.reset_precision()

        marked_indices = set()
        marked_layer_names = []
        
        for index in indices:
            layer = network.get_layer(index)

            def should_exclude():
                has_non_execution_output = any(
                    not layer.get_output(i).is_execution_tensor
                    for i in range(layer.num_outputs)
                )
                has_non_activation_output = any(
                    layer.get_output(i).dtype
                    not in [trt.float32, trt.float16, trt.int8]
                    for i in range(layer.num_outputs)
                )
                return (
                    layer.type in EXCLUDE_LAYERS
                    or has_non_execution_output
                    or has_non_activation_output
                )

            if not should_exclude():
                layer_name = layer.name if layer.name else f"unnamed_layer_{index}"
                layer_type = str(layer.type).split(".")[-1]
                
                G_LOGGER.extra_verbose(
                    f"Running layer in higher precision: {trt_util.str_from_layer(layer, index)}"
                )
                G_LOGGER.verbose(
                    f"  Marking layer [{index:4d}] {layer_name:50s} | Type: {layer_type}"
                )
                
                layer.precision = self.precision
                marked_indices.add(index)
                marked_layer_names.append(layer_name)

        G_LOGGER.info(
            f"Marked {len(marked_indices)} layer(s) to run in {self.precision} precision"
        )
        
        # Show a summary of marked layers
        if marked_layer_names and len(marked_layer_names) <= 10:
            G_LOGGER.info("Marked layers:")
            for idx, name in zip(sorted(marked_indices), marked_layer_names):
                G_LOGGER.info(f"  [{idx:4d}] {name}")
        elif marked_layer_names:
            G_LOGGER.info(f"Marked layers (showing first 5 and last 5 of {len(marked_layer_names)}):")
            sorted_indices = sorted(marked_indices)
            for idx in sorted_indices[:5]:
                if idx in self.layer_info:
                    G_LOGGER.info(f"  [{idx:4d}] {self.layer_info[idx]['name']}")
            G_LOGGER.info(f"  ... ({len(marked_layer_names) - 10} more layers) ...")
            for idx in sorted_indices[-5:]:
                if idx in self.layer_info:
                    G_LOGGER.info(f"  [{idx:4d}] {self.layer_info[idx]['name']}")

    def process_network(self, network):
        indices = list(self.layer_marker.select_layers())
        self.mark_layers(network, indices)

    def step(self, success):
        return self.layer_marker.step(success)

    def remaining(self):
        return self.layer_marker.remaining()
