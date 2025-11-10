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
    def __init__(self, max_layers, direction, num_layers_to_mark, network=None):
        self.max_layers = max_layers
        self.direction = direction
        self.num_layers_to_mark = num_layers_to_mark
        self.network = network
        self.good = (
            max_layers + 1
        )  # Pretend marking all the layers gives us good accuracy.
        self.layer_info = []  # Store layer information for detailed output
        
        # Collect layer information if network is provided
        if self.network:
            self._collect_layer_info()

    def _collect_layer_info(self):
        """Collect information about all layers in the network."""
        for index in range(len(self.network)):
            layer = self.network.get_layer(index)
            layer_data = {
                "index": index,
                "name": layer.name,
                "type": str(layer.type),
                "inputs": [],
                "outputs": []
            }
            
            # Collect input tensor names
            for i in range(layer.num_inputs):
                inp = layer.get_input(i)
                if inp:
                    layer_data["inputs"].append(inp.name)
            
            # Collect output tensor names
            for i in range(layer.num_outputs):
                out = layer.get_output(i)
                if out:
                    layer_data["outputs"].append(out.name)
            
            self.layer_info.append(layer_data)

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
        if self.good <= self.max_layers and self.layer_info:
            self._output_layer_details()
            self._save_layer_info_to_file()

    def _output_layer_details(self):
        """Output detailed information about layers that need higher precision."""
        G_LOGGER.info("")
        G_LOGGER.info("=" * 80)
        G_LOGGER.info("DETAILED LAYER INFORMATION")
        G_LOGGER.info("=" * 80)
        
        # Determine which layers to show
        if self.direction == "forward":
            layer_indices = range(0, min(self.good, len(self.layer_info)))
        else:
            start_idx = max(0, self.max_layers - self.good)
            layer_indices = range(start_idx, self.max_layers)
        
        # Show a summary first
        G_LOGGER.info(f"\nLayers to run in higher precision (indices {min(layer_indices)} to {max(layer_indices)}):\n")
        
        # Show first 10 and last 10 if there are many layers
        indices_list = list(layer_indices)
        if len(indices_list) > 20:
            display_indices = indices_list[:10] + indices_list[-10:]
            show_ellipsis = True
        else:
            display_indices = indices_list
            show_ellipsis = False
        
        for i, idx in enumerate(display_indices):
            if show_ellipsis and i == 10:
                G_LOGGER.info(f"    ... ({len(indices_list) - 20} more layers) ...")
            
            if idx < len(self.layer_info):
                layer = self.layer_info[idx]
                G_LOGGER.info(f"  [{idx:4d}] {layer['name']:50s} | Type: {layer['type']}")
        
        G_LOGGER.info("")
        G_LOGGER.info("=" * 80)
        G_LOGGER.info("HOW TO USE THIS INFORMATION")
        G_LOGGER.info("=" * 80)
        G_LOGGER.info("")
        G_LOGGER.info("Option 1: Use --layer-precisions with layer names")
        G_LOGGER.info("  You can specify individual layers by name:")
        
        # Show example with first few layer names
        example_layers = []
        for idx in list(layer_indices)[:3]:
            if idx < len(self.layer_info):
                example_layers.append(self.layer_info[idx]['name'])
        
        if example_layers:
            example_str = " ".join([f"{name}:float32" for name in example_layers])
            G_LOGGER.info(f"    --layer-precisions {example_str}")
        
        G_LOGGER.info("")
        G_LOGGER.info("Option 2: Use a network postprocessing script")
        G_LOGGER.info("  Create a script to programmatically set layer precisions.")
        G_LOGGER.info("  See: examples/cli/run/08_adding_precision_constraints/")
        G_LOGGER.info("")
        G_LOGGER.info("Option 3: Review the generated layer information file")
        G_LOGGER.info("  A detailed JSON file has been saved: polygraphy_debug_layers.json")
        G_LOGGER.info("  This file contains complete information about all layers.")
        G_LOGGER.info("")
        G_LOGGER.info("=" * 80)

    def _save_layer_info_to_file(self):
        """Save layer information to a JSON file for easy reference."""
        # Determine which layers to save
        if self.direction == "forward":
            layer_indices = range(0, min(self.good, len(self.layer_info)))
        else:
            start_idx = max(0, self.max_layers - self.good)
            layer_indices = range(start_idx, self.max_layers)
        
        layers_to_save = [self.layer_info[idx] for idx in layer_indices if idx < len(self.layer_info)]
        
        output_data = {
            "summary": {
                "total_layers_in_network": self.max_layers,
                "layers_needing_higher_precision": self.good,
                "direction": self.direction,
                "layer_range": f"{min(layer_indices)} to {max(layer_indices)}"
            },
            "layers": layers_to_save,
            "usage_instructions": {
                "layer_precisions_option": "Use --layer-precisions <layer_name>:float32 for each layer",
                "example": f"--layer-precisions {layers_to_save[0]['name']}:float32" if layers_to_save else "",
                "network_script": "See examples/cli/run/08_adding_precision_constraints/ for script-based approach"
            }
        }
        
        output_file = "polygraphy_debug_layers.json"
        try:
            with open(output_file, "w") as f:
                json.dump(output_data, f, indent=2)
            G_LOGGER.info(f"Layer information saved to: {os.path.abspath(output_file)}")
        except Exception as e:
            G_LOGGER.warning(f"Failed to save layer information to file: {e}")


class BisectMarker(BaseMarker):
    def __init__(self, max_layers, direction, network=None) -> None:
        super().__init__(max_layers, direction, max_layers, network)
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
    def __init__(self, max_layers, direction, network=None) -> None:
        super().__init__(max_layers, direction, 0, network)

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

    def setup(self, args, network):
        self.precision = {"float32": trt.float32, "float16": trt.float16}[
            args.precision
        ]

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

        if args.mode == "linear":
            self.layer_marker = LinearMarker(len(network), args.direction, network)
        elif args.mode == "bisect":
            self.layer_marker = BisectMarker(len(network), args.direction, network)

        self.original_precisions = {}
        for index, layer in enumerate(network):
            if layer.precision_is_set:
                self.original_precisions[index] = layer.precision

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
                G_LOGGER.extra_verbose(
                    f"Running layer in higher precision: {trt_util.str_from_layer(layer, index)}"
                )
                layer.precision = self.precision
                marked_indices.add(index)

        G_LOGGER.verbose(
            f"Marking layer(s): {marked_indices} to run in {self.precision} precision"
        )

    def process_network(self, network):
        indices = list(self.layer_marker.select_layers())
        self.mark_layers(network, indices)

    def step(self, success):
        return self.layer_marker.step(success)

    def remaining(self):
        return self.layer_marker.remaining()
