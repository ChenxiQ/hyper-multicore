# Copyright 2026 Huawei Technologies Co., Ltd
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
# ============================================================================
"""Build BF16 activation nodes and prepare their online tiling payloads."""

from __future__ import annotations

import struct
from functools import lru_cache

import torch

from hyper_multicore.modules.mega_moe.numerics import ActivationParameters, PowLUParameters, SiTUGLUParameters
from hyper_multicore.scheduler.graph import OperatorNode, OpType, SplitSpec, TensorSpec
from hyper_multicore.tasks.activation import ActivationFillConfig

from .backward.tiling_tables import get_swiglu_grad_tiling_bytes
from .forward.tiling_tables import get_swiglu_tiling_bytes


def build_activation_node(
    activation_parameters: ActivationParameters, *, backward: bool,
    inputs: list[TensorSpec], outputs: list[TensorSpec], param_positions: list[int],
    split_value: int, tiling_position: int,
) -> OperatorNode:
    """Build the concrete BF16 operator node for the selected activation."""
    if isinstance(activation_parameters, PowLUParameters):
        kind = OpType.POWLU_GRAD if backward else OpType.POWLU
        label = "PowLU"
        fill_config = ActivationFillConfig()
    elif isinstance(activation_parameters, SiTUGLUParameters):
        kind = OpType.SITU_GLU_GRAD if backward else OpType.SITU_GLU
        label = "SiTUGLU"
        fill_config = ActivationFillConfig()
    else:
        kind = OpType.SWIGLU_GRAD if backward else OpType.SWIGLU
        label = "SwiGLU"
        fill_config = ActivationFillConfig(
            clamp_limit=activation_parameters.clamp_limit,
            clamp_after_activation=activation_parameters.clamp_after_silu,
        )
    return OperatorNode(
        name=kind.value, op_type=kind, diagnostic_stage_name=label + ("Grad" if backward else ""),
        inputs=inputs, outputs=outputs, param_positions=param_positions,
        split_value=split_value,
        split_spec=SplitSpec(
            split_inputs=[(0, 0)], split_output_dims=[0],
            task_num_fn=lambda tsv: (tsv.per_expert_seq // split_value) * tsv.single_rank_expert_num,
        ),
        tiling_position=tiling_position,
        fill_config=fill_config,
    )


@lru_cache(maxsize=5)
def _powlu_gradient_table(m: float) -> bytes:
    """Pack the two FP32 planes used to compensate cancellation in the row dot product."""
    # The BF16 grid covers magnitudes in [2^-18, 2^14). The negative half
    # uses the other 4096 indices via a 2^32 scale in the device implementation.
    bits = torch.arange((127 - 18) * 128, (127 + 14) * 128, device="cpu", dtype=torch.int32)
    g = (bits << 16).view(torch.float32).double()
    coeff = torch.empty(8192, device="cpu", dtype=torch.float64)
    coeff[bits % 8192] = torch.exp((m / (1.0 + g.sqrt())) * g.log()) / (1.0 + (-g).exp())
    coeff[(bits + 4096) % 8192] = -g / (1.0 + g.exp())
    high = coeff.bfloat16().float()
    return torch.cat((high, (coeff - high).float())).numpy().astype("<f4", copy=False).tobytes()


def prepare_activation_tiling(parameters: ActivationParameters, *, backward: bool,
                              rows_per_task: int, intermediate_size: int, num_cube_cores: int) -> bytes:
    """Build the activation payload for the active workers in the online plan."""
    if isinstance(parameters, PowLUParameters):
        # Keep the optional table aligned to a 32-byte DMA block.
        m = float(parameters.power_adaptive_m)
        header = struct.pack("<f28x", m)
        return header + _powlu_gradient_table(m) if backward else header
    if isinstance(parameters, SiTUGLUParameters):
        parameters.validate_bf16()
        if intermediate_size % 16:
            raise ValueError("SiTUGLU intermediate_size must be a multiple of 16")
        return struct.pack("<ff", parameters.beta, max(0.0, parameters.linear_beta))
    # SwiGLU reserves a writable tail record per worker.
    build_tiling = get_swiglu_grad_tiling_bytes if backward else get_swiglu_tiling_bytes
    tiling_bytes = build_tiling(rows_per_task, intermediate_size=intermediate_size)
    # The standalone tables contain one default record and 48 worker records.
    baseline_records = 49
    if len(tiling_bytes) % baseline_records:
        raise RuntimeError("invalid baseline SwiGLU tiling byte length.")
    record_size = len(tiling_bytes) // baseline_records
    return tiling_bytes[:record_size] * (2 * num_cube_cores + 1)
