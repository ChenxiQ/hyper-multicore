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

"""Standalone PowLU contracts without a device library."""

import struct

import pytest
import torch

from hyper_multicore import PowLUParameters, weighted_powlu
from hyper_multicore.modules.mega_moe.backends.bf16.activation import prepare_activation_tiling
from hyper_multicore.modules.powlu.coefficients import gradient_table


@pytest.mark.parametrize("n,h", [(0, 64), (1, 15), (129, 1280), (3, 2065)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_meta_gradients(n, h, dtype):
    """Match explicit and automatic gradient metadata, including empty batches."""
    x = torch.empty(n, 2 * h, dtype=torch.bfloat16, device="meta", requires_grad=True)
    p = torch.empty(n, 1, dtype=dtype, device="meta", requires_grad=True)
    z = weighted_powlu(x, p, 2.5)
    assert z.shape == (n, h) and z.dtype == x.dtype
    for actual in (torch.autograd.grad(z.sum(), (x, p)),
                   torch.ops.hyper_multicore.powlu_grad(x, p, 2.5, torch.empty_like(z))):
        for grad, arg in zip(actual, (x, p)):
            assert (grad.shape, grad.dtype, grad.device) == (arg.shape, arg.dtype, arg.device)


@pytest.mark.parametrize("m", [True, 0., 1.5, float("nan"), float("inf"), "2"])
def test_both_paths_reject_invalid_exponent(m):
    with pytest.raises(ValueError, match="power_adaptive_m"):
        PowLUParameters(power_adaptive_m=m)
    with pytest.raises(ValueError, match="power_adaptive_m"):
        weighted_powlu(torch.empty(0), torch.empty(0), m)


@pytest.mark.parametrize("m", [1., 2., 2.5, 3.5, 7.])
def test_shared_coefficients(m):
    params = PowLUParameters(power_adaptive_m=m)
    payload = prepare_activation_tiling(params, backward=True, rows_per_task=128,
                                        intermediate_size=1280, num_cube_cores=24)
    table = gradient_table(m)
    assert table.shape == (16384,) and table.dtype == torch.float32
    assert table.is_contiguous() and table.device.type == "cpu" and torch.isfinite(table).all()
    assert payload == struct.pack("<f28x", m) + table.numpy().astype("<f4", copy=False).tobytes()


def test_metadata_checks():
    """Reject incompatible shapes, strides, devices and dtypes before execution."""
    x = torch.empty(2, 8, dtype=torch.bfloat16, device="meta")
    p = torch.empty(2, 1, device="meta")
    for invalid in (x.float(), x[:, :0], x[:, :7], x.t(), x.unsqueeze(0)):
        with pytest.raises(ValueError, match="BF16 x"):
            weighted_powlu(invalid, p, 2.)
    for invalid in (p.half(), p.flatten(), p[:1], p.expand(2, 2), torch.empty(2, 1)):
        with pytest.raises(ValueError, match="BF16 p"):
            weighted_powlu(x, invalid, 2.)
    for invalid in (x, x[:, ::2], x[:, :4].float(), torch.empty(2, 4, dtype=x.dtype)):
        with pytest.raises(ValueError, match="BF16 dz"):
            torch.ops.hyper_multicore.powlu_grad(x, p, 2., invalid)
