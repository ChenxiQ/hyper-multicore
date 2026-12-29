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

import pytest
import torch

from hyper_multicore import PowLUParameters, powlu


@pytest.mark.parametrize("n,h", [(0, 64), (1, 15), (129, 1280), (3, 2065)])
@pytest.mark.parametrize("m", [1., 2., 2.5, 3.5, 7.])
def test_meta_gradients(n, h, m):
    """Match explicit and automatic gradient metadata, including empty batches."""
    x = torch.empty(n, 2 * h, dtype=torch.bfloat16, device="meta", requires_grad=True)
    y = powlu(x, m)
    assert y.shape == (n, h) and y.dtype == x.dtype
    for dx in (torch.autograd.grad(y.sum(), x)[0], torch.ops.hyper_multicore.powlu_grad(x, m, torch.empty_like(y))):
        assert (dx.shape, dx.dtype, dx.device) == (x.shape, x.dtype, x.device)


@pytest.mark.parametrize("m", [True, 0., 1.5, float("nan"), float("inf"), "2"])
def test_both_paths_reject_invalid_exponent(m):
    with pytest.raises(ValueError, match="power_adaptive_m"):
        PowLUParameters(power_adaptive_m=m)
    with pytest.raises(ValueError, match="power_adaptive_m"):
        powlu(torch.empty(0), m)


def test_metadata_checks():
    """Reject incompatible shapes, strides, devices and dtypes before execution."""
    x = torch.empty(2, 8, dtype=torch.bfloat16, device="meta")
    for invalid in (x.float(), x[:, :0], x[:, :7], x.t(), x.unsqueeze(0)):
        with pytest.raises(ValueError, match="BF16 x"):
            powlu(invalid, 2.)
    for invalid in (x, x[:, ::2], x[:, :4].float(), torch.empty(2, 4, dtype=x.dtype)):
        with pytest.raises(ValueError, match="BF16 dy"):
            torch.ops.hyper_multicore.powlu_grad(x, 2., invalid)
