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

"""Check packed gate/up and first-order gradients against a CPU reference."""

import os

import pytest
import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from hyper_multicore import powlu
from hyper_multicore._loader import query_npu_arch
from hyper_multicore.modules.powlu import is_powlu_device


def _reference(x, dy, m):
    """Differentiate the dual projection in FP64 with the nonpositive branch at zero."""
    a = x.double().requires_grad_()
    gate, up = a.chunk(2, -1)
    positive = gate > 0
    t = torch.where(positive, gate, 1.)
    ref = torch.where(positive, t.pow(m / (1 + t.sqrt())), gate) * gate.sigmoid() * up
    dx, = torch.autograd.grad(ref, a, dy.double())
    return ref.bfloat16().detach(), dx.bfloat16()


def _check(n, h, m):
    """Exercise sign transitions and ensure both halves of a split row are written."""
    x = torch.randn(n, 2 * h).bfloat16()
    dy = torch.randn(n, h).bfloat16()
    if n:
        for start in range(0, h, 2048):
            x[0, start] = 0
            x[0, h + start] = dy[0, start] = 1
        x[:, h - 1] = -1
        x[:, -1] = dy[:, -1] = 1
    expected_values = _reference(x, dy, m)
    x, dy = x.npu().requires_grad_(), dy.npu()
    y = powlu(x, m)
    dx, = torch.autograd.grad(y, x, dy)
    direct = torch.ops.hyper_multicore.powlu_grad(x, m, dy)
    torch.testing.assert_close(dx.cpu(), direct.cpu(), rtol=0, atol=0)
    for result, expected in zip((y, dx), expected_values):
        torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.002)
    if n:
        assert (dx[0, :h:2048].cpu() == 0.5).all()
        assert not dx[0, h::2048].cpu().count_nonzero()


def test_powlu_parity():
    """Include odd tails, the 1280 fast path, a split row and an empty input."""
    device = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(device)
    if not is_powlu_device(query_npu_arch(device), torch.npu.get_device_name(device)):
        x = torch.ones(1, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Atlas A3"):
            powlu(x, 2.5)
        with pytest.raises(RuntimeError, match="Atlas A3"):
            torch.ops.hyper_multicore.powlu_grad(x, 2.5, x[:, :64])
        return
    torch.manual_seed(42)
    shapes = ((0, 64), (1, 15), (129, 1280), (7, 2065), (5, 1280),
              (192, 1280), (193, 1280), (385, 1280), (97, 2048), (97, 2560))
    for m in (1., 2., 2.5, 3.5, 7.):
        for n, h in shapes:
            _check(n, h, m)
    x = torch.ones(3, 2560, device="npu", dtype=torch.bfloat16, requires_grad=True)
    # sum() supplies an expanded gradient on both streams.
    reference = torch.autograd.grad(powlu(x, 2.5).sum(), x)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        result = torch.autograd.grad(powlu(x, 2.5).sum(), x)
    stream.synchronize()
    for got, expected in zip(result, reference):
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
