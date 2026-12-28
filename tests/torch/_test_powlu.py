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

"""Check packed gate/up, weighting and first-order gradients against a CPU reference."""

import os

import pytest
import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from hyper_multicore import weighted_powlu
from hyper_multicore._loader import query_npu_arch
from hyper_multicore.modules.powlu import is_powlu_device


def _reference(x, p, dz, m):
    """Differentiate the two projections and their row weight before rounding."""
    a, b = x.double().requires_grad_(), p.double().requires_grad_()
    gate, up = a.chunk(2, -1)
    positive = gate > 0
    t = torch.where(positive, gate, 1.)
    activation = torch.where(positive, t.pow(m / (1 + t.sqrt())), gate) * gate.sigmoid()
    ref = activation * up * b
    dx, dp = torch.autograd.grad(ref, (a, b), dz.double())
    return ref.bfloat16().detach(), dx.bfloat16(), dp.to(p.dtype)


def _check(n, h, dtype, m):
    """Compare one shape and probability dtype against the FP64 reference."""
    x = torch.randn(n, 2 * h).bfloat16()
    p = torch.rand(n, 1).to(dtype)
    dz = torch.randn(n, h).bfloat16()
    if n:
        x[0] = 1
        p[0] = 0
        dz[0] = 1
        x[1:, 0] = 0
    expected_values = _reference(x, p, dz, m)
    x, p, dz = x.npu().requires_grad_(), p.npu().requires_grad_(), dz.npu()
    z = weighted_powlu(x, p, m)
    actual = torch.autograd.grad(z, (x, p), dz)
    direct = torch.ops.hyper_multicore.powlu_grad(x, p, m, dz)
    for grad, explicit in zip(actual, direct):
        torch.testing.assert_close(grad.cpu(), explicit.cpu(), rtol=0, atol=0)
    for result, expected in zip((z, *actual), expected_values):
        torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.002)
    if n:
        assert actual[1][0].item() > 0 and not actual[0][0].cpu().count_nonzero()


def _route_gradient_fixture(width):
    """Force two rows per block at 1280 and put the probes in the last tile at 2560."""
    x = torch.zeros(96, 2 * width, dtype=torch.bfloat16)
    p = torch.zeros(96, 1, dtype=torch.float32)
    dz = torch.zeros(96, width, dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=1)
    start = 2048 if width > 2048 else 0
    # The single-rounding result for sigmoid(1) * 0.3 is one BF16 step above the double-rounded value.
    gate[0, 0] = up[0, 0] = dz[0, 0] = 1
    p[0] = 0.3
    # Both activations round to 3.890625. Their unrounded difference survives at p=0.
    gate[1, start:start + 2] = torch.tensor([8.0625, 8.])
    up[1, start:start + 2] = 1
    dz[1, start:start + 2] = torch.tensor([1., -1.])
    # Vary the reduction order. Only the small contribution should remain.
    cols = [start, start + 64, start + 128]
    gate[2:5, cols] = 1
    dz[2:5, cols] = 1
    # 0.375 * BF16(sigmoid(1)) falls halfway between FP32 increments of the large term.
    terms = torch.tensor([2.**14, 0.375, -(2.**14)], dtype=torch.bfloat16)
    for offset in range(3):
        up[2 + offset, cols] = terms.roll(offset)
    # Check the table edges and the first BF16 values outside. Scale tiny gates so
    # an absolute tolerance cannot hide a wrong coefficient or a missing fallback.
    for row, (g, scale) in enumerate(((2.**-18, 2.**46), (255 * 2.**-26, 2.**46),
                                      (-(2.**-18), 2.**19), (-255 * 2.**-26, 2.**19),
                                      (16320., 1.), (16384., 1.), (-16320., 1.), (-16384., 1.)), 5):
        gate[row, start], up[row, start], dz[row, start] = g, scale, 1
    return x, p, dz


def _check_route_gradients(width):
    """Protect single rounding, coefficient residuals and compensated FP32 sums."""
    x, p, dz = _route_gradient_fixture(width)
    expected, _, dp = _reference(x, p, dz, 2.5)
    x, p, dz = x.npu(), p.npu(), dz.npu()
    z = weighted_powlu(x, p, 2.5)
    dx, actual = torch.ops.hyper_multicore.powlu_grad(x, p, 2.5, dz)
    torch.testing.assert_close(z.cpu(), expected, rtol=0, atol=0)
    assert not dx[1:].cpu().count_nonzero()
    torch.testing.assert_close(actual.cpu(), dp, rtol=2e-5, atol=2e-6)


def test_powlu_parity():
    """Include odd tails, the 1280 fast path, a split row and an empty input."""
    device = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(device)
    if not is_powlu_device(query_npu_arch(device), torch.npu.get_device_name(device)):
        x = torch.ones(1, 128, device="npu", dtype=torch.bfloat16)
        p = torch.ones(1, 1, device="npu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Atlas A3"):
            weighted_powlu(x, p, 2.5)
        with pytest.raises(RuntimeError, match="Atlas A3"):
            torch.ops.hyper_multicore.powlu_grad(x, p, 2.5, x[:, :64])
        return
    for width in (1280, 2560):
        _check_route_gradients(width)
    torch.manual_seed(42)
    small = ((0, 64, 1.), (1, 15, 2.), (129, 1280, 2.5), (7, 2065, 3.5), (5, 1280, 7.))
    # With 48 blocks, 192 rows fill one four-row batch per block at width 1280.
    # 193 and 385 add a one-row tail after one and two full batches respectively.
    wide = ((192, 1280, 2.5), (193, 1280, 3.5), (385, 1280, 2.5),
            (97, 2048, 3.5), (97, 2560, 2.5))
    for cases in (small, wide):
        for dtype in (torch.float32, torch.bfloat16):
            for n, h, m in cases:
                _check(n, h, dtype, m)
    x = torch.ones(3, 2560, device="npu", dtype=torch.bfloat16, requires_grad=True)
    p = torch.ones(3, 1, device="npu", requires_grad=True)
    # sum() supplies an expanded gradient. Reuse the same table on another stream.
    reference = torch.autograd.grad(weighted_powlu(x, p, 2.5).sum(), (x, p))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        result = torch.autograd.grad(weighted_powlu(x, p, 2.5).sum(), (x, p))
    stream.synchronize()
    for got, expected in zip(result, reference):
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
