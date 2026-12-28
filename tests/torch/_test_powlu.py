# SPDX-License-Identifier: Apache-2.0
"""Check packed gate/up, weighting and first-order gradients against a CPU reference."""

import os

import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from hyper_multicore import weighted_powlu


def _check(n, h, dtype, m):
    x = torch.randn(n, 2 * h).bfloat16()
    p = torch.rand(n, 1).to(dtype)
    dz = torch.randn(n, h).bfloat16()
    if n:
        x[0] = 1
        p[0] = 0
        dz[0] = 1
        x[1:, 0] = 0
    a, b = x.double().requires_grad_(), p.double().requires_grad_()
    gate, up = a.chunk(2, -1)
    positive = gate > 0
    t = torch.where(positive, gate, 1.)
    activation = torch.where(positive, t.pow(m / (1 + t.sqrt())), gate) * gate.sigmoid()
    ref = activation * up * b
    dx, dp = torch.autograd.grad(ref, (a, b), dz.double())

    x, p, dz = x.npu().requires_grad_(), p.npu().requires_grad_(), dz.npu()
    z = weighted_powlu(x, p, m)
    actual = torch.autograd.grad(z, (x, p), dz)
    direct = torch.ops.hyper_multicore.powlu_grad(x, p, m, dz)
    for grad, explicit in zip(actual, direct):
        torch.testing.assert_close(grad.cpu(), explicit.cpu(), rtol=0, atol=0)
    for result, expected in zip((z, *actual), (ref.bfloat16(), dx.bfloat16(), dp.to(dtype))):
        torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.002)
    if n:
        assert actual[1][0].item() > 0 and not actual[0][0].cpu().count_nonzero()


def test_powlu_parity():
    """Include odd tails, the 1280 fast path, a split row and an empty input."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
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
