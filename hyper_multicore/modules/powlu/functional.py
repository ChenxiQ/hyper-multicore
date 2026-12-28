# SPDX-License-Identifier: Apache-2.0
"""Standalone weighted PowLU with first-order autograd and explicit backward."""

from functools import lru_cache

import torch

from hyper_multicore.modules.powlu.coefficients import gradient_table, validate_power
from hyper_multicore.torch.ops import _load_native


@lru_cache(maxsize=None)
def _device_table(device: torch.device, m: float) -> torch.Tensor:
    # One immutable table per (indexed device, exponent). Complete the initial
    # transfer before publishing it to callers on other streams.
    return gradient_table(m).to(device, non_blocking=False)


def _check(x, p, m, dz=None):
    validate_power(m)
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("expected contiguous BF16 x[N,2H], H > 0")
    n, h = x.shape[0], x.shape[1] // 2
    if (p.device != x.device or p.shape != (n, 1) or not p.is_contiguous()
            or p.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("expected contiguous FP32 or BF16 p[N,1] on the input device")
    if dz is not None and (dz.device != x.device or dz.shape != (n, h)
                           or dz.dtype != x.dtype or not dz.is_contiguous()):
        raise ValueError("expected contiguous BF16 dz[N,H] on the input device")
    return n, h


def _forward(x, p, m):
    _check(x, p, m)
    _load_native()
    return torch.ops.hyper_multicore._powlu(x, p, m)


def _backward(x, p, m, dz):
    n, _ = _check(x, p, m, dz)
    _load_native()
    table = _device_table(x.device, m) if n and p.dtype == torch.float32 else None
    return torch.ops.hyper_multicore._powlu_grad(x, p, m, dz, table)


def _forward_meta(x, p, m):
    return x.new_empty(_check(x, p, m))


def _backward_meta(x, p, m, dz):
    _check(x, p, m, dz)
    return torch.empty_like(x), torch.empty_like(p)


def _setup_context(ctx, inputs, output):
    x, p, ctx.m = inputs
    ctx.save_for_backward(x, p)


def _autograd_backward(ctx, dz):
    x, p = ctx.saved_tensors
    dx, dp = torch.ops.hyper_multicore.powlu_grad(x, p, ctx.m, dz.contiguous())
    return dx, dp, None


# Declare the public schemas without loading a device library at import time.
_LIB = torch.library.Library("hyper_multicore", "FRAGMENT")
_LIB.define("powlu(Tensor x, Tensor p, float m) -> Tensor")
_LIB.define("powlu_grad(Tensor x, Tensor p, float m, Tensor dz) -> (Tensor, Tensor)")
_LIB.impl("powlu", _forward, "PrivateUse1")
_LIB.impl("powlu_grad", _backward, "PrivateUse1")
_LIB.impl("powlu", _forward_meta, "Meta")
_LIB.impl("powlu_grad", _backward_meta, "Meta")
torch.library.register_autograd("hyper_multicore::powlu", _autograd_backward, setup_context=_setup_context)


def weighted_powlu(x: torch.Tensor, p: torch.Tensor, m: float) -> torch.Tensor:
    """Apply weighted PowLU to contiguous BF16 gate/up pairs [N, 2H] on Ascend.

    p is an FP32 or BF16 column [N, 1]. The BF16 result [N, H] includes p.
    Gradients for x and p preserve their input dtypes. m is fixed and must be
    one of 1, 2, 2.5, 3.5 or 7. Only first-order gradients are supported.
    """
    validate_power(m)
    return torch.ops.hyper_multicore.powlu(x, p, float(m))
