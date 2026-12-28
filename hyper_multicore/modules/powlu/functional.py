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
    """Validate the packed tensor and gradient metadata for device and Meta dispatch."""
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


def _native_op(name: str):
    """Resolve private dispatcher schemas only after the device library is loaded."""
    _load_native()
    return getattr(torch.ops.hyper_multicore, name)


def _forward(x, p, m):
    _check(x, p, m)
    return _native_op("_powlu")(x, p, m)


def _backward(x, p, m, dz):
    n, _ = _check(x, p, m, dz)
    backward = _native_op("_powlu_grad")
    table = _device_table(x.device, m) if n and p.dtype == torch.float32 else None
    return backward(x, p, m, dz, table)


def _forward_meta(x, p, m):
    return x.new_empty(_check(x, p, m))


def _backward_meta(x, p, m, dz):
    _check(x, p, m, dz)
    return torch.empty_like(x), torch.empty_like(p)


def _setup_context(ctx, inputs, output):
    del output  # The autograd callback receives the output, but backward recomputes the activation.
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
    """Apply weighted PowLU to contiguous BF16 gate/up pairs [N, 2H] on Atlas A3.

    p is an FP32 or BF16 column [N, 1]. The BF16 result [N, H] includes p.
    Gradients for x and p preserve their input dtypes. m is fixed and must be
    one of 1, 2, 2.5, 3.5 or 7. Only first-order gradients are supported.
    """
    validate_power(m)
    return torch.ops.hyper_multicore.powlu(x, p, float(m))
