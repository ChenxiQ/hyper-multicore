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

"""Standalone PowLU with first-order autograd and explicit backward."""

import torch

from hyper_multicore.modules.powlu import validate_power
from hyper_multicore.torch.ops import _load_native


def _check(x, m, dy=None):
    """Validate the packed tensor and gradient metadata for device and Meta dispatch."""
    validate_power(m)
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("expected contiguous BF16 x[N,2H], H > 0")
    n, h = x.shape[0], x.shape[1] // 2
    if dy is not None and (dy.device != x.device or dy.shape != (n, h)
                           or dy.dtype != x.dtype or not dy.is_contiguous()):
        raise ValueError("expected contiguous BF16 dy[N,H] on the input device")
    return n, h


def _native_op(name: str):
    """Resolve private dispatcher schemas only after the device library is loaded."""
    _load_native()
    return getattr(torch.ops.hyper_multicore, name)


def _forward(x, m):
    _check(x, m)
    return _native_op("_powlu")(x, m)


def _backward(x, m, dy):
    _check(x, m, dy)
    return _native_op("_powlu_grad")(x, m, dy)


def _forward_meta(x, m):
    return x.new_empty(_check(x, m))


def _backward_meta(x, m, dy):
    _check(x, m, dy)
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    del output
    x, ctx.m = inputs
    ctx.save_for_backward(x)


def _autograd_backward(ctx, dy):
    (x,) = ctx.saved_tensors
    return torch.ops.hyper_multicore.powlu_grad(x, ctx.m, dy.contiguous()), None


# Declare the public schemas without loading a device library at import time.
_LIB = torch.library.Library("hyper_multicore", "FRAGMENT")
_LIB.define("powlu(Tensor x, float m) -> Tensor")
_LIB.define("powlu_grad(Tensor x, float m, Tensor dy) -> Tensor")
_LIB.impl("powlu", _forward, "PrivateUse1")
_LIB.impl("powlu_grad", _backward, "PrivateUse1")
_LIB.impl("powlu", _forward_meta, "Meta")
_LIB.impl("powlu_grad", _backward_meta, "Meta")
torch.library.register_autograd("hyper_multicore::powlu", _autograd_backward, setup_context=_setup_context)


def powlu(x: torch.Tensor, m: float) -> torch.Tensor:
    """Apply PowLU to contiguous BF16 gate/up pairs [N, 2I] on Atlas A3.

    Returns BF16 activations [N, I]. Only x receives a first-order
    gradient. The fixed exponent parameter m is 1, 2, 2.5, 3.5 or 7.
    """
    validate_power(m)
    return torch.ops.hyper_multicore.powlu(x, float(m))
