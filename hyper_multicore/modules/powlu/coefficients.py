# SPDX-License-Identifier: Apache-2.0
"""Numerical contract shared by standalone and fused PowLU."""

from functools import lru_cache

import torch


def validate_power(value: float) -> None:
    """Only the five validated exponents are supported."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (1, 2, 2.5, 3.5, 7):
        raise ValueError("PowLU power_adaptive_m must be one of 1, 2, 2.5, 3.5, 7")


@lru_cache(maxsize=5)
def gradient_table(m: float) -> torch.Tensor:
    """Read-only CPU coefficients for both launches, before any device-specific packing."""
    # The BF16 grid covers magnitudes in [2^-18, 2^14). The negative half
    # uses the other 4096 indices via a 2^32 scale in the device implementation.
    bits = torch.arange((127 - 18) * 128, (127 + 14) * 128, device="cpu", dtype=torch.int32)
    g = (bits << 16).view(torch.float32).double()
    coeff = torch.empty(8192, device="cpu", dtype=torch.float64)
    coeff[bits % 8192] = torch.exp((m / (1.0 + g.sqrt())) * g.log()) / (1.0 + (-g).exp())
    coeff[(bits + 4096) % 8192] = -g / (1.0 + g.exp())
    high = coeff.bfloat16().float()
    return torch.cat((high, (coeff - high).float()))
