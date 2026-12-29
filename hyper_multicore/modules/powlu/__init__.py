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

"""PowLU parameter and device validation."""


def is_powlu_device(architecture: int, name: str) -> bool:
    """Atlas A3 shares NPU_ARCH=2201 with A2. Check the device name as well."""
    return architecture == 2201 and name.lower().startswith(("ascend910_93", "ascend910c"))


def validate_power(value: float) -> None:
    """Only the five validated exponents are supported."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (1, 2, 2.5, 3.5, 7):
        raise ValueError("PowLU power_adaptive_m must be one of 1, 2, 2.5, 3.5, 7")
