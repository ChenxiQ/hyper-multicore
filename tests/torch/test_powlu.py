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

"""Run the standalone activation without an expert group."""

from pathlib import Path

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import (
    multicore_adapter_is_available,
    prepare_multicore_test_environment,
    without_inherited_rank_environment,
)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
def test_powlu_parity():
    """Compare standalone forward, explicit gradients and autograd on one NPU."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("PowLU ST requires a wheel or PYTHONPATH payload built with bash build.sh")
    worker = str(Path(__file__).with_name("_test_powlu.py").resolve())
    with without_inherited_rank_environment():
        run_multicore_case(worker, "test_powlu_parity", num_proc=1, timeout=420)
