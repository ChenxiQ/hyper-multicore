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
"""Malformed task rejection and graph-declared probability effects."""
from dataclasses import replace
from types import SimpleNamespace
import struct
import unittest
from unittest.mock import patch

import torch

from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import (
    MXGradientStorage, pack_mx_backward_returns, pack_mx_gradient_return,
)
from hyper_multicore.modules.mega_moe.hot_replica.mx_prefetch import _device_weight_descriptor
from hyper_multicore.modules.mega_moe.backends.bf16.activation import build_activation_node
from hyper_multicore.modules.mega_moe.backends.bf16.backward import graph as backward_graph
from hyper_multicore.modules.mega_moe.backends.bf16.forward import graph as forward_graph
from hyper_multicore.modules.mega_moe.backends.bf16.plan import (
    _build_runtime_artifacts, _build_task_values, build_mega_moe_plan,
)
from hyper_multicore import PowLUParameters, SiTUGLUParameters
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.schedule_policy import MegaMoeSchedulePolicy, pipeline_cube_queue
from hyper_multicore.modules.mega_moe.task_options import validate_task_options
from hyper_multicore.scheduler.config import TaskDescC, TaskType
from hyper_multicore.scheduler.runtime import copy_runtime_config, serialize_runtime_config


class TestTaskContracts(unittest.TestCase):
    """Exercise the production lowering and serialization boundaries."""

    def test_mx_replica_records(self):
        """Reserve QP0 for tokens and keep each projection's producer events."""
        for backward in (False, True):
            packet = _device_weight_descriptor(1, 64, 512, 8, 2, 4096, backward=backward)
            self.assertEqual(struct.unpack("<8Q", packet), (1, 64, 576, 8, 2, 4096, 1088, 3 if backward else 2))
        placement = SimpleNamespace(borrowed_capacity=1, copies=torch.full((8, 1), -1, dtype=torch.int32))
        storage = MXGradientStorage(256, 512, 768, 1024, 1280, 1536, 1 << 19)
        args = placement, 2, 6, tuple(range(60, 67)), 5120 * 3584, storage, 21
        record = pack_mx_gradient_return(*args, 5)
        self.assertEqual(record, pack_mx_gradient_return(*args, 8))
        self.assertEqual(struct.unpack("<55Q", record)[16:], args[3] + (1, 2, 3, 4) * 8)
        self.assertEqual(struct.unpack_from("<3Q", pack_mx_backward_returns(record, record)), (3, 3, 58))
        with self.assertRaisesRegex(ValueError, "four unowned"):
            pack_mx_gradient_return(*args, 4)

    @staticmethod
    def spec(mode: str = "push", weighted: bool = True) -> MegaMoeSpec:
        """Build one small validated topology for the production plan compiler."""
        return MegaMoeSpec(256, 128, 512, 12, 2, 1.25 if mode == "push" else None,
                           640, 4, None, 0, 20, dispatch_mode=mode,
                           apply_probs_before_fc2=weighted)

    def test_situglu_tiling_and_protocol(self):
        """SiTUGLU parameters belong to the shared tiling, including weighted backward."""
        for mode, version in (("push", 2), ("pull", 3)):
            for bound in (-2.0, 1e-30, 25.0):
                spec = replace(self.spec(mode), activation_parameters=SiTUGLUParameters(beta=4, linear_beta=bound))
                plan = build_mega_moe_plan(spec, "cpu")
                payload = struct.pack("<ff", 4, max(0.0, bound))
                self.assertEqual(bytes(plan.swiglu_tiling.tolist()), payload)
                self.assertEqual(bytes(plan.swiglu_grad_tiling.tolist()), payload)
                fwd, fc, bwd, bc = _build_runtime_artifacts(spec)
                for graph, cfg, kind, port, label in (
                    (fwd, fc, TaskType.TASK_SITU_GLU, 18, "SiTUGLU"),
                    (bwd, bc, TaskType.TASK_SITU_GLU_GRAD, 24, "SiTUGLUGrad"),
                ):
                    self.assertEqual(cfg.protocol_version, version)
                    self.assertEqual(graph.get_op("activation").diagnostic_stage_name, label)
                    task = next(task for task in cfg.all_tasks if task.task_type == kind)
                    self.assertEqual((task.tiling_data_position, task.tiling_data_offset), (port, 0))
                    self.assertEqual(task.extra_value_0, 0)
                    self.assertEqual(task.extra_value_1 & 4, 4)
                    task.tiling_data_offset = 4
                    with self.assertRaisesRegex(ValueError, "tiling location"):
                        serialize_runtime_config(cfg)

    def test_powlu_tiling(self):
        """Check every positive and negative compensation coefficient against a direct FP64 reference."""
        grid = torch.arange(128, dtype=torch.float64) / 128 + 1
        magnitude = (torch.exp2(torch.arange(-18, 14, dtype=torch.float64))[:, None] * grid).flatten()
        gate = torch.cat((magnitude, -magnitude))
        index = ((gate.abs().float().view(torch.int32) >> 16) + 4096 * (gate < 0)).long() % 8192
        for m in (1.0, 2.0, 2.5, 3.5, 7.0):
            with self.subTest(m=m):
                spec = replace(self.spec(), activation_parameters=PowLUParameters(power_adaptive_m=m))
                plan = build_mega_moe_plan(spec, "cpu")
                header = struct.pack("<f28x", m)
                self.assertEqual(bytes(plan.swiglu_tiling.tolist()), header)
                record = plan.swiglu_grad_tiling
                self.assertEqual(record.numel(), 65568)
                self.assertEqual(bytes(record[:32].tolist()), header)
                high, low = record[32:].view(torch.float32).chunk(2)
                t = torch.where(gate > 0, gate, 1.0)
                ref = torch.where(gate > 0, t.pow(m / (1 + t.sqrt())), gate) * gate.sigmoid()
                self.assertTrue(torch.equal(high[index], ref.bfloat16().float()))
                torch.testing.assert_close(high[index].double() + low[index].double(), ref, rtol=3e-10, atol=1e-18)

    def test_powlu_preserves_weighted_schedule(self):
        """Only activation IDs and protocol family change from the weighted SiTUGLU graph."""
        for topology in (self.spec(), self.spec("pull"), replace(self.spec(), expert_weight_layout="EOI"),
                         replace(self.spec(), local_num_tokens=131072, lowering="compact")):
            spec = replace(topology, activation_parameters=PowLUParameters(power_adaptive_m=2.5))
            base = replace(topology, activation_parameters=SiTUGLUParameters(beta=4.0))
            fwd, fc, bwd, bc = _build_runtime_artifacts(spec)
            _, ref_fc, _, ref_bc = _build_runtime_artifacts(base)
            for graph, cfg, ref, kind, label, ports in (
                (fwd, fc, ref_fc, TaskType.TASK_POWLU, "PowLU", [7, 8, 16]),
                (bwd, bc, ref_bc, TaskType.TASK_POWLU_GRAD, "PowLUGrad", [8, 9, 10, 25]),
            ):
                op = graph.get_op("activation")
                self.assertEqual(op.param_positions, ports)
                self.assertEqual(op.diagnostic_stage_name, label)
                self.assertEqual(cfg.protocol_version, 4 + int(spec.dispatch_mode == "pull"))
                self.assertEqual(op.tensor_effects[0].reads, ("received_p",))
                self.assertEqual(op.tensor_effects[0].writes, ("received_dp",) if cfg is bc else ())
                tasks = [task for task in cfg.all_tasks if task.task_type == kind]
                self.assertEqual(len(tasks), op.task_num)
                self.assertTrue(tasks)
                serialize_runtime_config(cfg)
                # Normalize the two intended ABI differences before comparing every byte.
                cfg.protocol_version = ref.protocol_version
                with self.assertRaisesRegex(ValueError, "protocol"):
                    serialize_runtime_config(cfg)
                for task in tasks:
                    task.task_type = TaskType.TASK_SITU_GLU_GRAD if cfg is bc else TaskType.TASK_SITU_GLU
                self.assertEqual(serialize_runtime_config(cfg), serialize_runtime_config(ref))

    def test_powlu_plan_rejections(self):
        """Reject unsupported BF16 plans and malformed scalar operands before launch."""
        spec = replace(self.spec(), activation_parameters=PowLUParameters(power_adaptive_m=3.5))
        for override in (dict(architecture=3510), dict(precision="mxfp8"), dict(apply_probs_before_fc2=False)):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "PowLU"):
                _build_runtime_artifacts(replace(spec, **override))
        _, fc, _, bc = _build_runtime_artifacts(spec)
        for cfg, kind in ((fc, TaskType.TASK_POWLU), (bc, TaskType.TASK_POWLU_GRAD)):
            task = next(t for t in cfg.all_tasks if t.task_type == kind)
            for obj, field, value in (
                (task, "extra_value_0", 1), (task, "extra_value_1", 0), (task, "extra_value_1", 5),
                (task, "tiling_data_offset", 32), (task, "tiling_data_position", 0),
                (task.inputs[0], "data_type", 4), (task.outputs[0], "input_position", 5),
                (task.outputs[1], "input_position", 0), (task, "num_outputs", 1),
            ):
                saved = getattr(obj, field)
                setattr(obj, field, value)
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    serialize_runtime_config(cfg)
                setattr(obj, field, saved)

    def test_probability_effects_exist_before_diagnostics(self):
        """Same graph operand drives execution, effects and diagnostic views."""
        for mode in ("push", "pull"):
            spec = self.spec(mode)
            fwd, fc, bwd, bc = _build_runtime_artifacts(spec)
            for graph, config in ((fwd, fc), (bwd, bc)):
                for op in graph.topological_sort():
                    if not op.tensor_effects:
                        continue
                    effect, = op.tensor_effects
                    self.assertIs(effect.operand, op.outputs[-1])
                    self.assertEqual(effect.completion, "token_and_scalar")
                    self.assertEqual(effect.operand.shape, [4, 2048])
                dispatch_effect, = graph.get_op("dispatch").tensor_effects
                if mode == "pull":
                    self.assertEqual(dispatch_effect.remote_reads, ("source_p",))
                    self.assertEqual(dispatch_effect.writes, ("received_p",))
                else:
                    self.assertEqual(dispatch_effect.reads, ("source_p",))
                    self.assertEqual(dispatch_effect.remote_writes, ("received_p",))
                self.assertTrue(serialize_runtime_config(config))
            activation_effect, = bwd.get_op("activation").tensor_effects
            self.assertEqual(activation_effect.writes, ("received_dp",))
            combine_effect, = bwd.get_op("combine").tensor_effects
            self.assertEqual(combine_effect.reads, activation_effect.writes)
            self.assertEqual(combine_effect.remote_writes, ("returned_dp",))

    def test_final_serializer_rejects_invalid_options(self):
        """Unknown bits and a communication-only bit cannot enter a SwiGLU task."""
        _, config, _, _ = _build_runtime_artifacts(self.spec(weighted=False))
        index = next(i for i, task in enumerate(config.all_tasks) if task.task_type == TaskType.TASK_SWI_GLU)
        for flags in (8, 12, 0x80000000):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                config.all_tasks[index].extra_value_1 = flags
                serialize_runtime_config(config)

    def test_probability_operand_and_payload_rejections(self):
        """Reject missing, wrong-unit and wrong-direction operands and mixed payloads."""
        _, config, _, _ = _build_runtime_artifacts(self.spec())
        original = next(t for t in config.all_tasks if t.task_type == TaskType.TASK_SWI_GLU)
        for field, value in (("data_type", 2), ("input_position", 25), ("base_ptr_offset", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                task = TaskDescC.from_buffer_copy(bytes(original))
                setattr(task.outputs[1], field, value)
                validate_task_options(task)
        for count in (0, 1, 5):
            with self.subTest(outputs=count), self.assertRaises(ValueError):
                task = TaskDescC.from_buffer_copy(bytes(original))
                task.num_outputs = count
                validate_task_options(task)
        task = TaskDescC.from_buffer_copy(bytes(original))
        task.task_type = TaskType.TASK_SHMEM_PUT_MEM_SIGNAL
        task.extra_value_1 = 12
        with self.assertRaises(ValueError):
            validate_task_options(task)
        task.task_type = TaskType.TASK_SHMEM_GET_MEM
        task.extra_value_1 = 8
        with self.assertRaises(ValueError):
            validate_task_options(task)

    def test_scalar_lowering_preserves_token_queues_and_events(self):
        """No extra launches, task IDs or producer credits arise from scalar effects."""
        for mode in ("push", "pull"):
            for tokens in (128, 131072):
                spec = replace(self.spec(mode), local_num_tokens=tokens)
                _, forward, _, backward = _build_runtime_artifacts(spec)
                _, base_forward, _, base_backward = _build_runtime_artifacts(
                    replace(spec, apply_probs_before_fc2=False))
                for current, base in ((forward, base_forward), (backward, base_backward)):
                    self.assertEqual(list(current.task_index_num), list(base.task_index_num))
                    self.assertEqual(list(current.all_event_num_triggers), list(base.all_event_num_triggers))
                    for queue in ("cube_task_indices", "vector_task_indices"):
                        self.assertEqual(list(getattr(current, queue)), list(getattr(base, queue)))

    def test_diagnostic_copy_retains_validation(self):
        """Changing diagnostic mode cannot drop the host task ABI validator."""
        _, config, _, _ = _build_runtime_artifacts(self.spec(weighted=False))
        copied = copy_runtime_config(config)
        copied.diagnostic_mode = 1
        task = next(t for t in copied.all_tasks if t.task_type == TaskType.TASK_SWI_GLU)
        task.extra_value_1 = 8
        with self.assertRaises(ValueError):
            serialize_runtime_config(copied)
        self.assertTrue(serialize_runtime_config(config))

    def test_cube_pipeline_uses_stage_identity_and_independent_ready_policy(self):
        """Queue order follows logical stages even if physical parameter slots move."""
        spec = replace(self.spec(), local_num_tokens=131072)
        graph, config, _, _ = _build_runtime_artifacts(spec)
        moved = copy_runtime_config(config)
        # Deliberately alias every physical output slot. Stage identity still
        # distinguishes Up/Down and must reproduce the original queue exactly.
        for task in moved.all_tasks:
            task.outputs[0].input_position = 0
        topology = _build_task_values(spec)
        pipeline_cube_queue(moved, graph, topology, spec.num_cube_cores, forward=True)
        self.assertEqual(list(moved.cube_task_indices), list(config.cube_task_indices))
        policy = MegaMoeSchedulePolicy(vector_ready_queue=False, pipeline_vector=True, pipeline_cube=True)
        policy.apply(moved, graph, topology, spec.num_cube_cores, forward=True)
        self.assertEqual(moved.queue_layout, 0)
        self.assertEqual(list(moved.cube_task_indices), list(config.cube_task_indices))

    def test_activation_node_rename_preserves_plan(self):
        """Changing the node name preserves probability operands and scheduled tasks."""
        def _rename_activation(*args, **kwargs):
            node = build_activation_node(*args, **kwargs)
            node.name = "renamed_" + node.name
            return node

        specs = (replace(self.spec(), local_num_tokens=131072, lowering="compact"),
                 replace(self.spec(), architecture=3510))
        for spec in specs:
            with self.subTest(architecture=spec.architecture):
                baseline = build_mega_moe_plan(spec, "cpu")
                with (
                    patch.object(forward_graph, "build_activation_node", _rename_activation),
                    patch.object(backward_graph, "build_activation_node", _rename_activation),
                ):
                    candidate = build_mega_moe_plan(spec, "cpu")
                for direction, name in (("forward", "swiglu"), ("backward", "swiglu_grad")):
                    old_graph = getattr(baseline, direction + "_graph")
                    new_graph = getattr(candidate, direction + "_graph")
                    self.assertIs(old_graph.get_op("activation"), old_graph.get_op(name))
                    self.assertEqual(new_graph.get_op("activation").name, "renamed_" + name)
                for field in (
                    "fwd_runtime_config_tensor", "bwd_runtime_config_tensor", "swiglu_tiling", "swiglu_grad_tiling",
                ):
                    self.assertTrue(getattr(baseline, field).equal(getattr(candidate, field)), field)
