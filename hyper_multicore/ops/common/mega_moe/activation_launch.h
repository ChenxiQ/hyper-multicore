/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_ACTIVATION_LAUNCH_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_ACTIVATION_LAUNCH_H_

#include "task_options.h"

namespace MulticoreRuntime {

// The launch tiling carries the byte count of a separate UINT8 activation input.
constexpr int64_t SWIGLU_RECORD_BYTES = 80;
constexpr int64_t SITU_PARAMETER_BYTES = 2 * sizeof(float);
constexpr int64_t POWLU_HEADER_BYTES = 32;
constexpr int64_t POWLU_TABLE_BYTES = 2 * 8192 * sizeof(float);

// Called before the worker's direction-specific switch. Non-activation tasks
// must not inspect activation ports or pay for runtime/launch metadata reads.
template <bool Backward>
__aicore__ inline bool IsActivationLaunchValid(const TaskDesc &task, GM_ADDR *inputs, GM_ADDR config,
                                               GM_ADDR launchTiling, uint32_t worker, bool bf16) {
  const auto kind = task.task_type;
  const bool swiglu = kind == TaskType::TASK_SWI_GLU || kind == TaskType::TASK_SWI_GLU_GRAD;
  const bool situ = IsSituGluTask(task);
  if (!swiglu && !situ && !IsPowLUTask(task)) return true;

  constexpr uint32_t port = Backward ? 24U : 18U;
  if (task.tiling_data_position != port || task.tiling_data_offset != 0 ||
      config == nullptr || launchTiling == nullptr || inputs[port] == nullptr) return false;

  const auto *header = reinterpret_cast<__gm__ const RuntimeHeader *>(config);
  const uint32_t family = header->protocol_version & ~1U;  // Low bit selects Pull.
  const int64_t bytes = getExtraValueFromTiling(launchTiling, 8);
  if (swiglu) {
    // Only SwiGLU may write a tail record, following the shared default.
    const int64_t workers = header->num_workers;
    return kind == (Backward ? TaskType::TASK_SWI_GLU_GRAD : TaskType::TASK_SWI_GLU) &&
           family == 0 && worker < workers && bytes >= (workers + 1) * SWIGLU_RECORD_BYTES &&
           bytes % SWIGLU_RECORD_BYTES == 0;
  }
  if (!bf16) return false;
  if (situ) {
    return kind == (Backward ? TaskType::TASK_SITU_GLU_GRAD : TaskType::TASK_SITU_GLU) &&
           family == SITU_RUNTIME_PROTOCOL_VERSION && bytes == SITU_PARAMETER_BYTES;
  }
  return kind == (Backward ? TaskType::TASK_POWLU_GRAD : TaskType::TASK_POWLU) &&
         family == POWLU_RUNTIME_PROTOCOL_VERSION &&
         bytes == POWLU_HEADER_BYTES + (Backward ? POWLU_TABLE_BYTES : 0);
}

}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_ACTIVATION_LAUNCH_H_
