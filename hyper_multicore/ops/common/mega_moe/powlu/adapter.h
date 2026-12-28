/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_

#include "kernel_operator.h"
#include "../probability_workspace.h"
#include "../activation_launch.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(__DAV_CUBE__)
#include "../../powlu/powlu.hpp"
#include "../../powlu/powlu_grad.hpp"
#endif

namespace MulticoreRuntime {

// BF16 activation tiling is a single immutable record shared by all workers.
// Keep the compensation table on a DMA boundary after the scalar parameter.
struct PowLUParameters {
  float m;
  uint32_t reserved[7];
};
static_assert(sizeof(PowLUParameters) == POWLU_HEADER_BYTES);

// The worker has validated the launch and record extent before dispatch.
__aicore__ inline float ReadPowLUParameters(GM_ADDR record) {
  const float m = reinterpret_cast<__gm__ const PowLUParameters *>(record)->m;
  if (m != 1.0f && m != 2.0f && m != 2.5f && m != 3.5f && m != 7.0f) AscendC::Trap();
  return m;
}

// Rows have already been distributed across task lanes. One physical worker
// owns this whole interval. The FP32 probability plane is always contiguous.
template <bool Backward>
__aicore__ inline void RunPowLUTile(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, GM_ADDR workspace, int64_t stride,
                                    int64_t row, int64_t rows, int64_t width, GM_ADDR record, float m) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(__DAV_CUBE__)
  if (row < 0 || rows <= 0 || row > stride - rows) AscendC::Trap();
  GM_ADDR p = ProbabilityPlane(workspace, stride, ProbabilityLayout::RECEIVED) + row * sizeof(float);
  AscendC::TPipe pipe;
  if constexpr (Backward) {
    GM_ADDR dp = ProbabilityPlane(workspace, stride, ProbabilityLayout::RECEIVED_GRADIENT) + row * sizeof(float);
    powlu::PowLUGrad<float> kernel;
    kernel.Init(pipe, input, p, gradient, output, dp, record + sizeof(PowLUParameters), rows, width, m);
    kernel.Process(0, 1);
  } else {
    powlu::PowLU<float> kernel;
    kernel.Init(pipe, input, p, output, rows, width, m);
    kernel.Process(0, 1);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
#else
  AscendC::Trap();
#endif
}
}  // namespace MulticoreRuntime

#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_
