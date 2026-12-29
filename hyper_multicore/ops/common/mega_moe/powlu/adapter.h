/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_

#include "kernel_operator.h"
#include "../activation_launch.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(__DAV_CUBE__)
#include "../../powlu/powlu.hpp"
#include "../../powlu/powlu_grad.hpp"
#endif

namespace MulticoreRuntime {

// The worker owns this row interval and handles probability weighting.
template <bool Backward>
__aicore__ inline void RunPowLUTile(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows, int64_t width,
                                    GM_ADDR record) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(__DAV_CUBE__)
  const float m = *reinterpret_cast<__gm__ const float *>(record);
  if (m != 1.0f && m != 2.0f && m != 2.5f && m != 3.5f && m != 7.0f) AscendC::Trap();
  AscendC::TPipe pipe;
  if constexpr (Backward) {
    powlu::PowLUGrad kernel;
    kernel.Init(pipe, input, gradient, output, rows, width, m);
    kernel.Process(0, 1);
  } else {
    powlu::PowLU kernel;
    kernel.Init(pipe, input, output, rows, width, m);
    kernel.Process(0, 1);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
#else
  AscendC::Trap();
#endif
}
}  // namespace MulticoreRuntime

#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_POWLU_ADAPTER_H_
