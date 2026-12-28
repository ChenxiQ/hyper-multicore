/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_HPP_
#define HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_HPP_

#include "powlu_common.hpp"

namespace powlu {
template <class P>
class PowLU : private PowLUCommon {
  static constexpr uint32_t UB_BYTES = (COLUMN_CONTROL_SLOT + 1) * TILE_ELEMENTS * sizeof(float);
  static constexpr uint32_t PACKED_UB_BYTES =
    (FWD_CONTROL_SLOT * FORWARD_ELEMENTS + FWD_CONTROL_ELEMENTS) * sizeof(float);
  static_assert(PACKED_UB_BYTES <= MAX_UB_BYTES && UB_BYTES <= MAX_UB_BYTES);
  GlobalTensor<BF> z;
  GlobalTensor<P> prob;

  template <bool Packed, uint32_t Stride = TILE_ELEMENTS>
  __aicore__ inline void Compute(int64_t row, int64_t col, uint32_t len, uint16_t count, float p) {
    const uint32_t k = (len * count + VECTOR_ELEMENTS - 1) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    const int64_t i = row * 2 * h + col;
    const int64_t j = row * h + col;
    Activate<Stride>(i, len, k, count);
    auto y = Vec<Stride>(5);
    if constexpr (Packed) {
      ApplyWeights<Stride, P>(y, len, count);
    } else {
      Muls(y, y, p, k);
    }
    if constexpr (Stride != TILE_ELEMENTS) {
      auto raw = Vec<Stride>(0).template ReinterpretCast<BF>();
      Cast(raw, y, RoundMode::CAST_RINT, k);
      PipeBarrier<PIPE_ALL>();
      DataCopy(z[j], raw, k);
    } else {
      auto raw = Vec(10).template ReinterpretCast<BF>();
      Cast(raw, y, RoundMode::CAST_RINT, len);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPad(z[j], raw, desc);
    }
  }

  template <uint32_t Stride>
  __aicore__ inline void PackedRows(int64_t first, int64_t end, uint32_t batch, uint32_t width) {
    for (int64_t row = first; row < end; row += batch) {
      uint16_t count = end - row < batch ? end - row : batch;
      LoadWeights<Stride>(prob[row], count);
      Compute<true, Stride>(row, 0, width, count, 0.f);
    }
    if constexpr (Stride != TILE_ELEMENTS) PipeBarrier<PIPE_ALL>();
  }

 public:
  __aicore__ inline void Init(TPipe &pipe, GM_ADDR input, GM_ADDR router, GM_ADDR output, int64_t n, int64_t width,
                              float power) {
    InitInput(pipe, input, n, width, power,
              width <= TILE_ELEMENTS && width % VECTOR_ELEMENTS == 0 ? PACKED_UB_BYTES : UB_BYTES);
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ P *>(router));
    z.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(output));
  }

  __aicore__ inline void Process(int64_t worker, int64_t workers) {
    // Only short, aligned rows benefit from strided DMA. Keep a scalar
    // weight across all column tiles of a wide row.
    const uint32_t batch = RowsPerTile(FORWARD_ELEMENTS);
    if (batch != 0) {
      const int64_t base = rows / workers, extra = rows % workers;
      const int64_t first = worker * base + (worker < extra ? worker : extra);
      const int64_t end = first + base + (worker < extra);
      PackedRows<FORWARD_ELEMENTS>(first, end, batch, static_cast<uint32_t>(h));
      return;
    }
    for (int64_t row = worker; row < rows; row += workers) {
      auto weight = Vec(1);
      LoadScalar(weight, prob[row], 1);
      float p = weight.GetValue(0);
      PipeBarrier<PIPE_ALL>();
      for (int64_t col = 0; col < h; col += TILE_ELEMENTS) {
        Compute<false>(row, col, (h - col < TILE_ELEMENTS) ? uint32_t(h - col) : TILE_ELEMENTS, 1, p);
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
};
}  // namespace powlu

#endif  // HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_HPP_
