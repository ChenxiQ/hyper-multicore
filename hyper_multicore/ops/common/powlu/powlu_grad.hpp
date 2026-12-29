/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_
#define HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_

#include "powlu_common.hpp"

namespace powlu {
class PowLUGrad : private PowLUCommon {
  // Both layouts need slots 0..10 and a sign mask in their control slot.
  static constexpr uint32_t UB_BYTES =
    (GRAD_CONTROL_SLOT * PACKED_GRAD_PITCH + GRAD_ELEMENTS / MASK_BITS_PER_WORD) * sizeof(float);
  static_assert(UB_BYTES <= MAX_UB_BYTES);
  static_assert((COLUMN_CONTROL_SLOT * COLUMN_GRAD_PITCH + TILE_ELEMENTS / MASK_BITS_PER_WORD) * sizeof(float) <=
                UB_BYTES);
  GlobalTensor<BF> dy;
  GlobalTensor<BF> dx;

  template <uint32_t Stride>
  __aicore__ inline void GateDerivative(LocalTensor<float> da, uint32_t k) {
    auto u = Vec<Stride>(2), s = Vec<Stride>(3), ones = Vec<Stride>(4);
    auto r = Vec<Stride>(6), e = Vec<Stride>(7), logt = Vec<Stride>(8), a = Vec<Stride>(9), tmp = Vec<Stride>(10);
    auto positive = Control<Stride>().template ReinterpretCast<uint8_t>();
    // d(g^e)/dg = g^(e-1) * e * (1 - sqrt(g)*log(g)/(2*(1+sqrt(g)))).
    // This form avoids dividing by tiny g or reusing an underflowed g^e.
    Div(r, r, tmp, k);
    Sub(tmp, ones, s, k);
    Mul(r, r, logt, k);
    // The last use of the constant was 1-s. Reuse it for 1-r/2.
    Axpy(ones, r, -0.5f, k);
    Mul(r, ones, e, k);
    Adds(e, e, -1.f, k);
    Mul(da, e, logt, k);
    Exp(da, da, k);
    Mul(da, da, r, k);
    Select(da, positive, da, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, k);
    Mul(da, da, s, k);
    Mul(r, tmp, a, k);
    Add(da, da, r, k);
    Mul(da, da, u, k);
  }

  template <uint32_t Stride = COLUMN_GRAD_PITCH>
  __aicore__ inline void Compute(int64_t row, int64_t col, uint32_t len, uint16_t count) {
    const uint32_t k = (len * count + VECTOR_ELEMENTS - 1) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    const int64_t i = row * 2 * h + col;
    const int64_t j = row * h + col;
    if constexpr (Stride == GRAD_ELEMENTS) {
      // Stage dy in slot 0 until the gate derivative frees slot 7.
      DataCopy(storage.Get<BF>(), dy[j], k);
    } else {
      DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
      DataCopyPad(storage.Get<BF>(), dy[j], desc, pad);
    }
    Activate<Stride, false>(i, len, k, count);
    auto dg = Vec<Stride>(5), du = Vec<Stride>(2), grad = Vec<Stride>(7);
    GateDerivative<Stride>(dg, k);
    // The derivative has consumed the exponent and up planes.
    PipeBarrier<PIPE_V>();
    Cast(grad, storage.Get<BF>(), RoundMode::CAST_NONE, len * count);
    Mul(dg, dg, grad, k);
    Mul(du, Vec<Stride>(9), grad, k);
    if constexpr (Stride == GRAD_ELEMENTS) {
      CopyPair<true, Stride>(dx[i], dg, du, count);
    } else {
      auto raw = Vec<Stride>(10).template ReinterpretCast<BF>();
      Cast(raw, dg, RoundMode::CAST_RINT, len);
      Cast(raw[TILE_ELEMENTS], du, RoundMode::CAST_RINT, len);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPad(dx[i], raw, desc);
      DataCopyPad(dx[i + h], raw[TILE_ELEMENTS], desc);
    }
  }

  template <uint32_t Stride>
  __aicore__ inline void PackedRows(int64_t first, int64_t end, uint32_t batch, uint32_t width) {
    for (int64_t row = first; row < end; row += batch) {
      uint16_t count = end - row < batch ? end - row : batch;
      Compute<Stride>(row, 0, width, count);
    }
    if constexpr (Stride != TILE_ELEMENTS) PipeBarrier<PIPE_ALL>();
  }

 public:
  __aicore__ inline void Init(TPipe &pipe, GM_ADDR input, GM_ADDR upstream, GM_ADDR output, int64_t n, int64_t width,
                              float power) {
    InitInput(pipe, input, n, width, power, UB_BYTES);
    dy.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(upstream));
    dx.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(output));
  }

  __aicore__ inline void Process(int64_t worker, int64_t workers) {
    const uint32_t batch = RowsPerTile(GRAD_ELEMENTS);
    if (batch != 0) {
      const int64_t base = rows / workers, extra = rows % workers;
      const int64_t first = worker * base + (worker < extra ? worker : extra);
      const int64_t end = first + base + (worker < extra);
      PackedRows<GRAD_ELEMENTS>(first, end, batch, static_cast<uint32_t>(h));
      return;
    }
    for (int64_t row = worker; row < rows; row += workers) {
      for (int64_t col = 0; col < h; col += TILE_ELEMENTS) {
        Compute<>(row, col, (h - col < TILE_ELEMENTS) ? uint32_t(h - col) : TILE_ELEMENTS, 1);
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
};
}  // namespace powlu

#endif  // HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_
