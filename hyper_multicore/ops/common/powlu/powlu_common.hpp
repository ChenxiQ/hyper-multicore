/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_COMMON_HPP_
#define HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_COMMON_HPP_

#include "kernel_operator.h"

namespace powlu {
using namespace AscendC;
using BF = bfloat16_t;

// Shared tile layout. The caller owns the pipe and logical worker mapping.
class PowLUCommon {
 protected:
  static constexpr uint32_t TILE_ELEMENTS = 2048;
  static constexpr uint32_t FORWARD_ELEMENTS = 5120;
  static constexpr uint32_t GRAD_ELEMENTS = 2560;
  // Pad backward planes in units of one FP32 vector. Logical row and
  // column limits stay at GRAD_ELEMENTS and TILE_ELEMENTS, including BF16 DMA offsets.
  static constexpr uint32_t VECTOR_ELEMENTS = 64;
  static constexpr uint32_t COLUMN_GRAD_PITCH = TILE_ELEMENTS + VECTOR_ELEMENTS;
  static constexpr uint32_t PACKED_GRAD_PITCH = GRAD_ELEMENTS + VECTOR_ELEMENTS;
  // Offsets and pitches are in FP32 elements. Each shifted plane moves
  // back by at most one vector, so its left neighbour still fits.
  static constexpr uint32_t MAX_ROWS = 16;
  static constexpr uint32_t MAX_UB_BYTES = 184 * 1024;
  static constexpr uint32_t FWD_CONTROL_SLOT = 9;
  static constexpr uint32_t GRAD_CONTROL_SLOT = 11;
  static constexpr uint32_t COLUMN_CONTROL_SLOT = 12;
  static constexpr uint32_t FWD_CONTROL_ELEMENTS = 256;
  static constexpr uint32_t MASK_BITS_PER_WORD = 32;
  static_assert(sizeof(float) == 2 * sizeof(BF));
  static_assert(VECTOR_ELEMENTS * sizeof(float) == 256);
  static_assert(TILE_ELEMENTS % VECTOR_ELEMENTS == 0 && GRAD_ELEMENTS % VECTOR_ELEMENTS == 0 &&
                FORWARD_ELEMENTS % VECTOR_ELEMENTS == 0);
  static_assert(COLUMN_GRAD_PITCH >= TILE_ELEMENTS + VECTOR_ELEMENTS &&
                PACKED_GRAD_PITCH >= GRAD_ELEMENTS + VECTOR_ELEMENTS);
  static_assert(COLUMN_GRAD_PITCH % VECTOR_ELEMENTS == 0 && PACKED_GRAD_PITCH % VECTOR_ELEMENTS == 0);
  static_assert(FORWARD_ELEMENTS / MASK_BITS_PER_WORD + 2 * MAX_ROWS <= FWD_CONTROL_ELEMENTS);
  static_assert(MAX_ROWS * sizeof(BF) % 32 == 0, "weight buffers must include DMA padding");

  TBuf<TPosition::VECCALC> storage;
  GlobalTensor<BF> x;
  int64_t rows, h;
  float m;

  __aicore__ inline void InitInput(TPipe &pipe, GM_ADDR input, int64_t n, int64_t width, float power, uint32_t bytes) {
    rows = n;
    h = width;
    m = power;
    pipe.InitBuffer(storage, bytes);
    x.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(input));
  }

  // The slot lifetime table in docs/design/powlu_design.md covers each
  // layout. Slot 9 retains the activation while slot 7 is reused for dz.
  template <uint32_t Stride = TILE_ELEMENTS>
  __aicore__ inline LocalTensor<float> Vec(uint32_t slot) {
    if constexpr (Stride == GRAD_ELEMENTS || Stride == COLUMN_GRAD_PITCH) {
      // Stagger simultaneous vector reads. Reclaim one padding vector
      // at these slots without overlapping either adjacent plane.
      constexpr uint32_t pitch = Stride == GRAD_ELEMENTS ? PACKED_GRAD_PITCH : COLUMN_GRAD_PITCH;
      const bool shift = (slot == 3 || slot == 4 || (slot >= 7 && slot <= 13 && slot != 9));
      return storage.Get<float>()[slot * pitch - (shift ? VECTOR_ELEMENTS : 0)];
    }
    return storage.Get<float>()[slot * Stride];
  }

  template <uint32_t Stride>
  __aicore__ inline LocalTensor<float> Control() {
    constexpr uint32_t slot = Stride == FORWARD_ELEMENTS
                                ? FWD_CONTROL_SLOT
                                : (Stride == GRAD_ELEMENTS ? GRAD_CONTROL_SLOT : COLUMN_CONTROL_SLOT);
    return Vec<Stride>(slot);
  }

  // Limit a batch to 16 whole, vector-aligned rows. A column tail
  // or a row spanning multiple tiles retains the single-row algorithm.
  __aicore__ inline uint32_t RowsPerTile(uint32_t capacityLimit) {
    if (h > TILE_ELEMENTS || h % VECTOR_ELEMENTS != 0) return 0;
    uint32_t capacity = capacityLimit / static_cast<uint32_t>(h);
    return capacity > MAX_ROWS ? MAX_ROWS : capacity;
  }

  // A bit per lane, followed by up to 16 FP32 probabilities.
  template <uint32_t Stride>
  __aicore__ inline LocalTensor<float> Weights() {
    return Control<Stride>()[Stride / MASK_BITS_PER_WORD];
  }

  template <uint32_t Stride>
  __aicore__ inline void WeightRows(LocalTensor<float> data, uint32_t len, uint32_t count) {
    auto p = Weights<Stride>();
    for (uint32_t i = 0; i < count; ++i) {
      auto row = data[i * len];
      Muls(row, row, p.GetValue(i), len);
    }
  }

  // Keep the input and output planes disjoint so the next MTE2
  // reads can overlap the previous MTE3 writes. Issue both transfers
  // before waiting so that the two planes share one synchronization.
  template <bool Store, uint32_t Stride>
  __aicore__ inline void CopyPair(GlobalTensor<BF> gm, LocalTensor<float> gate, LocalTensor<float> up, uint16_t count) {
    auto raw = Vec<Stride>(Store ? 10 : 5).template ReinterpretCast<BF>();
    const uint32_t width = static_cast<uint32_t>(h);
    const uint16_t blocks = width * sizeof(BF) / 32;
    const uint32_t lanes = count * width;
    if constexpr (Store) {
      Cast(raw, gate, RoundMode::CAST_RINT, lanes);
      Cast(raw[Stride], up, RoundMode::CAST_RINT, lanes);
      PipeBarrier<PIPE_ALL>();
      DataCopyParams desc{count, blocks, 0, blocks};
      DataCopy(gm, raw, desc);
      DataCopy(gm[width], raw[Stride], desc);
    } else {
      DataCopyParams desc{count, blocks, blocks, 0};
      DataCopy(raw, gm, desc);
      DataCopy(raw[Stride], gm[width], desc);
      PipeBarrier<PIPE_ALL>();
      Cast(gate, raw, RoundMode::CAST_NONE, lanes);
      Cast(up, raw[Stride], RoundMode::CAST_NONE, lanes);
      PipeBarrier<PIPE_V>();  // slot 5 becomes t
    }
  }

  // Place BF16 weights after the FP32 weights, clear of the sign mask.
  // Both probability formats share the plane input fence.
  template <uint32_t Stride, class P>
  __aicore__ inline void LoadWeights(GlobalTensor<P> prob, uint16_t count) {
    if constexpr (sizeof(P) == sizeof(float)) {
      DataCopyExtParams desc{1, count * uint32_t(sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0};
      DataCopyPad(Weights<Stride>(), prob, desc, pad);
    } else {
      DataCopyExtParams desc{1, count * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
      DataCopyPad(Weights<Stride>()[MAX_ROWS].template ReinterpretCast<BF>(), prob, desc, pad);
    }
  }

  template <uint32_t Stride, class P>
  __aicore__ inline void ApplyWeights(LocalTensor<float> data, uint32_t len, uint16_t count) {
    if constexpr (sizeof(P) != sizeof(float)) {
      auto p = Weights<Stride>();
      Cast(p, p[MAX_ROWS].template ReinterpretCast<BF>(), RoundMode::CAST_NONE, count);
      PipeBarrier<PIPE_ALL>();
    }
    WeightRows<Stride>(data, len, count);
  }

  // Load a scalar weight on the column path.
  template <class T>
  __aicore__ inline void LoadScalar(LocalTensor<float> out, GlobalTensor<T> in, uint32_t size, uint16_t count = 1) {
    uint32_t bytes = size * uint32_t(sizeof(T));
    DataCopyExtParams desc{count, bytes, count > 1 ? bytes : 0u, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 4) {
      DataCopyPad(out, in, desc, pad);
      PipeBarrier<PIPE_ALL>();
    } else {
      auto raw = Vec(0).template ReinterpretCast<BF>();
      DataCopyPad(raw, in, desc, pad);
      PipeBarrier<PIPE_ALL>();
      Cast(out, raw, RoundMode::CAST_NONE, size * count);
      PipeBarrier<PIPE_ALL>();
    }
  }

  template <class T>
  __aicore__ inline void StoreScalar(GlobalTensor<T> out, LocalTensor<float> in, uint32_t size, uint16_t count = 1) {
    uint32_t bytes = size * uint32_t(sizeof(T));
    DataCopyExtParams desc{count, bytes, 0, count > 1 ? bytes : 0u, 0};
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 4) {
      DataCopyPad(out, in, desc);
      PipeBarrier<PIPE_ALL>();
    } else {
      auto raw = Vec(0).template ReinterpretCast<BF>();
      Cast(raw, in, RoundMode::CAST_RINT, size * count);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(out, raw, desc);
      PipeBarrier<PIPE_ALL>();
    }
  }

  // Forward batches recycle the root as the sigmoid and slot 0 as output.
  // Backward keeps the activation in slot 9. FP32 dp selects its high
  // coefficient later, so it skips the analytic a*u product in slot 5.
  template <uint32_t Stride, bool WithUp = true>
  __aicore__ inline void Activate(int64_t i, uint32_t len, uint32_t k, uint16_t count) {
    auto g = Vec<Stride>(1), u = Vec<Stride>(2), s = Vec<Stride>(3), ones = Vec<Stride>(4);
    auto t = Vec<Stride>(5), r = Vec<Stride>(Stride == FORWARD_ELEMENTS ? 3 : 6), e = Vec<Stride>(7),
         logt = Vec<Stride>(8);
    auto a = Vec<Stride>(Stride == FORWARD_ELEMENTS ? 6 : 9);
    auto tmp = Vec<Stride>(Stride == FORWARD_ELEMENTS ? 0 : 10);
    auto positive = Control<Stride>().template ReinterpretCast<uint8_t>();
    if constexpr (Stride == GRAD_ELEMENTS || Stride == FORWARD_ELEMENTS) {
      CopyPair<false, Stride>(x[i], g, u, count);
    } else {
      // A partial column tile need not be block aligned. Both
      // transfers (and dz in backward) share the same input fence.
      auto raw = Vec<Stride>(5).template ReinterpretCast<BF>();
      DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
      DataCopyPad(raw, x[i], desc, pad);
      DataCopyPad(raw[TILE_ELEMENTS], x[i + h], desc, pad);
      PipeBarrier<PIPE_ALL>();
      Cast(g, raw, RoundMode::CAST_NONE, len);
      Cast(u, raw[TILE_ELEMENTS], RoundMode::CAST_NONE, len);
      PipeBarrier<PIPE_V>();
    }
    Duplicate(ones, 1.f, k);
    CompareScalar(positive, g, 0.f, CMPMODE::GT, k);
    if constexpr (Stride == GRAD_ELEMENTS || Stride == COLUMN_GRAD_PITCH) {
      Select(t, positive, g, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, k);
    } else {
      Select(t, positive, g, ones, SELMODE::VSEL_TENSOR_TENSOR_MODE, k);
    }
    Sqrt(r, t, k);
    Adds(tmp, r, 1.f, k);
    Duplicate(e, m, k);
    Div(e, e, tmp, k);
    Ln(logt, t, k);
    Mul(a, logt, e, k);
    Exp(a, a, k);
    Select(a, positive, a, g, SELMODE::VSEL_TENSOR_TENSOR_MODE, k);
    Muls(s, g, -1.f, k);
    Exp(s, s, k);
    Adds(s, s, 1.f, k);
    Div(s, ones, s, k);
    Mul(a, a, s, k);
    if constexpr (WithUp) Mul(t, a, u, k);
  }
};
}  // namespace powlu

#endif  // HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_COMMON_HPP_
