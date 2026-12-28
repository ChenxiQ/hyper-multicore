/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_
#define HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_

#include "powlu_common.hpp"

namespace powlu {
template <class P>
class PowLUGrad : private PowLUCommon {
  static constexpr bool PRECISE_DP = sizeof(P) == 4;
  static constexpr uint32_t TABLE_ENTRIES = 8192;
  // Both backward layouts end before the same optional coefficient table.
  // The column path reserves three scalar vectors after its 14 planes.
  static constexpr uint32_t SCALAR_SLOT = 14;
  static constexpr uint32_t SCALAR_VECTORS = 3;
  static constexpr uint32_t TABLE_OFFSET = SCALAR_SLOT * COLUMN_GRAD_PITCH + SCALAR_VECTORS * VECTOR_ELEMENTS;
  static constexpr uint32_t UB_BYTES = (TABLE_OFFSET + (PRECISE_DP ? 2 * TABLE_ENTRIES : 0)) * sizeof(float);

  // Packed reductions reserve a 32-byte output block per row for ReduceSum.
  static constexpr uint32_t BLOCK_ELEMENTS = 32 / sizeof(float);
  static constexpr uint32_t ROW_MAX_OFFSET = 128;
  static constexpr uint32_t DP_HIGH_OFFSET = 256;
  static constexpr uint32_t DP_LOW_OFFSET = 384;
  static constexpr uint32_t CONTROL_END = DP_LOW_OFFSET + MAX_ROWS * BLOCK_ELEMENTS;
  static_assert(GRAD_ELEMENTS / MASK_BITS_PER_WORD + 2 * MAX_ROWS <= ROW_MAX_OFFSET);
  static_assert(ROW_MAX_OFFSET + MAX_ROWS <= DP_HIGH_OFFSET && DP_HIGH_OFFSET + MAX_ROWS <= DP_LOW_OFFSET);
  static_assert(ROW_MAX_OFFSET % BLOCK_ELEMENTS == 0 && DP_HIGH_OFFSET % BLOCK_ELEMENTS == 0 &&
                DP_LOW_OFFSET % BLOCK_ELEMENTS == 0);
  // Use the unshifted start as an upper bound even if the control slot moves back.
  static_assert(GRAD_CONTROL_SLOT * PACKED_GRAD_PITCH + CONTROL_END <= TABLE_OFFSET);
  static_assert(TABLE_OFFSET % VECTOR_ELEMENTS == 0 && TABLE_ENTRIES % VECTOR_ELEMENTS == 0);
  static_assert(TILE_ELEMENTS <= VECTOR_ELEMENTS * MASK_BITS_PER_WORD, "column mask must fit one Scalar vector");
  static_assert(UB_BYTES <= MAX_UB_BYTES, "A3 reserves the last 8 KiB for vector scratch");
  GlobalTensor<BF> dx, dz;
  GlobalTensor<P> prob, dp;

  // Slot 0 is free between DMA operations. Reuse it for the coarse parts.
  // The last three vector registers hold scalar reduction outputs.
  __aicore__ inline LocalTensor<float> Scalar(uint32_t i) {
    return Vec<COLUMN_GRAD_PITCH>(SCALAR_SLOT)[i * VECTOR_ELEMENTS];
  }

  // The high part, u and dz each have 8 significant bits, so their product
  // still fits FP32 exactly in the normal range. Preserve the (a*u)*dz order.
  // Keep the remaining activation bits separate until after grid splitting.
  template <uint32_t Stride>
  __aicore__ inline void PreciseTerms(LocalTensor<float> g, LocalTensor<float> u, LocalTensor<float> grad,
                                      LocalTensor<float> y, uint32_t k) {
    auto table = storage.Get<float>()[TABLE_OFFSET];
    // The packed path has consumed sigmoid (slot 3). Column tiles
    // keep sigmoid live for dg and restore the ones in slot 4 below.
    auto tmp = Vec<Stride>(0), high = Vec<Stride>(Stride == GRAD_ELEMENTS ? 3 : 4);
    auto work = Vec<Stride>(Stride == GRAD_ELEMENTS ? 6 : 11);
    auto index = tmp.template ReinterpretCast<uint32_t>();
    // For positive g the maximum is g. Negative g maps to |g| * 2^32.
    // Only the table interval is consumed, with bounded indices for all lanes.
    // BF16 represented as FP32 has 16 zero low bits. Extract bits 28..16
    // and scale by sizeof(float) to get aligned byte offsets for Gather.
    Muls(tmp, g, -0x1p32f, k);
    Max(tmp, g, tmp, k);
    ShiftLeft(index, index, 3u, k);
    ShiftRight(index, index, 17u, k);
    Gather(high, table, index, 0, k);
    // Select the coefficient before multiplying. The analytic fallback
    // and the table result then share the same (a * u) * dz instructions.
    Abs(g, g, k);
    Maxs(work, g, 0x1p-18f, k);
    Mins(work, work, 0x1.fep13f, k);
    // Packed rows have consumed the sign mask. Column tiles still need
    // it for dg, so use one 256-byte scratch block for at most 2048 bits.
    auto mask = (Stride == GRAD_ELEMENTS ? Control<Stride>() : Scalar(0)).template ReinterpretCast<uint8_t>();
    Compare(mask, g, work, CMPMODE::EQ, k);
    Gather(g, table[TABLE_ENTRIES], index, 0, k);
    Select(y, mask, high, Vec<Stride>(9), SELMODE::VSEL_TENSOR_TENSOR_MODE, k);
    Mul(y, y, u, k);
    Mul(y, y, grad, k);
    Mul(g, g, u, k);
    Mul(g, g, grad, k);
    Select(g, mask, g, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, k);
    if constexpr (Stride != GRAD_ELEMENTS) Duplicate(high, 1.f, k);  // restore ones for dg
  }

  // Split on a shared binary grid. The coarse parts have enough headroom
  // to sum exactly within a tile. Keep residuals across tile boundaries.
  __aicore__ inline void AccumulateTile(LocalTensor<float> values, uint32_t len) {
    auto work = Vec<COLUMN_GRAD_PITCH>(11), sum = Scalar(0), acc = Scalar(1), fine = Scalar(2);
    auto coarse = Vec<COLUMN_GRAD_PITCH>(0);
    Abs(coarse, values, len);
    ReduceMax(sum, coarse, work, len, false);
    PipeBarrier<PIPE_ALL>();
    const float shift = sum.GetValue(0) * (2 * TILE_ELEMENTS);
    PipeBarrier<PIPE_ALL>();
    if (shift < 3.0e38f) {
      Adds(coarse, values, shift, len);
      Adds(coarse, coarse, -shift, len);
      Sub(values, values, coarse, len);
      ReduceSum(sum, coarse, work, len);
      Add(acc, acc, sum, 1);
    }
    if constexpr (PRECISE_DP) {
      Add(values, values, Vec<COLUMN_GRAD_PITCH>(1), len);
    }
    ReduceSum(sum, values, work, len);
    Add(fine, fine, sum, 1);
  }

  // The coarse terms share a binary grid and sum exactly. Keep both
  // stages of this sum on the vector pipe. The residuals still require
  // the original ReduceSum order. Each row needs at most 32 partials.
  template <uint32_t Stride>
  __aicore__ inline void ReduceRows(uint32_t len, uint16_t count) {
    constexpr uint32_t lanes = VECTOR_ELEMENTS;
    constexpr uint32_t pitch = 32;
    static_assert(TILE_ELEMENTS / lanes <= pitch);
    static_assert(2 * MAX_ROWS * pitch <= Stride);
    auto values = Vec<Stride>(5), coarse = Vec<Stride>(0);
    auto work = Vec<Stride>(Stride == GRAD_ELEMENTS ? 6 : 11);
    auto fine = work[MAX_ROWS * pitch];
    auto maxima = Control<Stride>()[ROW_MAX_OFFSET], high = Control<Stride>()[DP_HIGH_OFFSET],
         low = Control<Stride>()[DP_LOW_OFFSET];
    const uint32_t groups = len / lanes;
    Abs(coarse, values, len * count);
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < count; ++i) {
      WholeReduceMax(work[i * pitch], coarse[i * len], lanes, groups, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    WholeReduceMax(maxima, work, groups, count, 1, 1, pitch / 8, ReduceOrder::ORDER_ONLY_VALUE);
    // u is dead after the dp products. Compute both input gradients
    // before the scalar wait, leaving the unweighted dp planes intact.
    auto grad = Vec<Stride>(7), da = Vec<Stride>(8);
    ApplyWeights<Stride, P>(grad, len, count);
    Mul(Vec<Stride>(2), Vec<Stride>(9), grad, len * count);
    Mul(da, da, grad, len * count);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t offset = i * len;
      auto v = values[offset], c = coarse[offset];
      const float shift = maxima.GetValue(i) * (2 * TILE_ELEMENTS);
      if (shift < 3.0e38f) {
        Adds(c, v, shift, len);
        Adds(c, c, -shift, len);
      } else {
        Duplicate(c, 0.f, len);
      }
    }
    PipeBarrier<PIPE_V>();
    Sub(values, values, coarse, len * count);
    if constexpr (PRECISE_DP) {
      Add(values, values, Vec<Stride>(1), len * count);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < count; ++i) {
      WholeReduceSum(work[i * pitch], coarse[i * len], lanes, groups, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
    WholeReduceSum(high, work, groups, count, 1, 1, pitch / 8);
    for (uint32_t i = 0; i < count; ++i) {
      ReduceSum(low[i * BLOCK_ELEMENTS], values[i * len], fine, len);
    }
    WholeReduceSum(fine, low, 1, count, 1, 1, 1);
    PipeBarrier<PIPE_V>();
    Add(high, high, fine, count);
    if constexpr (!PRECISE_DP) {
      Cast(low.template ReinterpretCast<BF>(), high, RoundMode::CAST_RINT, count);
    }
  }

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

  template <bool Packed, uint32_t Stride = COLUMN_GRAD_PITCH>
  __aicore__ inline void Compute(int64_t row, int64_t col, uint32_t len, uint16_t count, float p) {
    const uint32_t k = (len * count + VECTOR_ELEMENTS - 1) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    const int64_t i = row * 2 * h + col;
    const int64_t j = row * h + col;
    if constexpr (Stride == GRAD_ELEMENTS) {
      // Stage dz in slot 0 until the gate derivative frees slot 7.
      DataCopy(storage.Get<BF>(), dz[j], k);
    } else {
      DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
      DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
      DataCopyPad(storage.Get<BF>(), dz[j], desc, pad);
    }
    Activate<Stride, !PRECISE_DP>(i, len, k, count);
    auto y = Vec<Stride>(5);
    auto g = Vec<Stride>(1), u = Vec<Stride>(2), a = Vec<Stride>(9);
    auto grad = Vec<Stride>(Stride == GRAD_ELEMENTS ? 7 : 13);
    auto da = Vec<Stride>(Stride == GRAD_ELEMENTS ? 8 : 11);
    if constexpr (Stride == GRAD_ELEMENTS) {
      // Retire r/e before the reduction. The last use of logt writes
      // da in place, leaving slot 6 for scratch and slot 7 for dz.
      GateDerivative<Stride>(da, k);
      Cast(grad, storage.Get<BF>(), RoundMode::CAST_NONE, k);
      PipeBarrier<PIPE_V>();  // slot 0 becomes the index buffer
    } else {
      Cast(grad, storage.Get<BF>(), RoundMode::CAST_NONE, len);
      PipeBarrier<PIPE_V>();
    }
    if constexpr (PRECISE_DP) {
      PreciseTerms<Stride>(g, u, grad, y, k);
    } else {
      Mul(y, y, grad, k);
    }
    // Reduce only valid lanes. dp is independent of p, including p == 0.
    if constexpr (Packed) {
      ReduceRows<Stride>(len, count);
      CopyPair<true, Stride>(dx[i], da, u, count);
      // copyPair has already waited for the vector results.
      DataCopyExtParams desc{1, count * uint32_t(sizeof(P)), 0, 0, 0};
      auto result = Control<Stride>()[PRECISE_DP ? DP_HIGH_OFFSET : DP_LOW_OFFSET];
      DataCopyPad(dp[row], result.template ReinterpretCast<P>(), desc);
    } else {
      AccumulateTile(y, len);
      Muls(grad, grad, p, k);
      Mul(y, a, grad, k);
      GateDerivative<Stride>(da, k);
      Mul(da, da, grad, k);
      // Slot 10 is free after GateDerivative. The next column
      // reads into slots 0 and 5, before reusing slot 10.
      auto raw = Vec<COLUMN_GRAD_PITCH>(10).template ReinterpretCast<BF>();
      Cast(raw, da, RoundMode::CAST_RINT, len);
      Cast(raw[TILE_ELEMENTS], y, RoundMode::CAST_RINT, len);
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
      LoadWeights<Stride>(prob[row], count);
      if (width == 1280 && count == 2) {
        Compute<true, Stride>(row, 0, 1280, 2, 0.f);
      } else {
        Compute<true, Stride>(row, 0, width, count, 0.f);
      }
    }
    if constexpr (Stride == GRAD_ELEMENTS) PipeBarrier<PIPE_ALL>();
  }

 public:
  __aicore__ inline void Init(TPipe &pipe, GM_ADDR input, GM_ADDR router, GM_ADDR upstream, GM_ADDR output,
                              GM_ADDR dprob, GM_ADDR table, int64_t n, int64_t width, float power) {
    InitInput(pipe, input, n, width, power, UB_BYTES);
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ P *>(router));
    if constexpr (PRECISE_DP) {
      GlobalTensor<float> coeff;
      coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
      DataCopy(storage.Get<float>()[TABLE_OFFSET], coeff, 2 * TABLE_ENTRIES);
      PipeBarrier<PIPE_ALL>();
    }
    dx.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(output));
    dz.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(upstream));
    dp.SetGlobalBuffer(reinterpret_cast<__gm__ P *>(dprob));
  }

  __aicore__ inline void Process(int64_t worker, int64_t workers) {
    // Only short, aligned rows benefit from strided DMA. Keep a scalar
    // weight across all column tiles of a wide row.
    const uint32_t batch = RowsPerTile(GRAD_ELEMENTS);
    if (batch != 0) {
      const int64_t base = rows / workers, extra = rows % workers;
      const int64_t first = worker * base + (worker < extra ? worker : extra);
      const int64_t end = first + base + (worker < extra);
      PackedRows<GRAD_ELEMENTS>(first, end, batch, static_cast<uint32_t>(h));
      return;
    }
    for (int64_t row = worker; row < rows; row += workers) {
      auto weight = Vec<COLUMN_GRAD_PITCH>(1);
      LoadScalar(weight, prob[row], 1);
      float p = weight.GetValue(0);
      PipeBarrier<PIPE_ALL>();
      Duplicate(Scalar(1), 0.f, 8);
      Duplicate(Scalar(2), 0.f, 8);
      for (int64_t col = 0; col < h; col += TILE_ELEMENTS) {
        Compute<false>(row, col, (h - col < TILE_ELEMENTS) ? uint32_t(h - col) : TILE_ELEMENTS, 1, p);
      }
      Add(Scalar(1), Scalar(1), Scalar(2), 1);
      StoreScalar(dp[row], Scalar(1), 1);
    }
  }
};
}  // namespace powlu

#endif  // HYPER_MULTICORE_OPS_COMMON_POWLU_POWLU_GRAD_HPP_
