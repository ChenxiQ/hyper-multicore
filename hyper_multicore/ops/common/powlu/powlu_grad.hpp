/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once
#include "powlu_common.hpp"

namespace powlu {
template<class P>
class PowLUGrad : private PowLUCommon {
    static constexpr bool preciseDp = sizeof(P) == 4;
    static constexpr uint32_t entries = 8192;
    static constexpr uint32_t workspace = 14 * gradPitch + 3 * vectorWidth;
    static_assert(11 * pairPitch + 512 <= workspace, "packed rows and controls must fit");
    static constexpr uint32_t ubBytes = (workspace + (preciseDp ? 2 * entries : 0)) * sizeof(float);
    static_assert(ubBytes <= 184 * 1024, "A3 reserves the last 8 KiB for vector scratch");
    GlobalTensor<BF> dx, dz;
    GlobalTensor<P> prob, dp;

    // Slot 0 is free between DMA operations. Reuse it for the coarse parts.
    // The last three vector registers hold scalar reduction outputs.
    __aicore__ inline LocalTensor<float> scalar(uint32_t i) {
        return vec<gradPitch>(14)[i * 64];
    }

    // The high part, u and dz each have 8 significant bits, so their product
    // still fits FP32 exactly in the normal range. Preserve the (a*u)*dz order.
    // Keep the remaining activation bits separate until after grid splitting.
    template<uint32_t Stride>
    __aicore__ inline void preciseTerms(LocalTensor<float> g, LocalTensor<float> u,
                                       LocalTensor<float> grad, LocalTensor<float> y,
                                       uint32_t k) {
        auto table = storage.Get<float>()[workspace];
        // The packed path has consumed sigmoid (slot 3). Column tiles
        // keep sigmoid live for dg and restore the ones in slot 4 below.
        auto tmp = vec<Stride>(0), high = vec<Stride>(Stride == pairTile ? 3 : 4);
        auto work = vec<Stride>(Stride == pairTile ? 6 : 11);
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
        auto mask = (Stride == pairTile ? control<Stride>() : scalar(0)).template ReinterpretCast<uint8_t>();
        Compare(mask, g, work, CMPMODE::EQ, k);
        Gather(g, table[entries], index, 0, k);
        Select(y, mask, high, vec<Stride>(9), SELMODE::VSEL_TENSOR_TENSOR_MODE, k);
        Mul(y, y, u, k);
        Mul(y, y, grad, k);
        Mul(g, g, u, k);
        Mul(g, g, grad, k);
        Select(g, mask, g, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, k);
        if constexpr (Stride != pairTile) Duplicate(high, 1.f, k); // restore ones for dg
    }

    // Split on a shared binary grid. The coarse parts have enough headroom
    // to sum exactly within a tile. Keep residuals across tile boundaries.
    __aicore__ inline void accumulateTile(LocalTensor<float> values, uint32_t len) {
        auto work = vec<gradPitch>(11), sum = scalar(0), acc = scalar(1), fine = scalar(2);
        auto coarse = vec<gradPitch>(0);
        Abs(coarse, values, len);
        ReduceMax(sum, coarse, work, len, false);
        PipeBarrier<PIPE_ALL>();
        const float shift = sum.GetValue(0) * (2 * tile);
        PipeBarrier<PIPE_ALL>();
        if (shift < 3.0e38f) {
            Adds(coarse, values, shift, len);
            Adds(coarse, coarse, -shift, len);
            Sub(values, values, coarse, len);
            ReduceSum(sum, coarse, work, len);
            Add(acc, acc, sum, 1);
        }
        if constexpr (preciseDp) {
            Add(values, values, vec<gradPitch>(1), len);
        }
        ReduceSum(sum, values, work, len);
        Add(fine, fine, sum, 1);
    }

    // The coarse terms share a binary grid and sum exactly. Keep both
    // stages of this sum on the vector pipe. The residuals still require
    // the original ReduceSum order. Each row needs at most 32 partials.
    template<uint32_t Stride>
    __aicore__ inline void reduceRows(uint32_t len, uint16_t count) {
        constexpr uint32_t lanes = 64;
        constexpr uint32_t pitch = 32;
        static_assert(tile / lanes <= pitch);
        static_assert(2 * 16 * pitch <= Stride);
        auto values = vec<Stride>(5), coarse = vec<Stride>(0);
        auto work = vec<Stride>(Stride == pairTile ? 6 : 11);
        auto fine = work[16 * pitch];
        auto maxima = control<Stride>()[128], high = control<Stride>()[256], low = control<Stride>()[384];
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
        auto grad = vec<Stride>(7), da = vec<Stride>(8);
        applyWeights<Stride, P>(grad, len, count);
        Mul(vec<Stride>(2), vec<Stride>(9), grad, len * count);
        Mul(da, da, grad, len * count);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t offset = i * len;
            auto v = values[offset], c = coarse[offset];
            const float shift = maxima.GetValue(i) * (2 * tile);
            if (shift < 3.0e38f) {
                Adds(c, v, shift, len);
                Adds(c, c, -shift, len);
            } else {
                Duplicate(c, 0.f, len);
            }
        }
        PipeBarrier<PIPE_V>();
        Sub(values, values, coarse, len * count);
        if constexpr (preciseDp) {
            Add(values, values, vec<Stride>(1), len * count);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < count; ++i) {
            WholeReduceSum(work[i * pitch], coarse[i * len], lanes, groups, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(high, work, groups, count, 1, 1, pitch / 8);
        for (uint32_t i = 0; i < count; ++i) {
            ReduceSum(low[i * 8], values[i * len], fine, len);
        }
        WholeReduceSum(fine, low, 1, count, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Add(high, high, fine, count);
        if constexpr (!preciseDp) {
            Cast(low.template ReinterpretCast<BF>(), high, RoundMode::CAST_RINT, count);
        }
    }

    template<uint32_t Stride>
    __aicore__ inline void gateDerivative(LocalTensor<float> da, uint32_t k) {
        auto u = vec<Stride>(2), s = vec<Stride>(3), ones = vec<Stride>(4);
        auto r = vec<Stride>(6), e = vec<Stride>(7), logt = vec<Stride>(8), a = vec<Stride>(9), tmp = vec<Stride>(10);
        auto positive = control<Stride>().template ReinterpretCast<uint8_t>();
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

    template<bool Packed, uint32_t Stride = gradPitch>
    __aicore__ inline void compute(int64_t row, int64_t col, uint32_t len, uint16_t count, float p) {
        const uint32_t k = (len * count + 63) / 64 * 64;
        const int64_t i = row * 2 * h + col;
        const int64_t j = row * h + col;
        if constexpr (Stride == pairTile) {
            // Stage dz in slot 0 until the gate derivative frees slot 7.
            DataCopy(storage.Get<BF>(), dz[j], k);
        } else {
            DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
            DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
            DataCopyPad(storage.Get<BF>(), dz[j], desc, pad);
        }
        activate<Stride, !preciseDp>(i, len, k, count);
        auto y = vec<Stride>(5);
        auto g = vec<Stride>(1), u = vec<Stride>(2), a = vec<Stride>(9);
        auto grad = vec<Stride>(Stride == pairTile ? 7 : 13);
        auto da = vec<Stride>(Stride == pairTile ? 8 : 11);
        if constexpr (Stride == pairTile) {
            // Retire r/e before the reduction. The last use of logt writes
            // da in place, leaving slot 6 for scratch and slot 7 for dz.
            gateDerivative<Stride>(da, k);
            Cast(grad, storage.Get<BF>(), RoundMode::CAST_NONE, k);
            PipeBarrier<PIPE_V>(); // slot 0 becomes the index buffer
        } else {
            Cast(grad, storage.Get<BF>(), RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (preciseDp) {
            preciseTerms<Stride>(g, u, grad, y, k);
        } else {
            Mul(y, y, grad, k);
        }
        // Reduce only valid lanes. dp is independent of p, including p == 0.
        if constexpr (Packed) {
            reduceRows<Stride>(len, count);
            copyPair<true, Stride>(dx[i], da, u, count);
            // copyPair has already waited for the vector results.
            DataCopyExtParams desc{1, count * uint32_t(sizeof(P)), 0, 0, 0};
            auto result = control<Stride>()[preciseDp ? 256 : 384];
            DataCopyPad(dp[row], result.template ReinterpretCast<P>(), desc);
        } else {
            accumulateTile(y, len);
            Muls(grad, grad, p, k);
            Mul(y, a, grad, k);
            gateDerivative<Stride>(da, k);
            Mul(da, da, grad, k);
            // Slot 10 is free after gateDerivative. The next column
            // reads into slots 0 and 5, before reusing slot 10.
            auto raw = vec<gradPitch>(10).template ReinterpretCast<BF>();
            Cast(raw, da, RoundMode::CAST_RINT, len);
            Cast(raw[tile], y, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
            DataCopyPad(dx[i], raw, desc);
            DataCopyPad(dx[i+h], raw[tile], desc);
        }
    }

    template<uint32_t Stride>
    __aicore__ inline void packedRows(int64_t first, int64_t end, uint32_t batch, uint32_t width) {
        for (int64_t row = first; row < end; row += batch) {
            uint16_t count = end - row < batch ? end - row : batch;
            loadWeights<Stride>(prob[row], count);
            if (width == 1280 && count == 2) {
                compute<true, Stride>(row, 0, 1280, 2, 0.f);
            } else {
                compute<true, Stride>(row, 0, width, count, 0.f);
            }
        }
        if constexpr (Stride == pairTile) PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR router, GM_ADDR upstream,
                               GM_ADDR output, GM_ADDR dprob, GM_ADDR table,
                               int64_t n, int64_t width, float power) {
        initInput(pipe, input, n, width, power, ubBytes);
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(router));
        if constexpr (preciseDp) {
            GlobalTensor<float> coeff;
            coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(table));
            DataCopy(storage.Get<float>()[workspace], coeff, 2 * entries);
            PipeBarrier<PIPE_ALL>();
        }
        dx.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output));
        dz.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(upstream));
        dp.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(dprob));
    }

    __aicore__ inline void Process(int64_t worker, int64_t workers) {
        // Only short, aligned rows benefit from strided DMA. Keep a scalar
        // weight across all column tiles of a wide row.
        const uint32_t batch = rowsPerTile(pairTile);
        if (batch != 0) {
            const int64_t base = rows / workers, extra = rows % workers;
            const int64_t first = worker * base + (worker < extra ? worker : extra);
            const int64_t end = first + base + (worker < extra);
            packedRows<pairTile>(first, end, batch, static_cast<uint32_t>(h));
            return;
        }
        for (int64_t row = worker; row < rows; row += workers) {
            auto weight = vec<gradPitch>(1);
            load(weight, prob[row], 1);
            float p = weight.GetValue(0);
            PipeBarrier<PIPE_ALL>();
            Duplicate(scalar(1), 0.f, 8);
            Duplicate(scalar(2), 0.f, 8);
            for (int64_t col = 0; col < h; col += tile) {
                compute<false>(row, col, (h-col < tile) ? uint32_t(h-col) : tile, 1, p);
            }
            Add(scalar(1), scalar(1), scalar(2), 1);
            store(dp[row], scalar(1), 1);
        }
    }
};
} // namespace powlu
