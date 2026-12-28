/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once
#include "kernel_operator.h"

namespace powlu {
using namespace AscendC;
using BF = bfloat16_t;

// Shared tile layout. The caller owns the pipe and logical worker mapping.
class PowLUCommon {
protected:
    static constexpr uint32_t tile = 2048;
    static constexpr uint32_t forwardTile = 5120;
    static constexpr uint32_t pairTile = 2560;
    // Pad backward planes in units of one FP32 vector. Logical row and
    // column limits stay at pairTile and tile, including BF16 DMA offsets.
    static constexpr uint32_t vectorWidth = 64;
    static constexpr uint32_t gradPitch = tile + vectorWidth;
    static constexpr uint32_t pairPitch = pairTile + vectorWidth;
    TBuf<TPosition::VECCALC> storage;
    GlobalTensor<BF> x;
    int64_t rows, h;
    float m;

    __aicore__ inline void initInput(TPipe& pipe, GM_ADDR input, int64_t n, int64_t width,
                                     float power, uint32_t bytes) {
        rows = n;
        h = width;
        m = power;
        pipe.InitBuffer(storage, bytes);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(input));
    }

    template<uint32_t Stride = tile>
    __aicore__ inline LocalTensor<float> vec(uint32_t slot) {
        if constexpr (Stride == pairTile || Stride == gradPitch) {
            // Stagger simultaneous vector reads. Reclaim one padding vector
            // at these slots without overlapping either adjacent plane.
            constexpr uint32_t pitch = Stride == pairTile ? pairPitch : gradPitch;
            // Keep activation (slot 9) separated from the weighted dz (slot 7).
            const bool shift = (slot == 3 || slot == 4 || (slot >= 7 && slot <= 13 && slot != 9));
            return storage.Get<float>()[slot * pitch - (shift ? vectorWidth : 0)];
        }
        return storage.Get<float>()[slot * Stride];
    }

    template<uint32_t Stride>
    __aicore__ inline LocalTensor<float> control() {
        return vec<Stride>(Stride == forwardTile ? 9 : (Stride == pairTile ? 11 : 12));
    }

    // Limit a batch to 16 whole, vector-aligned rows. A column tail
    // or a row spanning multiple tiles retains the single-row algorithm.
    __aicore__ inline uint32_t rowsPerTile(uint32_t capacityLimit) {
        if (h > tile || h % 64 != 0) return 0;
        uint32_t capacity = capacityLimit / static_cast<uint32_t>(h);
        return capacity > 16 ? 16 : capacity;
    }

    // A bit per lane, followed by up to 16 FP32 probabilities.
    template<uint32_t Stride>
    __aicore__ inline LocalTensor<float> weights() { return control<Stride>()[Stride / 32]; }

    template<uint32_t Stride>
    __aicore__ inline void weightRows(LocalTensor<float> data, uint32_t len, uint32_t count) {
        auto p = weights<Stride>();
        for (uint32_t i = 0; i < count; ++i) {
            auto row = data[i * len];
            Muls(row, row, p.GetValue(i), len);
        }
    }

    // Keep the input and output planes disjoint so the next MTE2
    // reads can overlap the previous MTE3 writes. Issue both transfers
    // before waiting so that the two planes share one synchronization.
    template<bool Store, uint32_t Stride>
    __aicore__ inline void copyPair(GlobalTensor<BF> gm, LocalTensor<float> gate,
                                    LocalTensor<float> up, uint16_t count) {
        auto raw = vec<Stride>(Store ? 10 : 5).template ReinterpretCast<BF>();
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
            PipeBarrier<PIPE_V>(); // slot 5 becomes t
        }
    }

    // Place BF16 weights after the FP32 weights, clear of the sign mask.
    // Both probability formats share the plane input fence.
    template<uint32_t Stride, class P>
    __aicore__ inline void loadWeights(GlobalTensor<P> prob, uint16_t count) {
        if constexpr (sizeof(P) == sizeof(float)) {
            DataCopyExtParams desc{1, count * uint32_t(sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(weights<Stride>(), prob, desc, pad);
        } else {
            DataCopyExtParams desc{1, count * uint32_t(sizeof(BF)), 0, 0, 0};
            DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
            DataCopyPad(weights<Stride>()[16].template ReinterpretCast<BF>(), prob, desc, pad);
        }
    }

    template<uint32_t Stride, class P>
    __aicore__ inline void applyWeights(LocalTensor<float> data, uint32_t len, uint16_t count) {
        if constexpr (sizeof(P) != sizeof(float)) {
            auto p = weights<Stride>();
            Cast(p, p[16].template ReinterpretCast<BF>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
        }
        weightRows<Stride>(data, len, count);
    }

    // Load a scalar weight on the column path.
    template<class T>
    __aicore__ inline void load(LocalTensor<float> out, GlobalTensor<T> in, uint32_t size,
                                uint16_t count = 1) {
        uint32_t bytes = size * uint32_t(sizeof(T));
        DataCopyExtParams desc{count, bytes, count > 1 ? bytes : 0u, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        PipeBarrier<PIPE_ALL>();
        if constexpr (sizeof(T) == 4) {
            DataCopyPad(out, in, desc, pad);
            PipeBarrier<PIPE_ALL>();
        } else {
            auto raw = vec(0).template ReinterpretCast<BF>();
            DataCopyPad(raw, in, desc, pad);
            PipeBarrier<PIPE_ALL>();
            Cast(out, raw, RoundMode::CAST_NONE, size * count);
            PipeBarrier<PIPE_ALL>();
        }
    }

    template<class T>
    __aicore__ inline void store(GlobalTensor<T> out, LocalTensor<float> in, uint32_t size,
                                 uint16_t count = 1) {
        uint32_t bytes = size * uint32_t(sizeof(T));
        DataCopyExtParams desc{count, bytes, 0, count > 1 ? bytes : 0u, 0};
        PipeBarrier<PIPE_ALL>();
        if constexpr (sizeof(T) == 4) {
            DataCopyPad(out, in, desc);
            PipeBarrier<PIPE_ALL>();
        } else {
            auto raw = vec(0).template ReinterpretCast<BF>();
            Cast(raw, in, RoundMode::CAST_RINT, size * count);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(out, raw, desc);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Forward batches recycle the root as the sigmoid and slot 0 as output.
    // Backward keeps the activation in slot 9. FP32 dp selects its high
    // coefficient later, so it skips the analytic a*u product in slot 5.
    template<uint32_t Stride, bool WithUp = true>
    __aicore__ inline void activate(int64_t i, uint32_t len, uint32_t k, uint16_t count) {
        auto g = vec<Stride>(1), u = vec<Stride>(2), s = vec<Stride>(3), ones = vec<Stride>(4);
        auto t = vec<Stride>(5), r = vec<Stride>(Stride == forwardTile ? 3 : 6), e = vec<Stride>(7), logt = vec<Stride>(8);
        auto a = vec<Stride>(Stride == forwardTile ? 6 : 9);
        auto tmp = vec<Stride>(Stride == forwardTile ? 0 : 10);
        auto positive = control<Stride>().template ReinterpretCast<uint8_t>();
        if constexpr (Stride == pairTile || Stride == forwardTile) {
            copyPair<false, Stride>(x[i], g, u, count);
        } else {
            // A partial column tile need not be block aligned. Both
            // transfers (and dz in backward) share the same input fence.
            auto raw = vec<Stride>(5).template ReinterpretCast<BF>();
            DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
            DataCopyPadExtParams<BF> pad{false, 0, 0, 0};
            DataCopyPad(raw, x[i], desc, pad);
            DataCopyPad(raw[tile], x[i+h], desc, pad);
            PipeBarrier<PIPE_ALL>();
            Cast(g, raw, RoundMode::CAST_NONE, len);
            Cast(u, raw[tile], RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        }
        Duplicate(ones, 1.f, k);
        CompareScalar(positive, g, 0.f, CMPMODE::GT, k);
        if constexpr (Stride == pairTile || Stride == gradPitch) {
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
} // namespace powlu
