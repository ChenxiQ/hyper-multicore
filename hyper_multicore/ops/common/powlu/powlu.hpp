/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once
#include "powlu_common.hpp"

namespace powlu {
template<class P>
class PowLU : private PowLUCommon {
    static constexpr uint32_t ubBytes = 13 * tile * sizeof(float);
    static constexpr uint32_t batchBytes = (9 * forwardTile + 256) * sizeof(float);
    static_assert(batchBytes <= 184 * 1024);
    GlobalTensor<BF> z;
    GlobalTensor<P> prob;

    template<bool Packed, uint32_t Stride = tile>
    __aicore__ inline void compute(int64_t row, int64_t col, uint32_t len, uint16_t count, float p) {
        const uint32_t k = (len * count + 63) / 64 * 64;
        const int64_t i = row * 2 * h + col;
        const int64_t j = row * h + col;
        activate<Stride>(i, len, k, count);
        auto y = vec<Stride>(5);
        if constexpr (Packed) {
            applyWeights<Stride, P>(y, len, count);
        } else {
            Muls(y, y, p, k);
        }
        if constexpr (Stride != tile) {
            auto raw = vec<Stride>(0).template ReinterpretCast<BF>();
            Cast(raw, y, RoundMode::CAST_RINT, k);
            PipeBarrier<PIPE_ALL>();
            DataCopy(z[j], raw, k);
        } else {
            auto raw = vec(10).template ReinterpretCast<BF>();
            Cast(raw, y, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams desc{1, len * uint32_t(sizeof(BF)), 0, 0, 0};
            DataCopyPad(z[j], raw, desc);
        }
    }

    template<uint32_t Stride>
    __aicore__ inline void packedRows(int64_t first, int64_t end, uint32_t batch, uint32_t width) {
        for (int64_t row = first; row < end; row += batch) {
            uint16_t count = end - row < batch ? end - row : batch;
            loadWeights<Stride>(prob[row], count);
            compute<true, Stride>(row, 0, width, count, 0.f);
        }
        if constexpr (Stride != tile) PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR router, GM_ADDR output,
                               int64_t n, int64_t width, float power) {
        initInput(pipe, input, n, width, power, width <= tile && width % 64 == 0 ? batchBytes : ubBytes);
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(router));
        z.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output));
    }

    __aicore__ inline void Process(int64_t worker, int64_t workers) {
        // Only short, aligned rows benefit from strided DMA. Keep a scalar
        // weight across all column tiles of a wide row.
        const uint32_t batch = rowsPerTile(forwardTile);
        if (batch != 0) {
            const int64_t base = rows / workers, extra = rows % workers;
            const int64_t first = worker * base + (worker < extra ? worker : extra);
            const int64_t end = first + base + (worker < extra);
            packedRows<forwardTile>(first, end, batch, static_cast<uint32_t>(h));
            return;
        }
        for (int64_t row = worker; row < rows; row += workers) {
            auto weight = vec(1);
            load(weight, prob[row], 1);
            float p = weight.GetValue(0);
            PipeBarrier<PIPE_ALL>();
            for (int64_t col = 0; col < h; col += tile) {
                compute<false>(row, col, (h-col < tile) ? uint32_t(h-col) : tile, 1, p);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace powlu
