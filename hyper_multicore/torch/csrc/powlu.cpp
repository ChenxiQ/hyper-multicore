/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

// Standalone AIV launches. The MegaMoE adapter instantiates the tile classes directly.
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <string_view>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#if HMC_UTILITY_ARCH2201
extern "C" void HmcLaunchPowLu(void *, uint32_t, uint8_t *, uint8_t *, uint8_t *, int64_t, int64_t, float, bool);
extern "C" void HmcLaunchPowLuGrad(void *, uint32_t, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                   int64_t, int64_t, float, bool);
#endif

namespace {
using at::Tensor;

void Check(const Tensor &x, const Tensor &p, double m) {
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                x.size(1) > 0 && x.size(1) % 2 == 0 && x.is_contiguous(),
              "PowLU expects a contiguous BF16 NPU input [N, 2H] with H > 0");
  TORCH_CHECK(p.device() == x.device() && (p.scalar_type() == at::kFloat || p.scalar_type() == at::kBFloat16) &&
                p.dim() == 2 && p.size(0) == x.size(0) && p.size(1) == 1 && p.is_contiguous(),
              "PowLU expects contiguous FP32 or BF16 p [N, 1] on the input device");
  TORCH_CHECK(m == 1 || m == 2 || m == 2.5 || m == 3.5 || m == 7, "Unsupported PowLU exponent");
#if HMC_UTILITY_ARCH2201
  // Same immutable NPU architecture attribute as the utility providers.
  thread_local int previous = -1;
  if (previous != x.get_device()) {
    int64_t arch = 0;
    TORCH_CHECK(
      aclrtGetDeviceInfo(x.get_device(), static_cast<aclrtDevAttr>(601), &arch) == ACL_SUCCESS && arch == 2201,
      "PowLU requires Atlas A3 (ascend910_93, NPU_ARCH=2201)");
    // The device guard selects the input device. A2 and A3 both report 2201.
    const char *soc = aclrtGetSocName();
    const std::string_view name(soc == nullptr ? "" : soc);
    TORCH_CHECK(name.find("Ascend910_93") == 0 || name.find("Ascend910C") == 0,
                "PowLU requires Atlas A3 (ascend910_93, NPU_ARCH=2201), got ", name.data());
    previous = x.get_device();
  }
#else
  TORCH_CHECK(false, "PowLU requires Atlas A3 and an arch22 build");
#endif
}

#if HMC_UTILITY_ARCH2201
uint8_t *Data(const Tensor &tensor) { return static_cast<uint8_t *>(tensor.data_ptr()); }

// Match the P11 row partition. Keep zero-row tensors out of the launch queue.
template <bool Backward>
void Submit(const Tensor &x, const Tensor &p, double m, const Tensor &out, const Tensor &dz = {}, const Tensor &dp = {},
            const Tensor &table = {}) {
  const int64_t rows = x.size(0);
  if (!rows) return;
  const int64_t width = x.size(1) / 2;
  const auto blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 48));
  const bool bf16 = p.scalar_type() == at::kBFloat16;
  auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream(false);
  // Capture addresses before enqueueing and retain storage through submission.
  auto *input = Data(x);
  auto *prob = Data(p);
  auto *result = Data(out);
  auto *grad = Backward ? Data(dz) : nullptr;
  auto *dprob = Backward ? Data(dp) : nullptr;
  auto *coeff = table.defined() ? Data(table) : nullptr;
  auto run = [=, owners = std::make_tuple(x, p, out, dz, dp, table)]() -> int {
    (void)owners;
    if constexpr (Backward) {
      HmcLaunchPowLuGrad(stream, blocks, input, prob, grad, result, dprob, coeff, rows, width, m, bf16);
    } else {
      HmcLaunchPowLu(stream, blocks, input, prob, result, rows, width, m, bf16);
    }
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi(Backward ? "HmcPowLUGrad" : "HmcPowLU", run);
}
#endif

Tensor Forward(const Tensor &x, const Tensor &p, double m) {
  const c10::DeviceGuard guard(x.device());
  Check(x, p, m);
  auto out = at::empty({x.size(0), x.size(1) / 2}, x.options());
#if HMC_UTILITY_ARCH2201
  Submit<false>(x, p, m, out);
#endif
  return out;
}

std::tuple<Tensor, Tensor> Backward(const Tensor &x, const Tensor &p, double m, const Tensor &dz,
                                    const c10::optional<Tensor> &table) {
  const c10::DeviceGuard guard(x.device());
  Check(x, p, m);
  TORCH_CHECK(dz.device() == x.device() && dz.scalar_type() == x.scalar_type() && dz.is_contiguous() && dz.dim() == 2 &&
                dz.size(0) == x.size(0) && dz.size(1) == x.size(1) / 2,
              "PowLUGrad expects contiguous BF16 dz [N, H] on the input device");
  TORCH_CHECK(table.has_value() == (p.scalar_type() == at::kFloat && x.size(0) != 0),
              "PowLUGrad needs compensation coefficients only for nonempty FP32 p");
  if (table) {
    TORCH_CHECK(table->device() == x.device() && table->scalar_type() == at::kFloat && table->is_contiguous() &&
                  table->numel() == 2 * 8192,
                "Invalid PowLU coefficient table");
  }
  auto dx = at::empty_like(x);
  auto dp = at::empty_like(p);
#if HMC_UTILITY_ARCH2201
  Submit<true>(x, p, m, dx, dz, dp, table.value_or(Tensor{}));
#endif
  return {dx, dp};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("_powlu(Tensor x, Tensor p, float m) -> Tensor");
  m.def("_powlu_grad(Tensor x, Tensor p, float m, Tensor dz, Tensor? table) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("_powlu", &Forward);
  m.impl("_powlu_grad", &Backward);
}
