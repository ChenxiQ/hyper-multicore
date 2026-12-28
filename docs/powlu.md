# 带权 PowLU

安装并[激活匹配的 HyperMulticore wheel](build.md) 后，可在单张 Atlas A3 上用 PyTorch
计算带权激活和一阶梯度。独立调用使用 `ascend910_93` 构建，无需初始化专家并行组或 SHMEM。
运行时同时检查 SoC 和 `NPU_ARCH=2201`，仅支持 Atlas A3系列产品。

```python
import torch
import torch_npu
from hyper_multicore import weighted_powlu

torch.npu.set_device(0)
x = torch.randn(129, 2560, device="npu", dtype=torch.bfloat16, requires_grad=True)
p = torch.rand(129, 1, device="npu", dtype=torch.float32, requires_grad=True)
z = weighted_powlu(x, p, 2.5)
z.float().sum().backward()
assert x.grad.shape == x.shape and p.grad.shape == p.shape
```

## 输入与结果

| 参数 | 约束 |
| --- | --- |
| `x` | 连续 BF16 张量，形状为 `[N, 2H]`。前 H 列为 gate，后 H 列为 up |
| `p` | 连续 FP32 或 BF16 张量，形状为 `[N, 1]`，每行一个权重 |
| `m` | 固定指数，取 1、2、2.5、3.5 或 7，不参与求导 |
| `dz` | 显式反向使用的连续 BF16 张量，形状为 `[N, H]` |

所有张量位于同一设备。允许 N 为零，H 必须大于零。设前半为 gate，后半为 up。
算子在 FP32 中计算门函数、乘 up、乘每行权重 p，最后将加权结果舍入到 BF16，输出形状为
`[N, H]`。调用方无需再次乘权重。门函数定义及各分支的导数见 [PowLU 设计](design/powlu_design.md)。

自动求导返回与 x、p 分别同形同类型的梯度。计算 dp 使用未加权、未提前舍入的激活乘积，
即使 p 为零也可能得到非零梯度。独立算子没有专家 ID 和无效路由掩码。
当前支持一阶反向，未提供二阶梯度。

## 实现与测试

导入 `weighted_powlu` 时注册以下底层接口，供显式调用和精度测试使用。
它们属于实现细节，不承诺跨版本兼容。

```python
z = torch.ops.hyper_multicore.powlu(x, p, 2.5)
dx, dp = torch.ops.hyper_multicore.powlu_grad(x, p, 2.5, torch.ones_like(z))
```

[独立入口](../hyper_multicore/torch/csrc/powlu.cpp)在输入设备的当前流上提交
Ascend C 内核，随 PyTorch 扩展一起构建。PowLU 未提供独立 ACLNN 接口。
[设备计算类](../hyper_multicore/ops/common/powlu/)同时供独立入口和
[MegaMoE 适配器](../hyper_multicore/ops/common/mega_moe/powlu/adapter.h)使用。
[系数生成逻辑](../hyper_multicore/modules/powlu/coefficients.py)按指数复用。
独立 FP32 权重反向按设备和指数缓存补偿表，融合路径将系数打包进 plan。
在专家层内使用时，直接设置 [MegaMoE 的激活配置](mega_moe.md)，无需额外调用独立函数。

运行 [CPU 契约测试](../tests/ut/modules/powlu/test_powlu.py) 和
[单卡精度测试](../tests/torch/test_powlu.py) 的命令见[测试指南](../tests/README.md)。
