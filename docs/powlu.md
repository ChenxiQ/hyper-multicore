# PowLU 双投影激活

安装并[激活匹配的 HyperMulticore wheel](build.md) 后，可在单张 Atlas A3 上调用 `powlu` 和一阶自动求导。
使用 `ascend910_93` 构建，无需初始化专家并行组或 SHMEM。

```python
import torch
import torch_npu
from hyper_multicore import powlu

torch.npu.set_device(0)
x = torch.randn(129, 2560, device="npu", dtype=torch.bfloat16, requires_grad=True)
y = powlu(x, m=2.5)
assert y.shape == (129, 1280)
y.float().sum().backward()
assert x.grad.shape == x.shape
```

## 输入与结果

| 参数 | 约束 |
| --- | --- |
| `x` | 连续 BF16 张量，形状为 `[N, 2I]`。前 I 列为 gate，后 I 列为 up |
| `m` | 必填的固定超参数，取 1、2、2.5、3.5 或 7，不参与求导 |
| `dy` | 显式反向使用的连续 BF16 张量，形状为 `[N, I]`，与 x 同设备 |

允许 N 为零，I 必须大于零。门函数与 up 分支在 FP32 中相乘，结果转成 BF16，形状为 `[N, I]`。
反向返回与 x 同形同类型的梯度。门函数定义及零点导数见 [PowLU 设计](design/powlu_design.md)。
不支持二阶梯度。

独立算子不读取路由权重。用于 [MegaMoE](mega_moe.md#powlu-激活) 时，向 `activation` 传入
`PowLUParameters` 即可。路由权重和梯度由 MegaMoE 处理，默认在 FC2 后加权。

## 实现与测试

导入 `powlu` 时注册以下底层接口，供显式调用和精度测试使用。它们属于实现细节，不承诺跨版本兼容。

```python
y = torch.ops.hyper_multicore.powlu(x, 2.5)
dx = torch.ops.hyper_multicore.powlu_grad(x, 2.5, torch.ones_like(y))
```

[独立入口](../hyper_multicore/torch/csrc/powlu.cpp)在输入设备当前流上提交 Ascend C 内核，
随 PyTorch 扩展构建。[设备计算类](../hyper_multicore/ops/common/powlu/)同时供独立入口和
[MegaMoE 适配器](../hyper_multicore/ops/common/mega_moe/powlu/adapter.h)使用。
运行 [CPU 契约测试](../tests/ut/modules/powlu/test_powlu.py) 和
[单卡精度测试](../tests/torch/test_powlu.py) 的命令见[测试指南](../tests/README.md)。
