# Fast Kernel Launch

## 简介

本文档演示如何使用Ascend C和[PyTorch Extension](https://docs.pytorch.org/tutorials/extension.html)能力开发自定义NPU算子。

**核心优势:**

- **单交付件：** 一个文件完成算子开发和PyTorch框架适配。
- **高效调用：** 使用`<<<>>>`语法启动核函数，流程简单高效。

## 环境部署 | Prerequisites

- 请先参考[环境部署](../../docs/zh/install/quick_install.md)完成基础环境搭建
- gcc 9.4.0+
- python 3.8+
- torch>=2.6.0
- 对应版本的[torch_npu](https://gitcode.com/Ascend/pytorch/releases)

## 安装步骤 | Installation Steps

1. 进入`examples/fast_kernel_launch_example`目录。

2. 安装依赖 | Install Dependencies:

    ```sh
    python3 -m pip install -r requirements.txt
    ```

3. 构建Wheel包 | Build the Wheel:

    ```sh
    # -n: non-isolated build (uses existing environment)
    python3 -m build --wheel -n
    ```

    构建完成后，产物在当前目录的`dist`文件夹下，产物名`ascend_ops-1.0.0-${python_version}-abi3-${arch}.whl`，
    `${python_version}`表示当前环境中的python版本(python3.8.3为cp38)，`${arch}`表示CPU架构。

4. 安装Wheel包 | Install Package:

    ```sh
    python3 -m pip install dist/*.whl --force-reinstall --no-deps
    ```

5. （可选）再次构建前建议先执行以下命令清理编译缓存

   ```sh
    python setup.py clean
    ```

## 快速开始 | Quick Start

安装完成后，您可以像使用普通PyTorch操作一样使用NPU算子，以add算子调用为例。

```python
import torch
import torch_npu
import ascend_ops  # 构建出的python包

# Initialize data on NPU
x = torch.randn(10, 32, dtype=torch.float32).npu()
y = torch.randn(10, 32, dtype=torch.float32).npu()

# Call the custom NPU operator
npu_result = torch.ops.ascend_ops.add(x, y)  # PyTorch Custom Operator Dispatch机制: torch.ops.<library_name>.<operator_name>

# Verify against CPU ATen implementation
cpu_x = x.cpu()
cpu_y = y.cpu()
cpu_result = cpu_x + cpu_y

assert torch.allclose(cpu_result, npu_result.cpu(), rtol=1e-6)
print("Verification successful!")
```

### KDA 正向融合直调

在本示例目录设置 `FAST_KERNEL_OP_NAME=chunk_kda_fwd`，按设备指定 `NPU_ARCH` 后按上文构建安装。
A2 使用 `ascend910b`，A3 使用 `ascend910_93`，两者共用 `dav-2201` 实现。A5 使用 `ascend950`。直调入口为
[`torch.ops.ascend_ops.chunk_kda_fwd_direct`](csrc/chunk_kda_fwd/chunk_kda_fwd_direct.cpp)，
仅支持 V2 的三个独立算子。参数和返回位置沿用 `fla_npu.ops.ascendc.chunk_kda_fwd`。

主机依次计算 Prepare、FwdH、Finalize 的 tiling，按三者的最大需求分配工作区，再在当前流上
依次提交 `ChunkKdaFwdPrepare → ChunkFwdH → ChunkKdaFwdFinalize`。Prepare 产生的
`kg/w/u/gk` 交给 FwdH，`Aqk/qg_scaled` 与 FwdH 产生的 `h/v_new` 一起交给 Finalize。
所有合法输入都执行这三段，不按工作量切换实现。超出下表范围直接报错。
公开 Python 入口会根据输入选择实现，小输入的执行路径和数值结果可能与直调不同。

**迁移旧调用时，请将第四个参数从已累加的 `gk` 改为逐 token 的 `g`，删除外部
`kda_gate_cumsum` 调用。** 默认传入已激活的自然对数衰减。设置
`use_gate_in_kernel=True` 时传入激活前的值和 `A_log`。两种方式都由内核在每个
chunk 内计算一次前缀和。原来使用 BNSD 并取回全部中间量的调用请显式传入
`layout="BNSD", output_final_state=True, disable_recompute=True`。

```python
import torch
import torch_npu
import ascend_ops

def normal(*shape):
    return torch.randn(*shape, device="npu:0", dtype=torch.float32)

q, k = [torch.nn.functional.normalize(normal(1, 128, 2, 128), dim=-1).bfloat16() for _ in range(2)]
v = normal(1, 128, 4, 128).bfloat16()
g = torch.nn.functional.logsigmoid(normal(1, 128, 4, 128))
beta = normal(1, 128, 4).sigmoid().bfloat16()
result = torch.ops.ascend_ops.chunk_kda_fwd_direct(
    q, k, v, g, beta, 128 ** -0.5, output_final_state=True,
    cu_seqlens=[0, 63, 128],  # 定长调用省略
)
assert result[0].shape == (1, 128, 4, 128)
assert result[1].shape == (2, 4, 128, 128)
```

| 参数 | 要求和默认行为 |
| --- | --- |
| `q, k, v, g, beta, scale, chunk_size=64` | Q/K/V 仅支持 BF16，K=V=128，chunk_size 仅支持 64，0 < HK ≤ HV ≤ 128，HV 是 HK 的 1 至 16 倍。g 与 v 同形，beta 去掉最后一维，分别可用 BF16 或 FP32。scale 为有限浮点数。 |
| `layout="BSND"` | 还支持 BNSD、TND、NTD。打包布局省略 batch 维，输入支持非连续视图。 |
| `cu_seqlens, chunk_indices` | 默认 None。变长 B=1，传从 0 到 T 的严格递增的整数列表，不允许空子序列。块索引为按序列排列的展平整数对，缺省时按各段块数生成。 |
| `initial_state, output_final_state, state_v_first` | 状态为 FP32 [序列数, HV, K, V]，定长时序列数为 B。可将末两维解释为 V、K。默认无初态，不返回末态，K 在前。 |
| `use_gate_in_kernel, A_log, dt_bias, safe_gate, lower_bound` | 开启核内门控后必传 FP32 A_log[HV]，可选 FP32 dt_bias[HV*128]。关闭时这两项须为 None 且 safe_gate=False。lower_bound 必须有限，safe_gate=True 时范围为 [-5, 0)，默认 -5。 |
| `use_qk_l2norm_in_kernel, epsilon, use_beta_sigmoid_in_kernel, allow_neg_eigval, use_exp2` | QK 归一化、beta 激活和双倍 sigmoid 默认关闭。epsilon 为正有限数，默认 1e-6，双倍 sigmoid 需要开启 beta 激活。指数域默认 exp2。 |

按顺序返回 `out, final_state, gk, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state`。
out 为序列优先，Aqk/Akk 为头优先且末维为 64。末项保留原初态别名。`use_gate_in_kernel=False` 或
`disable_recompute=True` 返回 FP32 gk。后者还返回 w 至 h，单独设置
`return_intermediate_states=True` 可取 h。可选槽未请求时为 None。

支持可选连续写入缓冲区 `q_hat_out, k_hat_out`（BF16
[B, HK, T, 128]）、`q_rstd_out, k_rstd_out`（FP32 [B, HK, T]）和
`beta_eff_out`（FP32 [B, HV, T]），各缓冲区不能与输入或彼此重叠。
TND/NTD 省略 B 维。辅助缓冲区不增加返回项。DAV_2201 上无初末态且单块与多块序列混排时，
会暂存末态，优先复用尚未写入的输出空间，空间不足时分配一个 FP32 状态缓冲区。

在仓库根目录用同版本的 `fla_npu` 和 OPP 验证。pytest 与 `diagnose` 默认依次调用
`fla_npu.ops.ascendc` 下的 `chunk_kda_fwd_prepare`、`chunk_fwd_h`、`chunk_kda_fwd_finalize`，
按三段式语义核对结果。设置 `KDA_TEST_REFERENCE=public` 会用 `ascendc.chunk_kda_fwd`
自动选路重跑相同输入和断言，两份结果应分别记录。该环境变量只供测试使用。

`benchmark` 和 `smoke` 始终使用自动选路的 Python 入口。性能脚本支持 `--save` 和 `--no-state`。
`diagnose` 复测短定长多头的重复性，并按完整 Q/K 头组核对结果。重放 smoke 需要 ATK，A5 使用 arch35。

```bash
test_file=examples/fast_kernel_launch_example/tests/chunk_kda_fwd/test_chunk_kda_fwd_direct.py
python3 -m pytest -v "$test_file"
KDA_TEST_REFERENCE=public python3 -m pytest -v "$test_file"
python3 "$test_file" benchmark --all-dtypes --rounds 100
python3 "$test_file" smoke --arch arch22
python3 "$test_file" diagnose
```

## 开发指南：新增一个算子 | Developer Guide: Adding a New Operator

为了实现一个新算子(如`add`)，您只需要提供一个C++实现即可。

1. 首先您需要在csrc目录下使用算子名`add`建立一个文件夹，在此文件夹内使用你当前想要开发的soc名建立一个子文件夹`ascend910b`。

2. 在soc目录下新建一个`CMakeLists.txt`

    ```
    add_sources("--npu-arch=dav-2201")
    ```

    这里`dav-2201`为ascend910b芯片对应的编译参数，获取方法参考[NpuArch说明和使用指导](https://gitcode.com/cann/ops-math/wiki/NpuArch%E8%AF%B4%E6%98%8E%E5%92%8C%E4%BD%BF%E7%94%A8%E6%8C%87%E5%AF%BC.md)。

3. 在soc目录下新建一个`add.cpp`(建议使用算子名为文件名)。这个文件包含了开发一个AI Core算子所需要的全部模块。
    - 算子Schema注册
    - 算子Meta Function实现 & 注册
    - 算子Kernel实现 (Ascend C)
    - 算子NPU调用实现 & 注册

    ```cpp
    #include <ATen/Operators.h>
    #include <torch/all.h>
    #include <torch/library.h>
    #include "torch_npu/csrc/core/npu/NPUStream.h"
    #include "torch_npu/csrc/framework/OpCommand.h"
    #include "kernel_operator.h"
    #include "platform/platform_ascendc.h"
    #include <type_traits>

    namespace ascend_ops {  // 当前项目为一个命名空间
    namespace Add {         // 建议每个算子自己有一个独立的namespace，防止全局变量污染

    /**
     * 将算子schema注册给PyTorch框架
     * 框架知道有这样一个算子
     */
    // Register the operator's schema
    TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
    {
        m.def("add(Tensor x, Tensor y) -> Tensor");
    }

    /**
     * 实现算子的Meta函数，即InferShape+InferDtype
     * 根据输入推导出这个算子的输出是什么样子，需要多少空间，不需要实际计算这个算子
     */
    // Meta function implementation of Add
    torch::Tensor add_meta(const torch::Tensor &x, const torch::Tensor &y)
    {
        TORCH_CHECK(x.sizes() == y.sizes(), "The shapes of x and y must be the same.");
        auto z = torch::empty_like(x);
        return z;
    }

    /**
     * 将算子的Meta函数注册给框架
     * 框架可以调用这个Meta函数，在真正执行这个算子计算前知道需要多大空间
     * 后续可以支持torch.compile/AutoGrad/AclGraph等图加速
     */
    // Register the Meta implementation
    TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
    {
        m.impl("add", add_meta);
    }

    /**
     * NPU算子Kernel实现，使用AscendC API，面向当前的soc编写
     */
    template <typename T>
    __global__ __aicore__ void add_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, int64_t totalLength, int64_t blockLength, uint32_t tileSize)
    {
        // kernel implementation
    }

    /**
     * 实现算子调用接口
     * 在这个接口中, 需要完成NPU Kernel的调用
     * 1. 计算出输出的Tensor的个数/Shape/Dtype(可以调用Meta函数实现，也可以直接实现)
     * 2. 计算Tiling：根据Shape得到如何分块计算
     * 3. 调用NPU Kernel
     *
     */
    torch::Tensor add_npu(const torch::Tensor &x, const torch::Tensor &y)
    {
        // OptionalDeviceGuard 确保后续操作在正确的设备上下文执行
        // 它会记录当前设备状态，执行完作用域代码后自动恢复
        const c10::OptionalDeviceGuard guard(x.device());
        auto z = add_meta(x, y);
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        int64_t totalLength, numBlocks, blockLength, tileSize;
        totalLength = x.numel();
        std::tie(numBlocks, blockLength, tileSize) = calc_tiling_params(totalLength);
        auto x_ptr = (GM_ADDR)x.data_ptr();
        auto y_ptr = (GM_ADDR)y.data_ptr();
        auto z_ptr = (GM_ADDR)z.data_ptr();
        auto acl_call = [=]() -> int {
            AT_DISPATCH_SWITCH(
                x.scalar_type(), "add_npu",
                // 根据不同的数据类型，调用不同的NPU Kernel
                AT_DISPATCH_CASE(torch::kFloat32, [&] {
                    using scalar_t = float;
                    add_kernel<scalar_t><<<numBlocks, nullptr, stream>>>(x_ptr, y_ptr, z_ptr, totalLength, blockLength, tileSize);
                })
                AT_DISPATCH_CASE(torch::kFloat16, [&] {
                    using scalar_t = half;
                    add_kernel<scalar_t><<<numBlocks, nullptr, stream>>>(x_ptr, y_ptr, z_ptr, totalLength, blockLength, tileSize);
                })
                AT_DISPATCH_CASE(torch::kInt32, [&] {
                    using scalar_t = int32_t;
                    add_kernel<scalar_t><<<numBlocks, nullptr, stream>>>(x_ptr, y_ptr, z_ptr, totalLength, blockLength, tileSize);
                })
            );
            return 0;
        };
        // 需要使用RunOpApi/RunOpApiV2接口调用，保证时序与TorchNPU调用aclnn接口一致。
        at_npu::native::OpCommand::RunOpApi("Add", acl_call);
        return z;
    }

    /**
     * 将算子的调用函数注册给框架，Device为PrivateUse1
     * 框架知道当输入均在NPU Device上时，Dispatch到这个算子实现
     */
    // Register the NPU implementation
    TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
    {
        m.impl("add", add_npu);
    }

    }  // namespace Add
    }  // namespace ascend_ops

    ```

4. 参考[安装步骤](#安装步骤--installation-steps)章节重新构建Wheel包并安装。
5. 基于pytest测试算子API，请参考[test_add.py](tests/add/test_add.py)的实现。
