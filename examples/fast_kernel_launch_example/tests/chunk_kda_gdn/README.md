# KDA / GDN 独立直调接口与详细设计

## 1. 接口

导入位置：`ascend_ops.chunk_kda_gdn`。这四个入口使用原算子的 tiling 与 kernel，通过原生 `<<<>>>` 提交执行。

```python
chunk_kda_fwd(q, k, v, g, beta, scale, chunk_size=64, *,
              layout="BSND", initial_state=None, output_final_state=False,
              cu_seqlens=None, chunk_indices=None, safe_gate=False,
              lower_bound=-5.0, use_gate_in_kernel=False, A_log=None,
              dt_bias=None, disable_recompute=False,
              return_intermediate_states=False, state_v_first=False)

chunk_kda_bwd(q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
              scale, *, raw_g, A_log, dt_bias=None, cu_seqlens=None,
              chunk_indices=None, chunk_size=64, safe_gate=True,
              lower_bound=-5.0, use_gate_in_kernel=True, layout="BNSD")

chunk_gdn_fwd(q, k, v, g, beta, *, scale=None, chunk_size=64,
              layout="BNSD", initial_state=None, output_final_state=False,
              cu_seqlens=None, chunk_indices=None, use_exp2=False,
              disable_recompute=True, return_intermediate_states=False,
              state_v_first=False)

chunk_gdn_bwd(q, k, v, g, beta, A, d_o, scale, *, chunk_size=64,
              layout="BNSD", initial_state=None, dht=None,
              cu_seqlens=None, chunk_indices=None, use_exp2=False,
              state_v_first=False)
```

输入约定：

| 项目 | 约定 |
| --- | --- |
| Q/K/V | 连续 NPU Tensor，BF16；K=V=128，chunk_size=64 |
| head 关系 | HK 为 Q/K 的 head 数，HV 为 V 的 head 数；HV/HK 为 1～16 的整数 |
| dense QKV | `BSND`: `[B,T,H,D]`；`BNSD`: `[B,H,T,D]` |
| KDA packed QKV | `TND`: `[T,H,D]`；`NTD`: `[H,T,D]`，需提供 cu_seqlens |
| GDN packed QKV | 使用 rank-4 QKV、物理 B=1 和 cu_seqlens |
| KDA 前向 g / beta | 与 QKV 的 token/head 布局一致；g 末维为 K，beta 无末维；分别支持 BF16 / FP32 |
| KDA 反向 raw_g / beta / d_o | token-major；dense 分别为 `[B,T,HV,K]`、`[B,T,HV]`、`[B,T,HV,V]`；packed 去除 B 维 |
| KDA 反向保存值 | gk、Aqk、Akk、w、qg、kg、v_new 为 head-major；h 为 chunk-major |
| GDN g / beta | `[B,T,HV]`，分别支持 BF16 / FP32；反向 g 为累计门值，A 来自前向返回槽 3 |
| A_log / dt_bias | FP32，A_log 为 `[HV]`；前向 dt_bias 为 `[HV*K]`，反向接受连续的 HV*K 个元素；dt_bias 可省略 |
| initial_state / final_state | `[序列数,HV,K,V]`，state_v_first=True 时末两维按 V,K 解释；dtype 遵循原算子契约 |
| cu_seqlens | Host int64 Tensor 或整数序列，包含 0 与总 token 数 |
| chunk_indices | Host int64，按 sequence-major 排列的 `(seq_id, local_chunk_id)`，省略时根据 cu_seqlens 生成 |
| scale | KDA 与反向入口必传；GDN 前向默认 `K**-0.5` |

接口固定使用未做 L2Norm 的 Q/K 和未经 sigmoid 的 beta。KDA 使用 exp2，反向使用已保存前向中间量；GDN 不在 kernel 内计算 raw gate。其它功能开关继续通过现有 ACLNN 接口使用。

返回值按原 `fla_npu.ops.ascendc` 的槽位、dtype、shape 与可选性组织：

| 入口 | 按顺序返回 |
| --- | --- |
| KDA 前向 | `o, final_state, gk, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state` |
| KDA 反向 | `dq, dk, dv, d_beta, d_g, None, d_A_log, d_dt_bias` |
| GDN 前向 | `o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd` |
| GDN 反向 | `dq, dk, dv, d_beta, d_g, dh0, None, None` |

前向 `o` 为 token-major。KDA 前向的最后一个槽位保留调用者 initial_state 的别名；Aqk/Akk 始终返回，w/u/qg/kg/v_new 由 disable_recompute 控制，h 由 disable_recompute 或 return_intermediate_states 控制。GDN 的 g_cumsum/A 由 disable_recompute 控制；本入口不启用 L2Norm / beta sigmoid，因此 beta_eff/q_rstd/k_rstd 为 None，保存模式下 q_hat/k_hat 返回原 q/k。

## 2. 修改范围

关联 [#675](https://github.com/flashserve/flash-linear-attention-npu/issues/675)、[#676](https://github.com/flashserve/flash-linear-attention-npu/issues/676)、[#677](https://github.com/flashserve/flash-linear-attention-npu/issues/677)、[#678](https://github.com/flashserve/flash-linear-attention-npu/issues/678)。采用 [PR #92](https://github.com/flashserve/flash-linear-attention-npu/pull/92) 的独立示例接入方式。

生产目录只有两处 tiling 接入调整：

1. KDA 前向 tiling 字段列表提取为 `chunk_kda_fwd_tiling_fields.def`，Host 序列化结构和示例的普通 C++ 数据结构共同包含该列表，字段顺序、类型保持一致。
2. GDN Prepare 的原 tiling 函数去除文件内链接限制，供示例直接链接；函数计算保持原样。

其它实现、Python 封装、测试均位于本 example。现有公开 `fla_npu.ops.ascendc` 接口仍可作为独立 ACLNN 基线。

## 3. Host tiling 接入

`binding.cpp` 接收 Tensor 与命名属性，整理输入输出描述。`tiling.cpp` 使用 CANN ContextBuilder 构造原算子需要的 TilingContext，直接调用原 `Tiling4...` 函数，得到原序列化 tiling、TilingKey、blockDim 和 workspace 大小。

输入可选槽位通过 IrInstanceNum 保留逻辑索引；CPU 序列元数据携带实际数据，NPU 输入只提供 shape/dtype。属性顺序与原 op 定义一致。原 tiler 读取 double 属性时保留其 64 位表示，float 属性仍按 32 位传入。ContextBuilder 的平台资源来自当前设备，架构选择继续由原 tiler 的 GetCurNpuArch 决定。

Host plan 使用最多 128 项的进程内缓存；key 包含 stage、设备、执行流、输入输出 shape/dtype、全部属性以及 CPU 序列元数据的实际字节。缓存保存不可变 tiling 与序列元数据快照，并保留 pinned Host / device Tensor，避免预热后重复 H2D。不同流分别建项，Python 退出前显式清理缓存。workspace 每次调用独立分配，不额外清零整块 workspace。

GDN Prepare 的固定输出槽位中，`beta_eff` 即使不向 Python 返回，也要提供完整 `[B,HV,T]` FP32 暂存空间：原 A5 kernel 依照指针是否为空决定写出，不能用单元素 Tensor 占位。模型用例对应的暂存大小最大为 8 MiB，计入峰值显存。设备架构按设备缓存；packed 序列计数先将 CPU 元数据转为 Python 数值列表，避免逐个 Tensor 标量读取。

PyTorch 绑定与 SDK tiling 分开编译，SDK 部分使用 CANN 的 C++ ABI。私有边界只传递描述数据、数值属性和字节 tiling；没有 Torch/GE 对象或 std::string 跨 ABI 传递。

## 4. 原生启动与资源管理

各 `Launch*.cpp` 按原 tiler 的 TilingKey 选择模板，使用 `<<<blockDim, nullptr, stream>>>` 启动原 global entry。dtype 变体分别编译，保证 raw g 与 beta 的类型可独立选择。Device 编译包含原 kernel 源文件；Host 编译只保留同签名启动占位定义，交由编译器生成启动桩。

`kernel_entry.h` 只提供原生启动所需的 tiling 读取和 system workspace 安装：按原结构读取 tiling，并在原 GetUserWorkspace 之前设置 system workspace。算子的计算体继续来自原文件。原始数字 TilingKey 宏和模板参数同时匹配；混合核启动声明保留原 AIC:AIV 配比与调度模式。原生编译使用 `-fno-strict-aliasing`，防止序列化 tiling 的逐字读取被编译器按严格别名规则消除。

workspace 与 device tiling 使用 PyTorch allocator，CPU tiling 使用 pinned allocation。输入、输出、workspace、device tiling 与 Host tiling 的拥有者由 OpCommand 回调显式捕获。执行使用输入设备的 guard 与当前流，不在入口中做全局 synchronize 或使用裸 aclrtFree。

## 5. 构建与调用

先在对应平台安装干净主线的 fla_npu wheel，作为 ACLNN 基线。然后构建本示例：

```bash
source /usr/local/Ascend/cann/set_env.sh
cd examples/fast_kernel_launch_example
NPU_ARCH=ascend910b FAST_KERNEL_OP_NAME=chunk_kda_gdn python3 setup.py cmake_build
# A5 改为 NPU_ARCH=ascend950
```

```python
from ascend_ops.chunk_kda_gdn import chunk_gdn_fwd
result = chunk_gdn_fwd(q, k, v, g, beta, layout="BSND",
                       output_final_state=True, disable_recompute=True)
```

该可选 example 与 PR #92 一样使用本机 Torch/torch_npu C++ 头文件，需针对相应版本重新构建；不作为稳定 ABI wheel 的替代品。

## 6. 验证与验收

```bash
python3 -m pytest tests/chunk_kda_gdn -v -s
```

测试直接调用干净主线 `fla_npu.ops.ascendc`，同一份输入分别传给 ACLNN 与独立入口。检查返回槽位数、None、shape、dtype、有限值以及每个 Tensor 的完整内容，当前采用零容差；基线报错或非有限值也会失败，不记为通过。

覆盖 HV/HK=1～16、g/beta 的四种 BF16/FP32 组合、BSND/BNSD、单块、多块、尾块、packed 序列和空序列元数据，并提供 KDA 的 TND/NTD、初始状态、独立流、同 shape 不同序列边界及额外输入值域的用例。性能用例固定为 B=1、HK=16、HV=32、T=11264 dense，以及 T=65536、平均序列长 1024 的 packed 输入。pytest 预热后同步测量 Python 调用链中位耗时与 allocator 峰值，额外显存门槛为 200,000,000 字节。

设备性能另用 msprof `op_summary` 的 `Task Duration(us)` 对照。每条路径固定运行 13 次，去除前 3 次预热，汇总每次调用的全部算子任务（包括布局转换），再取 10 次平均；反向测试构造输入缓存时的一次前向不计入反向计时。设备耗时也要求不超过 ACLNN。Python 调用链计时和设备计时分别记录，不能用其中一种口径替代另一种。

任何未通过或未执行的项目均属于未达成的验收项。特别是主线 ACLNN 自身拒绝的 shape，应保留报错并说明基线限制，不能通过改写 kernel、跳过输出或缩小输入值域将其记为通过。

### 当前验证状态

ACLNN 对照使用独立安装的干净主线 `1a288dc4451aeaf841b68343f186dd3f2374b9a1`。下表为实际状态，未通过项不计入完成。

| 环境 / 项目 | 结果 |
| --- | --- |
| A2 / CANN 9.2.1 / Torch 2.7.1、torch_npu 2.7.1.post5，6 号卡完整 350 项 | 280 通过、70 失败；其中功能矩阵 270/64、额外值域 6/2、模型 4/4；进程正常退出并返回测试失败状态 |
| 上述 64 项失败 | 60 项为主线 KDA 反向公开入口在 HV/HK>1 时拒绝 q/k/v shape；4 项为主线 GDN 前向拒绝空序列，反向用例也在准备前向缓存时失败 |
| A2 模型用例 | 已执行的六项可比较场景完整输出精确一致，额外显存满足 200 MB 门槛；性能仍需收敛。两项 KDA 反向模型在 ACLNN 基线的 GVA 校验处失败 |
| A5 / CANN 9.2.1 / Torch、torch_npu 2.12.0，前向 178 项 | 173 通过、5 失败。128 项 head ratio/dtype 全部通过；失败为 GDN 两项 packed 空序列最终状态不一致、一项单位正态输入基线非有限值，以及两项 KDA 模型调用链计时退化 |
| A5 反向 | 小 shape 的 GDN 反向曾通过精确对照；扩展 GDN/KDA 反向仍出现 507015 设备访存异常，尚未通过验收 |
| A3、CANN 8.5、正式 ATK 与仓库完整 NPU CI | 未执行 |

额外输入值域用例为 6 通过、2 失败；失败发生在单位正态输入下 ACLNN GDN 前后向 output[0] 非有限值。最新 A2 模型 pytest 结果为 4 通过、4 失败：四项 GDN 的 Python 调用链计时达标，两项 KDA 前向分别慢约 2.2% 和 21.3%，两项 KDA 反向被基线 GVA 校验拒绝。A2 6 号卡调用链中位数如下，单位 ms：

| 场景 | 算子 | ACLNN | 直调 |
| --- | --- | ---: | ---: |
| dense T=11264 | KDA 前向 | 4.587 | 4.688 |
| dense T=11264 | GDN 前向 | 3.203 | 3.118 |
| dense T=11264 | GDN 反向 | 7.133 | 7.076 |
| packed T=65536 | KDA 前向 | 23.069 | 27.974 |
| packed T=65536 | GDN 前向 | 16.227 | 16.189 |
| packed T=65536 | GDN 反向 | 35.943 | 35.735 |

同一轮 A2 6 号卡的 msprof 设备计时如下，单位 µs；正值表示直调更慢，严格门槛仍按未达标记录：

| 场景 | 算子 | ACLNN | 直调 | 变化 |
| --- | --- | ---: | ---: | ---: |
| dense T=11264 | KDA 前向 | 4489.436 | 4362.949 | -2.82% |
| dense T=11264 | GDN 前向 | 2989.474 | 2975.992 | -0.45% |
| dense T=11264 | GDN 反向 | 6961.691 | 7000.498 | +0.56% |
| packed T=65536 | KDA 前向 | 21840.572 | 21776.231 | -0.29% |
| packed T=65536 | GDN 前向 | 26405.944 | 15957.235 | -39.57% |
| packed T=65536 | GDN 反向 | 34978.725 | 35373.079 | +1.13% |

本轮 packed GDN 前向 ACLNN 的 10 个样本为 24743～28065 µs，明显高于早先约 15669 µs 的采样，该组暂不据此宣称加速，仍需复核采样波动。GDN 反向两项分别慢 0.56% 和 1.13%，设备性能未达标。packed GDN 反向的首次 msprof 导出失败，表中使用单独重采并成功导出的原始 CSV。

本示例当前保留失败用例，不将基线不支持、未执行或设备异常标为通过。
