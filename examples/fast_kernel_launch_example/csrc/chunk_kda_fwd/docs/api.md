# chunk_kda_fwd 独立直调接口

```python
import torch
import ascend_ops  # loads the compiled example

torch.ops.ascend_ops.chunk_kda_fwd(
    q, k, v, g, beta, scale, chunk_size=64, layout="BSND",
    initial_state=None, output_final_state=False, cu_seqlens=None,
    chunk_indices=None, safe_gate=False, lower_bound=-5.0,
    use_gate_in_kernel=False, A_log=None, dt_bias=None,
    disable_recompute=False, return_intermediate_states=False,
    state_v_first=False,
)
```

这是可选 example 的一个正向入口。基准为 `fla_npu.ops.ascendc.npu_chunk_kda_fwd`；
参数含义与该入口同名参数一致，g/beta 的类型直接从 Tensor 获取。
生产 Python、ACLNN、stable ABI 和默认分派不变。

## 输入与属性

记 HK 为 q/k head 数，HV 为 v head 数，T 为 token 数，C=64，K=V=128。

| 参数 | 约束与含义 |
| --- | --- |
| q、k | 同 shape 的 NPU BF16 Tensor；BSND 为 `[B,T,HK,K]`，BNSD 为 `[B,HK,T,K]`，TND 为 `[T,HK,K]`，NTD 为 `[HK,T,K]` |
| v | NPU BF16；与 q 使用同一布局，以 HV、V 替换 HK、K |
| g | NPU BF16 或 FP32；与 v 相同布局和 shape；核内 gate 模式输入 raw gate，否则输入以 exp2 为底的 gate 值 |
| beta | NPU BF16 或 FP32，独立于 g；形状为 v 去除最后一维，使用 v 的布局；不在本入口内做 sigmoid |
| scale | Python float，注意力缩放系数 |
| chunk_size | 仅 64 |
| layout | `BSND`、`BNSD`、`TND`、`NTD`；rank-3 布局必须提供变长边界 |
| initial_state | 可选连续 NPU FP32 `[N,HV,K,V]`；`state_v_first=True` 时为 `[N,HV,V,K]`；定长 N=B，变长 N=序列数；原入口的原位更新与别名规则适用 |
| output_final_state | 是否返回最终状态，默认 False |
| cu_seqlens | 可选 CPU int64 Tensor 或整数序列 `[N+1]`，首项 0、末项 T、非递减；rank-4 变长输入要求 B=1 |
| chunk_indices | 可选 CPU int64 Tensor 或扁平整数序列，内容为顺序排列的 `(sequence_id, chunk_id)`；省略时根据 cu_seqlens 生成 |
| safe_gate、lower_bound | gate 安全模式与下界；默认 False、-5.0；lower_bound=None 等同 -5.0 |
| use_gate_in_kernel | 默认 False；True 时传入 raw g，并提供 A_log |
| A_log、dt_bias | 核内 gate 的 FP32 NPU 参数；A_log 为 `[HV]`，dt_bias 可省略或为 `[HV*K]`；具体合法性由原 tiler 检查 |
| disable_recompute | True 时返回 w/u/qg/kg/v_new 保存值，默认 False |
| return_intermediate_states | 是否返回块状态 h，默认 False；disable_recompute=True 也返回 h |
| state_v_first | 状态最后两维的排列，默认 False |

输入在同一 NPU，QKV 为 BF16，HK、HV 均在 1～128，HV/HK 为 1～16 的整数，K=V=128。
支持定长 B≥1、变长 B=1，以及尾块。非连续输入由布局整理后交给原 tiler；
序列元数据留在 CPU 参与 tiling，再由适配层复制到设备。
本示例采用未归一化 Q/K、原始 beta、use_exp2=True 的现有语义；
不额外暴露原公开入口的 norm/sigmoid 或 chunk32 等扩展选项。

## 返回值

始终返回 12 个槽位，与 ACLNN Python 对照入口逐槽一致：

| 槽位 | 名称 | shape / dtype / 可选性 |
| --- | --- | --- |
| 0 | attn_out | BF16，定长 `[B,T,HV,V]`，rank-3 输入 `[T,HV,V]` |
| 1 | final_state | 请求时 FP32 `[N,HV,K,V]` 或 V-first，否则 None |
| 2 | gk | FP32，head-major `[B,HV,T,K]`；rank-3 去掉 B；核内 gate 且不保存时 None |
| 3、4 | Aqk、Akk | BF16，head-major `[B,HV,T,C]`；rank-3 去掉 B |
| 5、6、7、8、9 | w、u、qg、kg、v_new | disable_recompute=True 时为 BF16 head-major；w/qg/kg 最后一维 K，u/v_new 为 V，否则 None |
| 10 | h | 保存状态时 BF16 `[B,NC,HV,K,V]`，按 state_v_first 调整末两维；rank-3 去掉 B，否则 None |
| 11 | initial_state_out | 调用方传入的 initial_state 对象，未传入则 None |

NC 为定长单 batch 的 chunk 数或变长全部序列的 chunk 数之和。
输出及所有保存值均以原 ACLNN 路径的实际行为为准，测试比较全部元素和 None 槽位。

## 错误与执行

Host 对 BF16 QKV、g/beta dtype、K/V、chunk_size、head ratio 和 rank 做检查，
错误为含实际值的 RuntimeError。其它 shape、属性和元数据约束由原 Host tiler 检查，
拒绝时报告算子名与 tiling 失败；未知布局和非 CPU 元数据由 C++ 入口报告 ValueError。
调用在输入设备的当前流提交，返回不做全设备同步；调用方按 PyTorch 流规则建立依赖。

## 构建与示例

在 `examples/fast_kernel_launch_example` 下，加载与 Torch 匹配的 CANN 环境后执行：

```bash
cmake -S . -B build-kda-fwd \
  -DNPU_ARCH=ascend910b -DFAST_KERNEL_OP_NAME=chunk_kda_fwd \
  -DKDA_FWD_USE_HOST_TILING=ON \
  -DTorch_DIR="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')/Torch" \
  -DTORCH_NPU_PATH="$(python3 -c 'import os,torch_npu; print(os.path.dirname(torch_npu.__file__))')"
cmake --build build-kda-fwd --parallel 4
# A5 将 NPU_ARCH 改为 ascend950。
```

新构建选项显式选择原 Host tiler 的直调入口；默认 OFF，原有限定版 example 的构建选择保持兼容。
使用该 C++ 注册入口前需先完成上述构建；`ascend_ops` 的 Python 文件无修改。详设见 [design.md](design.md)，
测试命令和实际验证结果见 [测试说明](../../../tests/chunk_kda_fwd/README.md)。

`KDA_FWD_USE_HOST_TILING` 是仅用于本 example 的 CMake BOOL 选项，默认值 OFF；
由 `chunk_kda_fwd/ascend910b`、`ascend950` 的 CMake 消费，命令行 `-D` 更新对应构建目录的缓存。
只使用 ON/OFF，其他值遵循 CMake BOOL 解释，不读取同名环境变量；回退时设为 OFF，
并使用独立构建目录重新构建。ON 已在上述 A2/A5 配套环境验证。默认 OFF 保留原示例正文，
其在当前环境已有基线构建失败，不能视为本次验证通过的入口，具体诊断见测试说明。

`DIRECT_GATE_CODE`、`DIRECT_BETA_CODE`、`DIRECT_GATE_TYPE`、`DIRECT_BETA_TYPE` 和
`DIRECT_KERNEL_NAME` 是 CMake 生成的私有编译定义，用于 dtype 实例与符号；
`DIRECT_KERNEL_INSTANCE`、`DIRECT_HOST_TILING` 分别选择现有源文件的 dtype 与 SDK ABI 分支；
`DIRECT_TORCH_BINDING` 选择同一文件的新 Torch 入口，`DIRECT_KERNEL_ENTRY` 为 H/Finalize 启用入口准备；
原有 `CHUNK_KDA_PREPARE_RUNTIME_KEYS` 选择 Prepare 的 runtime-key 模板 ABI，均由 CMake 按目标自动设置；
`OBJECTS_LIST` 是构建脚本更新的 INTERNAL 对象列表。它们不接受调用方配置或环境变量覆盖，
生命周期仅限当前构建，禁止手工改值替代 dtype 自动选择。
