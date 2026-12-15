# KDA 正向直调示例

`torch.ops.ascend_ops.chunk_kda_fwd` 在当前 NPU 流上用 Ascend C `<<<>>>` 启动 kernel。
它接收逐步门控值或核内门控的原始输入，与 `fla_npu.ops.ascendc.chunk_kda_fwd`
的 chunk64 接口对照。原有的 `chunk_kda_fwd_direct` 继续接收预先累加的 FP32
`gk`、FP32 `beta` 和 BNSD 输入。两种入口的门控含义不同，不能直接交换 `g` 和 `gk`。

## 构建和调用

按[示例环境部署](../../README.md)准备 CANN、PyTorch、torch_npu 和构建工具。
在 `examples/fast_kernel_launch_example` 下执行以下命令。A5 将 `ascend910b` 换成
`ascend950`，不同架构使用独立构建目录和对应的软件环境。

```bash
NPU_ARCH=ascend910b FAST_KERNEL_OP_NAME=chunk_kda_fwd python3 -m pip wheel . --no-build-isolation --no-deps -w dist
python3 -m pip install --force-reinstall --no-deps dist/ascend_ops-*.whl
```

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
result = torch.ops.ascend_ops.chunk_kda_fwd(
    q, k, v, g, beta, 128 ** -0.5, output_final_state=True,
    cu_seqlens=[0, 63, 128],  # 定长调用时省略此参数
)
assert len(result) == 12
assert result[0].shape == (1, 128, 4, 128)
assert result[1].shape == (2, 4, 128, 128)
```

## 参数和兼容性

前六项 `q, k, v, g, beta, scale` 必传。`chunk_size=64` 后的参数均以关键字传入。
同一次调用的输入位于同一设备，可传非连续视图。支持 Meta 推导。示例只注册前向。

| 参数 | 要求和默认行为 |
| --- | --- |
| `q, k, v` | BF16。Q/K 的头数为 HK，V 的头数为 HV，HV/HK 是 1 至 16 的整数。K=V=128。 |
| `g, beta` | 两者分别可选 BF16 或 FP32。`g` 与 V 同形，`beta` 去掉最后一维。 |
| `scale, chunk_size` | 有限浮点缩放值，块长只支持 64。 |
| `layout="BSND"` | 支持 BSND、BNSD、TND、NTD。S/T 为 token 数，N 为头数。TND、NTD 省略 batch 维。 |
| `cu_seqlens=None, chunk_indices=None` | 定长时省略。变长 B=1，传从 0 到 T 的非递减整数列表。块索引为按序列排列的展平整数对 `[seq0, chunk0, ...]`，缺省时按每段长度向上取整生成。 |
| `initial_state=None, output_final_state=False` | 状态 FP32，形状为 `[序列数, HV, K, V]`，定长时序列数为 B。`state_v_first=True` 将状态末两维解释为 V、K，默认 False。 |
| `use_gate_in_kernel=False` | 默认 `g` 是逐步的 log 衰减。设为 True 时传原始 `g` 和 FP32 `A_log[HV]`，可传 FP32 `dt_bias[HV*128]`，两者默认 None。 |
| `safe_gate=False, lower_bound=None` | 核内门控默认使用 softplus，开启 safe gate 时使用 sigmoid，界限在 [-5, 0)，默认 -5。三阶段路径开启 safe gate 需要核内门控。 |
| `use_qk_l2norm_in_kernel=False, epsilon=1e-6` | 启用时在 Prepare 内对 Q/K 归一化，epsilon 必须为有限正数。 |
| `use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False` | 开启 sigmoid 后接收原始 beta。仅在此模式下可开启 `allow_neg_eigval`，计算两倍 sigmoid。 |
| `use_exp2=True` | 选择以 2 为底的指数域。设为 False 时使用自然指数。 |
| `disable_recompute=False, return_intermediate_states=False` | 控制中间张量和每块状态的返回，见下表。 |

与 Python 分发一致，默认由 `HV × 块数` 是否达到 4096 选择融合路径或三阶段路径。
定长按单条序列计算块数，变长按各序列的块数求和。非默认归一化、beta 激活或指数开关
选择三阶段路径。空子序列使用融合路径，不能同时请求三阶段专有选项。
A5 的部分尾块和单核处理多个头的场景使用独立的 Prepare、FwdH 和 Finalize 启动。
A2 三阶段调用未提供初态也未请求末态时，FwdH 仍完成最后一次状态更新。临时末态
优先复用 Finalize 尚未写入的输出空间，空间不足时分配一个 FP32 状态缓冲区。
所有路径复用仓内算子实现，直调无需执行 ACLNN。

三阶段路径接受以下可选连续输出缓冲区，默认为 None。可单独指定，不能与输入或其他
输出重叠。它们由算子原地写入，返回值仍是 12 项。下表中 `[B, ...]` 的 B 在 TND、NTD
下省略，状态的序列数维始终保留。

| 缓冲区 | 形状 | 类型 |
| --- | --- | --- |
| `q_hat_out, k_hat_out` | [B, HK, T, 128] | BF16 |
| `q_rstd_out, k_rstd_out` | [B, HK, T] | FP32 |
| `beta_eff_out` | [B, HV, T] | FP32 |

## 返回值

按下表的下标顺序返回。没有请求的可选项为 None。

| 下标 | 名称、形状和类型 | 返回条件 |
| --- | --- | --- |
| 0 | `out` [B, T, HV, 128] BF16 | 始终为序列优先 |
| 1 | `final_state` [序列数, HV, K, V] FP32 | `output_final_state` |
| 2 | `gk` [B, HV, T, 128] FP32 | 外部门控或 `disable_recompute` |
| 3、4 | `Aqk, Akk` [B, HV, T, 64] BF16 | 始终返回 |
| 5 至 9 | `w, u, qg, kg, v_new` [B, HV, T, 128] BF16 | `disable_recompute` |
| 10 | `h` [B, 块数, HV, K, V] BF16 | `disable_recompute` 或 `return_intermediate_states` |
| 11 | `initial_state` | 原输入的别名，未提供时为 None |

## 验证

安装同一版本的 `fla_npu` 与 OPP，在仓库根目录运行下列命令。精度测试逐项检查
返回值、可选缓冲区、形状、类型和全张量数值。性能脚本预热后交替运行 Python 和直调，
同步计时并输出中位耗时、原始样本及相对调用前的峰值分配字节数。

```bash
test_dir=examples/fast_kernel_launch_example/tests/chunk_kda_fwd
python3 -m pytest -v "$test_dir"
python3 "$test_dir/benchmark_chunk_kda_fwd.py" --all-dtypes --rounds 100
python3 "$test_dir/benchmark_chunk_kda_fwd.py" --all-dtypes --rounds 100 --save
python3 "$test_dir/benchmark_chunk_kda_fwd.py" --all-dtypes --rounds 100 --no-state
# 重放现有 smoke 输入需安装 ATK，A5 改用 arch35
python3 "$test_dir/replay_smoke.py" arch22
python3 "$test_dir/diagnose_head_reuse.py"
```

在 Ascend950 上，短定长、HV 超过可用 AIC 核数时，原版 Python 接口对相同输入的
多次调用可能产生不同结果。`diagnose_head_reuse.py` 分别核对两条路径的重复结果，
并在参考侧按完整的 Q/K 头组执行后拼回全部输出。该诊断独立统计，保留 pytest
对原始整头调用的所有结果。重放 smoke 输入仅做 Python 与直调的对照，不替代 ATK 的 CPU 标杆。
