# MegaRecurrentKda 接口

## 模型交付白名单（双层硬拦截契约）

`npu_mega_recurrent_kda`、`npu_mega_recurrent_kda_metadata` 与底层 C++ `aclnn` / `op_host` 对几何维度与前缀契约执行双层硬报错拦截（超出白名单直接抛出 `ValueError` 或返回 `ACLNN_ERR_PARAM_INVALID`，**0 次非法 AICore launch**），同时完整保留 **BF16** 与 **MXFP8** 双数据类型兼容：

- `hidden_size == 7168`
- `num_qk_heads == num_v_heads == N`，且 `N ∈ {6, 12, 96}`
- `head_k_dim == 128`，`head_v_dim == 128`
- `conv_kernel_width == 4`（支持 `[4, 3P]`、`[3, N, 4, 128]`、`[3, 4, 128]` 三种卷积权重布局）
- 总 Token 数：`1 <= T <= 384`
- 批次与变长前缀：`B >= 1`；TH 模式下 `cu_seqlens` 为 1D 连续 `INT32` / `INT64` 向量，长度 `B + 1` 且满足 `0 == cu[0] <= cu[1] <= ... <= cu[B] == T`（**完整兼容含 `L_i = 0` 空序列及 `B > T` 的 Decode-CP / DCP 输入**）

## Python 接口

```python
from fla_npu.ops.ascendc import npu_mega_recurrent_kda, npu_mega_recurrent_kda_metadata

out, conv_state, replay_u, replay_k, replay_decay = npu_mega_recurrent_kda(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    output_gate_projection_weight,
    output_projection_weight,
    conv1d_weight,
    conv_state,
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    state_indices,
    conv_num_accepted_tokens,
    a_log,
    dt_bias,
    output_norm_weight,
    cu_seqlens=None,
    metadata=None,
    qkv_projection_weight_scale=None,
    scale=1.0,
    lower_bound=-5.0,
    rms_norm_eps=1e-6,
    qkv_scale_alg=0,
    use_device_metadata=False,
)
```

## 输入与输出

用 `H = 7168` 表示隐藏维，`N ∈ {6, 12, 96}` 表示头数，`D = 128` 表示每头维度，`P = N × D`，`L_max` 表示批内最大序列长度。输入支持连续序列 `BSH`（形状 `[B, S, H]`，`T = B × S`）和变长打包 `TH`（形状 `[T, H]`），需满足 `1 <= T <= 384`。`qkv_projection_weight` 依次包含 Q、K、V 三段投影；若传入 E4M3FN 权重与 `qkv_projection_weight_scale`，则启用 MXFP8 QKV 路径，否则使用 BF16 路径。

| 张量 | dtype | 形状 | 约定 |
|---|---|---|---|
| `hidden_states` | BF16 | `[B, S, 7168]` 或 `[T, 7168]` | `1 <= T <= 384` |
| `qkv_projection_weight` | BF16 或 E4M3FN | BF16: `[3P, 7168]`；MXFP8: `[1, 7168, 3P]`（FRACTAL_NZ） | 通道按 Q、K、V 排列 |
| `qkv_projection_weight_scale` | `None` 或 E8M0 / uint8 | MXFP8: `[1, 112, 3P, 2]`（`H/64 = 112`） | BF16 路径传 `None` |
| `decay_projection_a_weight` | BF16 | `[128, 7168]` | 按行主序连续 |
| `decay_projection_b_weight` | BF16 | `[P, 128]` | 按行主序连续 |
| `beta_projection_weight` | BF16 | `[N, 7168]` | 按行主序连续 |
| `output_gate_projection_weight` | BF16 | `[P, 7168]` | 按行主序连续 |
| `output_projection_weight` | BF16 | `[7168, P]` | 按行主序连续 |
| `conv1d_weight` | BF16 | `[4, 3P]`、`[3, N, 4, 128]` 或 `[3, 4, 128]` | 卷积核宽度固定为 `4` |
| `conv_state` | BF16 | `[slots, length, 3P]` | `length >= L_max + 2` |
| `checkpoint_state` | FP32 | `[slots, N, 128, 128]` | 只读输入，算子不修改 |
| `replay_u` / `replay_k` / `replay_decay` | FP32 / FP16 / FP32 | `[slots, N, capacity, 128]` | `capacity >= L_max` |
| `state_indices` / `conv_num_accepted_tokens` | INT32 | 各为 `[B]` | 物理槽互异且落在 `[0, slots)`，已接受 token 数落在 `[0, L_max - 2]` |
| `a_log` / `dt_bias` | FP32 | `[N]` / `[N, 128]` | 输入值有限 |
| `output_norm_weight` | FP32 | `[128]` | 输入值有限 |
| `cu_seqlens` | INT32 / INT64 / `None` | TH 传 `[B + 1]`，BSH 传 `None` | 满足 `0 == cu[0] <= cu[1] <= ... <= cu[B] == T`（允许 `L_i = 0` 空序列与 `B > T`） |

除五个状态池的槽轴可留间隙外，各张量按行主序连续，槽间不得重叠。TH 变长输入允许含 `L_i = 0` 的空序列槽位（对应物理状态槽保持 **0 字节修改**）。`scale`、`lower_bound`、`rms_norm_eps` 须为有限 FP32 值，其中 `scale` 允许为 0（按 0 缩放），`lower_bound ∈ [-5, 0]`，`rms_norm_eps >= FLT_MIN`。

`out` 为新分配的 BF16 张量，形状与 `hidden_states` 相同；其余四项（`conv_state`、`replay_u`、`replay_k`、`replay_decay`）原地更新返回。每个活跃序列槽仅写 `conv_state` 的前 `L_i + 2` 行与 `replay_*` 的前 `L_i` 行，空序列槽（`L_i = 0`）、未使用槽、槽间填充与 `checkpoint_state` 均保持原值。

## 设备元数据调度表接口（TH / BSH）

TH 布局可在一次 forward 的 KDA 层循环前生成序列调度表 `plan`，在同设备、同 token 排列及前缀条件下跨层复用。批次重排、前缀更新或 token 数变化后须重新生成。

```python
plan = npu_mega_recurrent_kda_metadata(cu_seqlens, tokens=hidden_states.shape[0])
for layer_inputs in kda_layers:
    outputs = npu_mega_recurrent_kda(**layer_inputs, cu_seqlens=cu_seqlens, metadata=plan)
```

`cu_seqlens` 为设备上连续的 `INT32` 或 `INT64` 向量（`1 <= tokens <= 384`）。输出 `plan` 为连续 `INT32` 向量，长度为 `2 + ceil(T / 16)`，前两项分别记录是否跨越 64 行与最大序列长度，后续各项依次记录第 `0, 16, 32, ...` 行的所属序列索引。

BSH 布局可传入 `use_device_metadata=True`，直接从设备读取 `state_indices` 与 `conv_num_accepted_tokens`。C++ 对应接口为 `aclnnMegaRecurrentKdaMetadata` 与 `aclnnMegaRecurrentKdaV2`。

## Ascend 950 MXFP8 QKV 投影

在 `npu_mega_recurrent_kda` 中传入 E4M3FN `qkv_projection_weight` 和配对的 `qkv_projection_weight_scale` 即可启用 MXFP8 路径。输入激活保持 BF16，核内由 64-AIV SIMD 沿 `H = 7168` 每 32 个元素动态量化为 E4M3FN，并配合 E8M0 scale 由 MX Cube 完成投影后向因果卷积交接 BF16。`decay_a/b`、`beta`、`gate` 与 `out` 仍使用 BF16 投影。

| 参数 | 模型输入约定 |
| :--- | :--- |
| `qkv_projection_weight` | E4M3FN，逻辑形状 `[1, 7168, 3P]`，FRACTAL_NZ 存储形状 `[1, 3P/32, 448, 16, 32]` |
| `qkv_projection_weight_scale` | 连续 ND E8M0 / uint8，形状 `[1, 112, 3P, 2]` |
| `qkv_scale_alg` | `0`（默认）或 `1`，与 `npu_dynamic_mx_quant(..., scale_alg=...)` 一致 |

C++ 入口为 `aclnnMegaRecurrentKdaMxGetWorkspaceSize` 和 `aclnnMegaRecurrentKdaMx`。该路径额外申请 `T × 3P × 2` 字节用户 workspace 用于保存 BF16 QKV 中间张量。权重加载、forward 调用及精度对照方法见[模型接入指南](model_integration.md)。
