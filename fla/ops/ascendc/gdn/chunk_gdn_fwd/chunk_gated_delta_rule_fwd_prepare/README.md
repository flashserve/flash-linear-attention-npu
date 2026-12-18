# ChunkGatedDeltaRuleFwdPrepare 算子说明

`ChunkGatedDeltaRuleFwdPrepare` 是分块门控 delta 规则（Chunk Gated Delta Rule）前向准备阶段的融合算子。它把 L2Norm(q/k)、chunk-local gate cumsum、beta sigmoid、KKT + 严格下三角求解 `A=(I+L)^{-1}`、以及 RecomputeWU 收进一个 AIC/AIV 混合 kernel。

---

## 算子功能

对每个 `(batch, value-head, chunk)` 计算：

- **q_hat / k_hat / q_rstd / k_rstd**：可选的核内 L2Norm 输出（`use_qk_l2norm_in_kernel=True`）
- **g_cumsum**：chunk 内前缀和后的门控（`use_exp2=True` 时再乘 `RCP_LN2`，后续用 `exp2`）
- **beta_eff**：可选 sigmoid（`allow_neg_eigval=True` 时为 `2 * sigmoid`）
- **A**：`(I+L)^{-1}`，`L` 为带 gate 的严格下三角
- **w / u**：`w = A @ (k̂ * β * exp*(g'))`，`u = A @ (v * β)`

`use_gate_in_kernel=True` 时，核内先做 fused gate：

```text
g_tok[t] = -exp(A_log[hv]) * softplus(g[t] + dt_bias[hv])
```

再对 `g_tok` 做 chunk-local cumsum。此时 `g` 必须是 raw dt logits，且必须提供 `a_log`（`dt_bias` 可省略，视为 0）。

---

## 支持范围

Ascend A2/A3、A5 和 A6。公开入口使用 BNSD，支持定长和 `B=1` 的打包变长。Q、K、V 使用 BF16。门控和 beta 支持 BF16、FP32 的注册组合。

## 输入

| 参数 | Shape | dtype |
| --- | --- | --- |
| `q`, `k` | `[B, HK, T, K]` | BF16 |
| `v` | `[B, HV, T, V]` | BF16 |
| `g`, `beta` | `[B, HV, T]` | FP32 或 BF16 |
| `a_log`, `dt_bias` | `[HV]` | FP32 或 BF16 |
| `cu_seqlens`, `chunk_indices` | `[序列数 + 1]`、`[2 × chunk 数]`（ACLNN） | INT64 |

## 已知限制

- `chunk_size=64`，`Kdim=128`，`Vdim` 为 128 或 256。
- V 头数必须为 K 头数的整数倍，比例在 1 到 16 之间。
- 变长累计长度与 chunk 索引需成对提供。L2Norm 的四个输出描述符需同时提供或同时省略。
- ACLNN 要求 `aOut` 描述符有效，即使调用关闭 A 的写回。

参数、布局、返回码和可选输出见 [接口文档](docs/api.md)。计算流水见 [设计文档](docs/design.md)，设备验证见 [ATK 测试](../../../../../../tests/atk/chunk_gated_delta_rule_fwd_prepare/README.md)。

## Torch 测试调用示例

### 固定长度（显式启用 L2Norm、sigmoid 和 exp2）

```python
import torch
from fla_npu.ops import ascendc as ascendc_ops

def test_chunk_gated_delta_rule_fwd_prepare_fix():
    B, HK, HV, T, K, V = 1, 4, 8, 256, 128, 128
    q = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    k = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    v = torch.randn(B, HV, T, V, dtype=torch.bfloat16).npu()
    g = torch.log(torch.rand(B, HV, T).clamp_min(1e-4)).npu()
    beta = torch.randn(B, HV, T, dtype=torch.float32).npu()

    q_hat, k_hat, q_rstd, k_rstd, beta_out, g_cumsum, w, u, A = (
        ascendc_ops.chunk_gated_delta_rule_fwd_prepare(
            q, k, v, g, beta,
            chunk_size=64,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=True,
            use_exp2=True,
        )
    )
    assert w.shape == (B, HV, T, K)
    assert A.shape == (B, HV, T, 64)
    print("Fix-length Execution Successful!")

if __name__ == "__main__":
    test_chunk_gated_delta_rule_fwd_prepare_fix()
```

### fused gate + `use_exp2=False`

```python
import torch
from fla_npu.ops import ascendc as ascendc_ops

def test_prepare_fused_gate_natural_exp():
    B, HK, HV, T, K, V = 1, 4, 8, 192, 128, 128
    q = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    k = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    v = torch.randn(B, HV, T, V, dtype=torch.bfloat16).npu()
    g = torch.randn(B, HV, T, dtype=torch.float32).npu()          # raw dt logits
    beta = torch.randn(B, HV, T, dtype=torch.float32).npu()
    a_log = (torch.randn(HV) * 0.1).npu()
    dt_bias = (torch.randn(HV) * 0.1).npu()

    q_hat, k_hat, q_rstd, k_rstd, beta_out, g_cumsum, w, u, A = (
        ascendc_ops.chunk_gated_delta_rule_fwd_prepare(
            q, k, v, g, beta,
            chunk_size=64,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            use_exp2=False,
            a_log=a_log,
            dt_bias=dt_bias,
        )
    )
    print("g_cumsum", tuple(g_cumsum.shape), "w", tuple(w.shape))

if __name__ == "__main__":
    test_prepare_fused_gate_natural_exp()
```

### 变长模式

```python
import torch
from fla_npu.ops import ascendc as ascendc_ops

def test_prepare_varlen():
    seqlens = (96, 64)
    B, HK, HV, T, K, V = 1, 4, 8, sum(seqlens), 128, 128
    cu = torch.zeros(len(seqlens) + 1, dtype=torch.int64)
    cu[1:] = torch.tensor(seqlens, dtype=torch.int64).cumsum(0)
    q = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    k = torch.randn(B, HK, T, K, dtype=torch.bfloat16).npu()
    v = torch.randn(B, HV, T, V, dtype=torch.bfloat16).npu()
    g = torch.log(torch.rand(B, HV, T).clamp_min(1e-4)).npu()
    beta = torch.randn(B, HV, T, dtype=torch.float32).npu()

    outs = ascendc_ops.chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta,
        chunk_size=64,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=True,
        use_exp2=True,
        cu_seqlens=cu.npu(),
    )
    print("varlen w", tuple(outs[6].shape))

if __name__ == "__main__":
    test_prepare_varlen()
```

---

## 目录结构

```text
chunk_gated_delta_rule_fwd_prepare/
├── README.md
├── op_host/
│   ├── op_api/
│   │   ├── aclnn_chunk_gated_delta_rule_fwd_prepare.cpp
│   │   ├── aclnn_chunk_gated_delta_rule_fwd_prepare.h
│   │   ├── chunk_gated_delta_rule_fwd_prepare.cpp
│   │   └── chunk_gated_delta_rule_fwd_prepare.h
│   ├── chunk_gated_delta_rule_fwd_prepare_tiling.cpp
│   ├── chunk_gated_delta_rule_fwd_prepare_tiling.h
│   ├── chunk_gated_delta_rule_fwd_prepare_def.cpp
│   ├── chunk_gated_delta_rule_fwd_prepare_infershape.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── chunk_gated_delta_rule_fwd_prepare.cpp
│   └── arch35/
│       ├── chunk_gated_delta_rule_fwd_prepare.h
│       ├── chunk_gated_delta_rule_fwd_prepare_common.h
│       ├── chunk_gated_delta_rule_fwd_prepare_vf.h
│       ├── chunk_gated_delta_rule_fwd_prepare_matmul.h
│       └── chunk_gated_delta_rule_fwd_prepare_datacopy.h
└── test/
    ├── test_chunk_gated_delta_rule_fwd_prepare.py
    ├── test_chunk_gated_delta_rule_fwd_prepare_pipe_acc.py
    ├── test_chunk_gated_delta_rule_fwd_prepare_perf.py
    ├── test_chunk_gated_delta_rule_fwd_prepare_l2norm_false.py
    └── cpu_golden.py
```

Python 入口：`fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd_prepare`。

编译（算子 IR 名，不是旧名 `chunk_gdn_fwd_prepare`）：

```bash
bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu \
  --ops=chunk_gated_delta_rule_fwd_prepare -j8
```
