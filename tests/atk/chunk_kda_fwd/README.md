# ChunkKdaFwd ATK 工程

本目录提供 `chunk_kda_fwd` 的 ATK 单算子工程。通用版本要求、case 范围、测试动作和
结果检查规则见 [`../README.md`](../README.md)。

## 输入限制

- `layout` 支持 `BSND/BNSD/TND/NTD`；`layout` 只描述输入，输出布局由接口固定约定。
- `BSND` 下 `q/k=[B,T,H_k,K]`，`v=[B,T,H_v,V]`，`g=[B,T,H_v,K]`，`beta=[B,T,H_v]`。
- `BNSD` 下 `q/k=[B,H_k,T,K]`，`v=[B,H_v,T,V]`，`g=[B,H_v,T,K]`，`beta=[B,H_v,T]`。
- `TND/NTD` 使用打包 token；`cu_seqlens` 从 `0` 开始、以总 token 数结束且单调不减。
- head 映射满足 `0 < H_k <= H_v <= 128` 且 `H_v % H_k == 0`。
- `q/k/v` 支持 `BFLOAT16/FLOAT16`；`g` 支持 `FLOAT/BFLOAT16`；`beta` 支持 `FLOAT/BFLOAT16`。
- `K/V` 只支持两档且必须同档：`K=V=64` 或 `K=V=128`；混合档（如 `K=64,V=128`）与其它
  取值（含 `V=256`）返回 `ACLNN_ERR_PARAM_INVALID`，负向用例覆盖同类拦截。
- `chunk_size` 支持 `32` 和 `64`；chunk32 仅用于 Ascend950 的 `ChunkKdaFwdFused` 融合路径，
  并要求 `K=V=128`、BF16 q/k/v、safe gate、核内 q/k L2 norm 和 beta sigmoid。其它取值
  （含 `128`）在参数校验阶段返回 `ACLNN_ERR_PARAM_INVALID`，负向用例覆盖该类拦截；
  rank-4 变长输入要求 `B=1`，逻辑序列数最多 `1024`；chunk32 的 varlen 支持
  `BSND/BNSD`（均 `B=1`）、`TND/NTD`。
- `use_gate_in_kernel=true` 时必须提供 `A_log`；`safe_gate=true` 时 `lower_bound` 取 `[-5,0)`。
- `initial_state` 如提供，末两维由 `state_v_first` 解释为 `[K,V]` 或 `[V,K]`。

## 精度拓扑

精度标准统一使用 `mixed_tolerance_bm`。显式 CPU 节点调用 executor 的 FP64 路径生成
唯一 golden，显式 NPU 节点只运行 DUT。CPU golden 输出转换为 FP32，NPU 输出保持算子
原始 dtype，由 ATK 按混合容差规则比较。

```text
ATK accuracy task
|-- CPU FP64 golden (output FP32)
`-- NPU DUT
```

## 运行

在仓库根目录准备好 ATK、CANN、OPP 和 Python 包环境后执行：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

只验证前 5 个 case：

```bash
CASE_START=0 CASE_END=5 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

性能用例包含同 shape 的 chunk64 ID 250 和 chunk32 ID 508。确定性回归会重复运行 MSS 用例并逐位比较全部可见输出。MSS 包含 chunk64 ID 250/298 及对应 chunk32 ID 508/509；其中 ID 298/509 覆盖 #440 的 63-token 单序列
尾块场景，通过 96 个 value heads 放大并行调度覆盖。chunk32 在 `disable_recompute=False` 时导出
BF16 `Aqk/Akk`，在 `disable_recompute=True` 时额外导出 `gk/qg_scaled/kg/v_new/h`；
`return_intermediate_states=True` 时额外导出 `h`，`w/u` 接口保留，当前不导出。补充用例覆盖 T=1、dense tail、GVA、空序列、initial_state 下 previous-state h、`state_v_first` 以及单独 h 导出。shape、varlen、dtype 和 final state 配置与来源用例一致：

```bash
DC_LOOP_NUMS=100 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=determinism
```

chunk32 负向回归已合并到父目录的 `negative_chunk32_guards.py`，覆盖零 head、head/lowerBound
上限、V2 参数守卫、q_hat 形状及 beta_eff 类型校验和 V1 对 chunk32 的拒绝：

```bash
python3 tests/atk/chunk_kda_fwd/negative_chunk32_guards.py
```

性能、确定性、mssanitizer 和用例生成均通过统一脚本的对应 `-scope` 执行。

### Chunk32 导出路径的内核仿真

CANN 9.2.0，Ascend 950 npusim，直接指定 block 数验证调度。下列 4 组均按独立 CPU 参考逐元素比较
`attn_out/final_state/Aqk/Akk/gk/qg_scaled/kg/v_new/h`；开启保存值时同时检查
`q_hat/k_hat/q_rstd/k_rstd/beta_eff`。抽测容差为 `rtol=0.02, atol=0.003`。

| 调度 | 输入 | H / HV | g / beta | 保存值 | 结果 |
| --- | --- | --- | --- | --- | --- |
| H2U1 | dense，T=65 | 2 / 2 | FP32 / FP32 | 开 | 通过 |
| H2U1 + H1U2 | NTD，序列长度 1、0、33 | 1 / 3 | BF16 / BF16 | 开 | 通过 |
| H2U1 | dense，B=2，T=17 | 1 / 2 | BF16 / FP32 | 开 | 通过 |
| H1U2 | dense，T=129 | 1 / 1 | FP32 / BF16 | 关 | 通过 |

以上仅覆盖 kernel，公开接口仍需通过实机 ATK 验收。
