# recurrent_gdn2 输入限制、标杆来源与用例

`recurrent_gdn2` 为 GDN-2 recurrent 前向（Ascend 950 / AIV）。`K = V = 128`，`HV` 为 `HK` 的整数倍（`G ∈ [1, 16]`）。
支持 BSND（4D）与 TND（3D，需 `cu_seqlens`）；`state_v_first` 两种状态布局；可选 `initial_state`（`None` 时 UB 内零初始化，0 B 额外显存）、`ssm_state_indices`（1D/2D）与 `num_accepted_tokens`。完整接口与限制见
[算子 API](../../../fla/ops/ascendc/gdn2/recurrent_gdn2/docs/api.md)。

[ATK executor](executor_recurrent_gdn2.py) 中的 `ref_recurrent_gdn2`（[reference_recurrent_gdn2.py](reference_recurrent_gdn2.py)）
提供独立 CPU 标杆。输入由固定 seed 生成；CPU 侧按 fp64/fp32 计算，NPU 侧经公开 Python 接口调用。

## 用例清单

| 清单 | 用例数 | 用途 |
| --- | ---: | --- |
| `atk_recurrent_gdn2.json` | 10 | 7 条正向精度（覆盖 mode 0/4/6/7、K-first/V-first、3-Bank 2D MTP、3D varlen 含空序列、`dt_bias` 双缓冲、`initial_state=None`）+ 3 条负向 DFX 拦截 |
| `atk_recurrent_gdn2_perf.json` | 1 | 性能模型用例 |
| `atk_recurrent_gdn2_mss.json` | 1 | 确定性 / mssanitizer |

用例的 `case_spec` 指定 B/T/H/HV/K/V、`state_dtype`、`g_dtype`、`bw_dtype`、`state_v_first`、开关组合、seed 与 SoC（`ascend950`）。

## TilingKey 覆盖

`KERNEL_MODE = (stateFp32 << 2) | (gFp32 << 1) | (bwFp32 << 0)`，共 8 档；`atk_recurrent_gdn2.json` 覆盖：
- `mode=0`：BF16 state / BF16 g,b,w
- `mode=4`：FP32 state 3-Bank / BF16 g,b,w
- `mode=6`：FP32 state 3-Bank / FP32 g / BF16 b,w（K-first & V-first，`dt_bias` 双缓冲）
- `mode=7`：FP32 state 3-Bank / FP32 g,b,w（3D varlen 含空序列、2D MTP 3-Bank、`initial_state=None` 零显存路径）
- 负向 DFX 用例：非法 `lower_bound`、缺失必传 `A_log`、`initial_state=None` 且 `inplace_final_state=True`。

## 执行

```bash
op=recurrent_gdn2
ATK_GM_INIT_MODE=on bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=determinism
```
