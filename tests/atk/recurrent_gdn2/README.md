# recurrent_gdn2 输入限制、标杆来源与用例

`recurrent_gdn2` 为 GDN-2 recurrent 前向（Ascend 950 / AIV）。K=V=128，HV 为 HK 的整数倍（G in [1,16]）。
支持 BSND（4D）与 TND（3D，需 `cu_seqlens`）；`state_v_first` 两种状态布局；可选 `ssm_state_indices`
（1D/2D）与 `num_accepted_tokens`。完整接口与限制见
[算子 API](../../../fla/ops/ascendc/gdn2/recurrent_gdn2/docs/api.md)。

[ATK executor](executor_recurrent_gdn2.py) 中的 `ref_recurrent_gdn2`（[reference_recurrent_gdn2.py](reference_recurrent_gdn2.py)）
提供独立 CPU 标杆。输入由固定 seed 生成；CPU 侧按 fp64/fp32 计算，NPU 侧经公开 Python 接口调用。

## 用例清单

| 清单 | 用例数 | 用途 |
| --- | ---: | --- |
| `atk_recurrent_gdn2.json` | 3 | 精度（GQA、K-first/V-first、GVA） |
| `atk_recurrent_gdn2_perf.json` | 1 | 性能模型用例 |
| `atk_recurrent_gdn2_mss.json` | 1 | 确定性 / mssanitizer |

用例的 `case_spec` 指定 B/T/H/HV/K/V、`state_v_first`、seed 与 SoC（`ascend950`）。

## TilingKey 覆盖

KERNEL_MODE = (state Fp32 << 2) | (g Fp32 << 1) | (b/w Fp32 << 0)，共 8 档；当前用例覆盖
bf16 state / bf16 g,b,w（mode 0）。

## 执行

```bash
op=recurrent_gdn2
ATK_GM_INIT_MODE=on bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=performance
bash tests/atk/run_test_cpu.sh -op="$op" -soc=ascend950 -npu_device_id=0 -scope=determinism
```
