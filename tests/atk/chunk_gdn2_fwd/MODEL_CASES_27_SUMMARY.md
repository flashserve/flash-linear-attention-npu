# GDN2 在 A3 上的 27 个模型用例：精度与性能

在指定的 `sow_01` 至 `sow_27` 中，**22 例通过 CT L1 精度检查，4 例因 FLA 参考结果含 NaN 无法判定，1 例因 GDN2 显存不足未完成执行。有效双标杆下确认的 GDN2 精度不达标用例为 0 例。** 这五例的精度结论仍待补齐。数据来自 2026-11-19 的 A3 实测记录。

## 精度对比

精度测试采用 BF16 Q/K/V、FP32 门控、K=V=128、chunk size 64，按用例使用 BSND 或 TND，开启 raw-g safe gate（`lower_bound=-5`）。CT 0.6.1 L1 用独立 CPU FP64 计算结果和固定版 FLA 作为双标杆，要求 `attn_out` 和 `final_state` 均通过。通过的 22 例是 `sow_01–06`、`sow_09–12`、`sow_14–18`、`sow_21–27`。[27 例原始汇总](runs/model_cases_a3_correctness_full_20261119/summary.json)

| 用例 | GDN2 是否产出两项输出 | FLA 的 NaN 数（注意力输出 / 最终状态） | 精度状态 |
| --- | --- | ---: | --- |
| sow_07 | 是，均为有限值 | 983,296 / 16,384 | FLA 参考无效，无法判定 |
| sow_08 | 否，申请 workspace 时 OOM | — | 缺少 GDN2 输出，未做精度比较 |
| sow_13 | 是，均为有限值 | 163,840 / 32,768 | FLA 参考无效，无法判定 |
| sow_19 | 是，均为有限值 | 4,307,968 / 114,688 | FLA 参考无效，无法判定 |
| sow_20 | 是，均为有限值 | 199,680 / 131,072 | FLA 参考无效，无法判定 |

四个 FLA 异常用例已经运行了 GDN2、CPU 参考和 CT。两项输出的 NaN 均出现在 FLA 一侧，触发了 CT 的 `inf_nan` 检查。GDN2 与 CPU 参考的输出均无 NaN/Inf。单独与 CPU 对照，`attn_out` 的相对 L2 误差为 **0.2857%–0.2885%**，`final_state` 为 **0.1669%–0.1833%**，与已通过的 `sow_01`、`sow_25` 处于同一量级。四例需取得有效 FLA 参考后重新做双标杆判断。[四例误差及证据](MODEL_CASES_ANALYSIS_20261119.md#四例-dut-与-cpu-golden-是否接近)

`sow_08` 执行时 GDN2 请求 **40.09 GiB** workspace，设备当时剩余 **39.08 GiB**，因此没有生成待比较的输出。相同 shape 的独立执行对照中，KDA 申请 **18.10 GiB** workspace 并成功运行。该例需先解决 GDN2 的显存分配，再执行精度检查。[显存查询与执行记录](MODEL_CASES_ANALYSIS_20261119.md)

## 性能对比

原 27 例性能适配器把 GDN2 的 `g/b_gate/w_gate` 生成为 BF16，接口要求 FP32。这一轮的统计已作废。修正后留存的有效单例快测为 `sow_27`，配置为 TND、4096 token、32 heads、D128、43 条序列，使用 A3 的 `msprof` 设备任务计时，预热 3 次、测量 5 次，计时时关闭最终状态输出。[性能测试记录](RUNS.md#sow_27-修正-dtype-后的单例复测)

| 用例 | KDA | GDN2 | KDA 耗时 / GDN2 耗时 |
| --- | ---: | ---: | ---: |
| sow_27 | 36.83 ms | 3.89 ms | 9.46× |

`sow_27` 还按修正后的性能输入生成配置复核了精度，注意力输出与最终状态均通过 CT L1。9.46× 的原因尚未确认，完整 27 例的有效性能对比仍待重测。[sow_27 原始计时](runs/cannbot_gdn2_kda_quick_20261119_sow27_fp32_gates/performance.json) · [sow_27 精度复核](runs/cannbot_gdn2_kda_quick_20261119_sow27_fp32_gates/sow_27_analysis.md)
