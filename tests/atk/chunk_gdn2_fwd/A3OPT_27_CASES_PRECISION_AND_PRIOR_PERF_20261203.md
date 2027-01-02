# A3 优化分支：27 个模型 case 精度结果与此前性能路径对照

## 本轮精度验证

- 分支/提交：`gdn2-forward-a3-opt` / `826e48f3bd2a8c09df5e6f98a94926a13263d9f0`。
- 平台：A3 (`Ascend910_9382` / `ascend910_93`)，CANN 9.0.0-beta.1，torch/torch_npu 2.7.1/2.7.1.post6。
- 固定 FLA 参考：`b0de6fc886300ef99b019591cd67abca3f77527b`；CT 0.6.1 L1，独立 CPU FP64 标杆与固定 FLA 双标杆。
- 输入：27 个留存 `model_cases.json` case；q/k/v BF16，门控 FP32，K=V=128，chunk_size=64；dense 用 BSND，变长 packed 用 TND；raw-g safe gate lower_bound=-5，state_v_first=True，无 initial_state。
- 结果：**27/27 case 通过，54/54 输出检查通过**（每例 `attn_out` 与 `final_state` 均通过 CT L1）；失败 0，无 NaN/Inf。
- 本次为开发正确性/精度证据，不是正式 ATK 验收，也不是性能测试。

CT 汇总最差 ratio 低于 CT 0.6.1 L1 阈值：`attn_out` max_re=1.000（sow_19）、mean_re=0.6247（sow_18）、rmse=0.003961（sow_18）、small_err=0.5981（sow_20）；`final_state` max_re=1.3068（sow_16）、mean_re=0.8904（sow_20）、rmse=0.3228（sow_19）、small_err=1.0008（sow_13）。

## 每例路径与此前性能结果

性能数据来自此前 A3 优化分支 `msprof --quick` 轮次（NPU 0，warmup=3、repeats=1）；加速比定义为 `KDA / GDN2`，大于 1 表示 GDN2 更快。每例路径按当时 Host 选路条件和 case 元数据推导，**不是 profiler 直接采集的路径标签**。默认 BF16/D128 时 GDN2 `work=B*ceil(S/64)*HV`（packed 则 `total_chunks*HV`）达到 4096 走 Prepare→FwdH→Finalize，否则走融合；A3 上 KDA 的多阶段拆分条件限定 Ascend950，因此表中 KDA 都是 fused。

| Case | Shape / layout | GDN2 work | GDN2 路径（推导） | KDA 路径（推导） | KDA (μs) | GDN2 (μs) | KDA/GDN2 | 性能状态 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| sow_01 | `[64, 1024, 8, 128]` / BSND | 8192 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 21512.37 | 10705.31 | 2.010× | 已测 |
| sow_02 | `[32, 2048, 16, 128]` / BSND | 16384 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 42893.94 | 21432.77 | 2.001× | 已测 |
| sow_03 | `[16, 4096, 32, 128]` / BSND | 32768 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 85543.71 | 42498.89 | 2.013× | 已测 |
| sow_04 | `[8, 8192, 32, 128]` / BSND | 32768 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 34939.72 | 44166.58 | 0.791× | 已测 |
| sow_05 | `[128, 1024, 4, 128]` / BSND | 8192 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 21404.49 | 10691.79 | 2.002× | 已测 |
| sow_06 | `[64, 4096, 8, 128]` / BSND | 32768 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 85548.35 | 42717.15 | 2.003× | 已测 |
| sow_07 | `[32, 8192, 16, 128]` / BSND | 65536 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 170440.24 | 85111.36 | 2.003× | 已测 |
| sow_08 | `[16, 16384, 32, 128]` / BSND | 131072 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | — | — | — | 未测；当时因避免 OOM 跳过 |
| sow_09 | `[64, 2048, 8, 128]` / BSND | 16384 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 42716.93 | 21399.81 | 1.996× | 已测 |
| sow_10 | `[32, 4096, 16, 128]` / BSND | 32768 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 85343.22 | 42563.07 | 2.005× | 已测 |
| sow_11 | `[16, 8192, 32, 128]` / BSND | 65536 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 66746.29 | 85043.80 | 0.785× | 已测 |
| sow_12 | `[8, 16384, 32, 128]` / BSND | 65536 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 69800.55 | 88250.32 | 0.791× | 已测 |
| sow_13 | `[1, 1024, 4, 128]` / BSND | 64 | 融合（单 kernel） | 融合（单 kernel） | 364.07 | 329.44 | 1.105× | 已测 |
| sow_14 | `[48, 2048, 8, 128]` / BSND | 12288 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 32030.80 | 15900.78 | 2.014× | 已测 |
| sow_15 | `[24, 4096, 16, 128]` / BSND | 24576 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 64136.46 | 31553.39 | 2.033× | 已测 |
| sow_16 | `[12, 8192, 32, 128]` / BSND | 49152 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 49022.70 | 63083.22 | 0.777× | 已测 |
| sow_17 | `[1, 32768, 32, 128]` / BSND | 16384 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 21331.30 | 25770.41 | 0.828× | 已测 |
| sow_18 | `[8, 4096, 2, 128]` / BSND | 1024 | 融合（单 kernel） | 融合（单 kernel） | 2797.08 | 2577.41 | 1.085× | 已测 |
| sow_19 | `[1, 5000, 8, 128]` / BSND | 632 | 融合（单 kernel） | 融合（单 kernel） | 2011.00 | 1443.23 | 1.393× | 已测 |
| sow_20 | `[21, 195, 32, 128]` / BSND | 2688 | 融合（单 kernel） | 融合（单 kernel） | 7001.72 | 3782.07 | 1.851× | 已测 |
| sow_21 | `[33792, 16, 128]` / TND | 8448 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 10440.71 | 12702.29 | 0.822× | 已测 |
| sow_22 | `[133120, 8, 128]` / TND | 16640 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 21877.82 | 25156.06 | 0.870× | 已测 |
| sow_23 | `[69632, 32, 128]` / TND | 34816 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 42446.33 | 52153.22 | 0.814× | 已测 |
| sow_24 | `[73728, 32, 128]` / TND | 36864 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 44597.41 | 55117.86 | 0.809× | 已测 |
| sow_25 | `[18284, 32, 128]` / TND | 9184 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 12574.47 | 15036.68 | 0.836× | 已测 |
| sow_26 | `[65536, 32, 128]` / TND | 43840 | Prepare→FwdH→Finalize（三算子） | 融合（单 kernel） | 36947.84 | 45858.59 | 0.806× | 已测 |
| sow_27 | `[4096, 32, 128]` / TND | 2656 | 融合（单 kernel） | 融合（单 kernel） | 31236.10 | 3855.72 | 8.101× | 已测 |

`sow_08` 的性能轮次未执行，因此速度和加速比留空；它在本次 2026-12-03 精度运行中已通过。其余 26 例的性能数字及路径汇总见 [此前性能报告](PERF_A3_OPT_VS_KDA_20261125.md)。两类结果来自不同运行轮次，不能把本轮多卡精度执行的诊断耗时当性能数据。

## 证据和复现信息

- 紧凑、可留存的逐例证据（case manifest、执行报告、两份 CT JSON 和摘要）：`runs/model_cases_a3opt_826e48f3_precision_20261203/`。
- 精度汇总：`runs/model_cases_a3opt_826e48f3_precision_20261203/precision_summary.json`；逐例执行汇总：`runs/model_cases_a3opt_826e48f3_precision_20261203/runner_summary.json`。
- 源码构建产物 SHA256：`615dc9f35564e6dc6c58f280707b5c29306427519be53574b4056ab04181d135`；安装后的 `libcust_opapi.so` SHA256：`ace38649159b6896d21744064bc09eeed72a2592ed4a607ed429ea4ea252c84a`；A3 Prepare kernel SHA256：`3a36043d5dfeb7031608c99cabb57013554ae2273ca07a72a3d888ab06542dda`。
- 本轮使用逻辑设备 ID：`2, 3, 6, 7, 8, 9, 10, 11, 12, 13`。
- `sow_08` workspace 查询值：`23,720,351,232` bytes。
- 原始 `.pt` 张量输出和 Triton cache 当前位于 `/tmp/gdn2_a3opt_826e48f3_precision_20261203/`，属于临时存储；后续如需逐元素重新分析，应重新运行。紧凑逐例 JSON 证据已放入仓库 `runs/` 留存目录。

安装脚本最终更新 wheel `RECORD` 时因环境中存在两个 `flash_linear_attention_npu*.dist-info` 目录返回错误；但安装后的 opapi 与目标 kernel SHA256 均和本次构建产物一致，且 27 例已实际运行通过。
