# A3 优化分支 GDN2 与 KDA 性能对比

## 测量范围与方法

- 代码：A3 优化分支工作树，`HEAD=826e48f3`；当前分支改动包含 A3 Prepare sequence-major 读优化。
- 设备与软件：A3，`ascend910_93`，NPU 0，`myenv`，CANN 9.0.0-beta.1。
- 工具：CANNBot Skills `ops/ops-profiling` 的 `msprof --quick`，指标为 `Task_Duration`。
- 配置：`model_cases.json` 中 27 个指定模型 case，BF16、K=V=128、chunk_size=64；warmup=3、repeats=1、seed=0。Dense 使用 BSND，packed 变长使用 TND；不返回 final state。
- 执行结果：26/27 case 完成。按避免设备 OOM 的要求，跳过最大压力 case `sow_08`（`[16,16384,32,128]`）。没有为其填造或外推数据。
- KDA 是同形状的性能参照，不是数学等价对照：KDA 的标量 beta 与 GDN2 的向量 `b_gate/w_gate` 语义不同。此结果不构成正确性或精度证据。

## 汇总

加速比定义为 `KDA Task_Duration / GDN2 Task_Duration`，大于 1 表示 GDN2 更快。

| 范围 | 有效数 | GDN2 更快 | KDA 更快 | 几何平均加速比 | 延迟总和比 KDA/GDN2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部有效 case | 26 | 15 | 11 | 1.355× | 1.303× |
| Dense（sow_08 除外） | 19 | 14 | 5 | 1.441× | 1.417× |
| 变长 sow_21–sow_26 | 6 | 0 | 6 | 0.826× | — |
| 变长 sow_21–sow_27 | 7 | 1 | 6 | 1.144× | 0.953× |

全量加速比中位数为 1.249×。算术平均 1.636×受到 `sow_27` 的 8.101×大幅影响，代表性不如几何平均。变长汇总也被 `sow_27` 拉高：sow_21–sow_26 六个 case 均慢于 KDA，不能用变长全组 1.144×几何平均掩盖这一点。

## 按执行路径拆分

路径按当前 host 代码和 case 元数据推导，未由本轮 quick profile 单独采集路径标记。默认 BF16/D128 配置下，GDN2 `work>=4096` 选 Prepare→FwdH→Finalize，否则选融合；dense 的 work=`B*ceil(S/64)*HV`，packed 变长的 work=`total_chunks*HV`。

| GDN2 路径 | case 数 | GDN2 更快 | KDA 更快 | 几何平均 KDA/GDN2 |
| --- | ---: | ---: | ---: | ---: |
| 融合（sow_13/18/19/20/27） | 5 | 5 | 0 | 1.905× |
| 三算子 | 21 | 10 | 11 | 1.249× |

KDA 侧测的是普通 `npu_chunk_kda_fwd`。在 A3，KDA host 的多阶段拆分条件仅针对 Ascend950，因而这 26 个 KDA case 都是单 fused kernel。由此本轮实际是在比较“GDN2 融合或三算子”对“KDA 单融合 kernel”，不是同 launch 路径的控制实验。尤其变长 `sow_21`–`sow_26` 都触发 GDN2 三算子且都慢于 KDA；`sow_27` 的 work=2656，走 GDN2 融合并快于 KDA 8.101×。这与“路径选择会影响回退分布”相符，但不能据此单独断定阈值就是根因：不同 case 的 shape、任务数量及门数学也同时变化。

本次优化分支提交本身**没有改 4096 选路阈值**。它把 `sequenceMajorPrepare` 的适用 SoC 从 A5 扩到 A3；在组合路径、连续 sequence-major 输入且门为 FP32 时，GDN2 可直接 reshape 输入供 Prepare 读取，避开先转换到 head-major 的路径。该改动可能带来收益，但本轮没有与旧分支同卡同输入对照，无法量化它的独立贡献。

## 逐例数据

单位为微秒；形状遵循 `model_cases.json`。`sow_08` 作为跳过项保留在表中，便于核对 27-case 范围。

| Case | 模式 | Shape | GDN2 work | GDN2 路径* | KDA 路径* | KDA (μs) | GDN2 (μs) | KDA/GDN2 | 结果 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| sow_01 | Dense / BSND | `[64, 1024, 8, 128]` | 8192 | 三算子（3 launches） | 融合（1 kernel） | 21512.37 | 10705.31 | 2.010× | GDN2 更快 |
| sow_02 | Dense / BSND | `[32, 2048, 16, 128]` | 16384 | 三算子（3 launches） | 融合（1 kernel） | 42893.94 | 21432.77 | 2.001× | GDN2 更快 |
| sow_03 | Dense / BSND | `[16, 4096, 32, 128]` | 32768 | 三算子（3 launches） | 融合（1 kernel） | 85543.71 | 42498.89 | 2.013× | GDN2 更快 |
| sow_04 | Dense / BSND | `[8, 8192, 32, 128]` | 32768 | 三算子（3 launches） | 融合（1 kernel） | 34939.72 | 44166.58 | 0.791× | GDN2 更慢 |
| sow_05 | Dense / BSND | `[128, 1024, 4, 128]` | 8192 | 三算子（3 launches） | 融合（1 kernel） | 21404.49 | 10691.79 | 2.002× | GDN2 更快 |
| sow_06 | Dense / BSND | `[64, 4096, 8, 128]` | 32768 | 三算子（3 launches） | 融合（1 kernel） | 85548.35 | 42717.15 | 2.003× | GDN2 更快 |
| sow_07 | Dense / BSND | `[32, 8192, 16, 128]` | 65536 | 三算子（3 launches） | 融合（1 kernel） | 170440.24 | 85111.36 | 2.003× | GDN2 更快 |
| sow_08 | Dense / BSND | `[16, 16384, 32, 128]` | 131072 | 三算子（3 launches） | 融合（1 kernel） | — | — | — | 跳过，避免 OOM |
| sow_09 | Dense / BSND | `[64, 2048, 8, 128]` | 16384 | 三算子（3 launches） | 融合（1 kernel） | 42716.93 | 21399.81 | 1.996× | GDN2 更快 |
| sow_10 | Dense / BSND | `[32, 4096, 16, 128]` | 32768 | 三算子（3 launches） | 融合（1 kernel） | 85343.22 | 42563.07 | 2.005× | GDN2 更快 |
| sow_11 | Dense / BSND | `[16, 8192, 32, 128]` | 65536 | 三算子（3 launches） | 融合（1 kernel） | 66746.29 | 85043.80 | 0.785× | GDN2 更慢 |
| sow_12 | Dense / BSND | `[8, 16384, 32, 128]` | 65536 | 三算子（3 launches） | 融合（1 kernel） | 69800.55 | 88250.32 | 0.791× | GDN2 更慢 |
| sow_13 | Dense / BSND | `[1, 1024, 4, 128]` | 64 | 融合（1 kernel） | 融合（1 kernel） | 364.07 | 329.44 | 1.105× | GDN2 更快 |
| sow_14 | Dense / BSND | `[48, 2048, 8, 128]` | 12288 | 三算子（3 launches） | 融合（1 kernel） | 32030.80 | 15900.78 | 2.014× | GDN2 更快 |
| sow_15 | Dense / BSND | `[24, 4096, 16, 128]` | 24576 | 三算子（3 launches） | 融合（1 kernel） | 64136.46 | 31553.39 | 2.033× | GDN2 更快 |
| sow_16 | Dense / BSND | `[12, 8192, 32, 128]` | 49152 | 三算子（3 launches） | 融合（1 kernel） | 49022.70 | 63083.22 | 0.777× | GDN2 更慢 |
| sow_17 | Dense / BSND | `[1, 32768, 32, 128]` | 16384 | 三算子（3 launches） | 融合（1 kernel） | 21331.30 | 25770.41 | 0.828× | GDN2 更慢 |
| sow_18 | Dense / BSND | `[8, 4096, 2, 128]` | 1024 | 融合（1 kernel） | 融合（1 kernel） | 2797.08 | 2577.41 | 1.085× | GDN2 更快 |
| sow_19 | Dense / BSND | `[1, 5000, 8, 128]` | 632 | 融合（1 kernel） | 融合（1 kernel） | 2011.00 | 1443.23 | 1.393× | GDN2 更快 |
| sow_20 | Dense / BSND | `[21, 195, 32, 128]` | 2688 | 融合（1 kernel） | 融合（1 kernel） | 7001.72 | 3782.07 | 1.851× | GDN2 更快 |
| sow_21 | Varlen / TND | `[33792, 16, 128]` | 8448 | 三算子（3 launches） | 融合（1 kernel） | 10440.71 | 12702.29 | 0.822× | GDN2 更慢 |
| sow_22 | Varlen / TND | `[133120, 8, 128]` | 16640 | 三算子（3 launches） | 融合（1 kernel） | 21877.82 | 25156.06 | 0.870× | GDN2 更慢 |
| sow_23 | Varlen / TND | `[69632, 32, 128]` | 34816 | 三算子（3 launches） | 融合（1 kernel） | 42446.33 | 52153.22 | 0.814× | GDN2 更慢 |
| sow_24 | Varlen / TND | `[73728, 32, 128]` | 36864 | 三算子（3 launches） | 融合（1 kernel） | 44597.41 | 55117.86 | 0.809× | GDN2 更慢 |
| sow_25 | Varlen / TND | `[18284, 32, 128]` | 9184 | 三算子（3 launches） | 融合（1 kernel） | 12574.47 | 15036.68 | 0.836× | GDN2 更慢 |
| sow_26 | Varlen / TND | `[65536, 32, 128]` | 43840 | 三算子（3 launches） | 融合（1 kernel） | 36947.84 | 45858.59 | 0.806× | GDN2 更慢 |
| sow_27 | Varlen / TND | `[4096, 32, 128]` | 2656 | 融合（1 kernel） | 融合（1 kernel） | 31236.10 | 3855.72 | 8.101× | GDN2 更快 |

* 路径依据 A3 优化分支 Host 选路条件和 case 元数据推导；本轮 `msprof --quick` 未采集 path label。默认 BF16/D128 时 GDN2 work≥4096 走 Prepare→FwdH→Finalize，否则走融合。KDA 在 A3 的 `splitStages` 条件限定 Ascend950，因此本表 KDA 全为 fused。`sow_08` 性能未测，但在 2026-12-03 的 A3 精度运行中已完成正确性检查。
## 结论与限制

这次 A3 优化分支的快速数据呈现明显分化：多数已测 dense case 中 GDN2 较快；长序列/高头数 dense case 有回退；变长 `sow_21`–`sow_26` 全部回退，`sow_27` 则是显著快于 KDA 的离群点。路径分组显示 GDN2 融合 case 5/5 较快、三算子 case 10/21 较快，但由于 KDA 在 A3 全部走融合，且本轮没有逐路径强制对照，这只是相关性证据。下一步应优先复核变长选路与 `sow_27` 的路径差异，并用重复采样和 profiler 明细确认稳定性；本轮 repeats=1，只适合快速筛查，不能作为正式性能验收结论。

未测 `sow_08`，因此这里不是完整 27/27 性能结果。本性能轮次本身不含正确性、CT L1、混合容差或 H200 对比；独立的 A3 27 case CT L1 正确性结果见 [2026-12-03 汇总](A3OPT_27_CASES_PRECISION_AND_PRIOR_PERF_20261203.md)。

## 原始证据

本地 CANNBot 运行目录位于被 `.gitignore` 忽略的 `runs/` 下：

- `runs/cannbot_gdn2_kda_26of27_a3opt_device0_20261125/performance.json`：26 条逐 case 原始计时及总计数。
- `runs/cannbot_gdn2_kda_26of27_a3opt_device0_20261125/performance.log`：原始控制台汇总。
- `runs/cannbot_gdn2_kda_26of27_a3opt_device0_20261125/case_map.json`：27 个 case 的 ID、shape、dtype、chunk 和序列元数据。
- `runs/cannbot_gdn2_kda_26of27_a3opt_device0_20261125/model.py` 与 `model_new_ascendc.py`：KDA/GDN2 对比适配器。

CANNBot 自动生成的 `perf_report.md` 将 case 总数显示为 27；逐例表实际只有 26 条，机器报告的 `n_cases_valid` 也是 26。本文以 `performance.json` 中的 26 条 `per_case` 数据为准，并显式标注未测的 `sow_08`。
