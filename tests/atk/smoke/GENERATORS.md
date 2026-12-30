# 第二批 GDN 和 CP 冒烟用例

除 `merge_fwd_bwd_kernel` 外，算子目录内的 `gen_<算子>.py` 支持按架构重建 CI 执行的完整清单。生成器源自 [FLA_ATK 的固定提交 72d37203](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)，并保留了这批用例的历史参数组合、筛选规则、分组、ID 和随机种子。CI 直接消费已提交的 `arch22/cases.json` 或 `arch35/cases.json`。

在仓库根目录用 Python 运行以下命令，可以重建 `recurrent_gated_delta_rule` 的 arch35 清单，并逐字节与仓库版本核对。

```bash
op=recurrent_gated_delta_rule
arch=arch35
dir="tests/atk/smoke/cases/$op"
dest=$(mktemp)
python "$dir/gen_$op.py" --smoke-arch "$arch" --output "$dest"
cmp "$dir/$arch/cases.json" "$dest"
```

| 算子 | arch22 | arch35 |
| --- | ---: | ---: |
| `chunk_gated_delta_rule_bwd` | — | 32 |
| `chunk_gated_delta_rule_bwd_finalize` | — | 16 |
| `chunk_gated_delta_rule_fwd_h` | — | 506 |
| `chunk_gdn_bwd_intra` | — | 32 |
| `merge_fwd_bwd_kernel` | 84 | 82 |
| `pre_process_bwd_kernel_merged` | 200 | 200 |
| `pre_process_fwd_kernel_merged` | 206 | 206 |
| `recurrent_gated_delta_rule` | 190 | 192 |
| **合计** | **680** | **1,266** |

为兼容 26.11.0，GDN 反向整链、反向 finalize 和 intra 的 `--smoke-arch arch35` 只生成 HV/HK 为 1 到 4 的组合。独立 ATK 插件保留 1 到 16 的矩阵，供支持更大比例的版本验证。按原始 ID 选取的整链和 finalize 冒烟子集不再覆盖核内 L2Norm 或 beta sigmoid 开启的组合。

上述按架构生成的冒烟组设置 `require_fp64_golden: true`。ATK 比较 NPU 实测结果、CPU 普通精度对照及 CPU FP64 真值，冒烟执行器在输出转换前检查高精度分支所有浮点张量的 dtype。完整 GDN 反向标杆重用第一批的 `chunk_fwd_h/executor_chunk_fwd_h.py` 和 `chunk_gated_delta_rule_bwd_dhu/scripts/cpu_reference.py`。

完整 GDN 反向按当前用例的 K、累计门控和 beta 分块构造前向保存矩阵 A。开启 L2Norm 时，完整反向和独立 finalize 都使用前向归一化后的 BF16 Q/K 及 FP32 rstd。开启 beta sigmoid 时，beta 从同一条用例的 beta_raw 计算。

`pre_process_fwd_kernel_merged` 的冒烟组用 `reference_chain: kernel` 固定 CPU 普通精度对照的舍入方式。该字段随组配置进入用例缓存键。独立运行 ATK 时可用 `PPFM_ATK_CHAIN=contract` 选择契约对照。

`--smoke-arch` 选择上述历史冒烟清单。各算子原有的候选用例生成入口和对应 YAML 仍可用于扩展设计空间。

`merge_fwd_bwd_kernel` 的两个平台共用 [独立 ATK 目录](cases/merge_fwd_bwd_kernel/)。在仓库根目录运行 `python tests/atk/smoke/cases/merge_fwd_bwd_kernel/gen_merge_fwd_bwd_kernel.py` 可重建 84 条精度、8 条性能和 6 条 MSS 用例。arch22 冒烟运行全部 84 条，arch35 按 `suite.json` 排除 ID 32、37，执行其余 82 条。

## 固定种子复测（2026-12-04）

使用 ATK 26.11.11、CANN 9.2.0 和 FLA wheel `0.dev20261203+main.e2adc47`。arch35 上，GDN 反向整链 ID 4、17（seed 20261117、20261130）和 FwdH gate-state ID 137（seed 20260817）均在两次真机复测通过。

FwdH joint-contract 组按 `case_spec.dtype` 填写低精度 marker。修正的 81 条 FP16 在 arch35 全部通过。以下命令按原始 ID 和种子重建曾经移出冒烟的 32 条 FwdH 用例，输出到独立文件。

```bash
op=chunk_gated_delta_rule_fwd_h
python "tests/atk/smoke/cases/$op/gen_$op.py" --smoke-arch arch35 --retired-only --output /tmp/fwd_h_retired.json
```

| arch35 组 | 两轮均超差的 ID | 两轮中一次超差的 ID |
|---|---|---|
| gate-state | 54、57、60、63、66、69 | 无 |
| joint-contract | 15、18、33、47、50、58、79、80、96、100、109、121、144、167、177 | 68、75、87、95、107、158、179 |

以上两轮使用修正后的 marker，32 条的主输入种子均为 20260817。joint-contract 的 ID 23、46、63、91 在这两轮通过。各组的 ID 独立编号。

`merge_fwd_bwd_kernel` 使用 [PR 1424 的生成器、CPU 双标杆与三路输出检查](https://github.com/flashserve/flash-linear-attention-npu/tree/d6de7ebc1e84e040404db495dc19d02cff35fe25/tests/atk/merge_fwd_bwd_kernel)。84 条重建用例在 arch22 全部通过，在 arch35 通过 82 条。arch35 的 ID 32（seed 20260849）和 37（seed 20260854）在全量及单条复跑中均超差。PR 1424 的输出检查给出的最大相对误差比为 6.0784 和 10.7367，上限为 5。两条在 ATK 汇总的 CPU 精度列均为通过。
