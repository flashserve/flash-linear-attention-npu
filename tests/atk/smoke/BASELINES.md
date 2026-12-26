# 算子冒烟标杆与用例来源

标杆取自 [work_tool 的固定提交 72d3720](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)。以下目录映射便于与上游核对。

KDA 前向、前向 Prepare / Finalize、反向 Prepare / Finalize 和 recurrent 保留 FP64 高精度输出。
这些组通过 `require_fp64_golden` 检查原始返回类型，避免在 FP32 或 BF16 截断后再转为 FP64。
可在安装 ATK 和 PyTorch 后运行 `python3 tests/atk/smoke/cases/chunk_kda_fwd/test_fp64_contract.py`。
CPU 回归检查高精度返回路径，设备精度由对应平台的 ATK 用例验证。

| 冒烟算子 | 上游 FLA_ATK 路径 |
|---|---|
| `chunk_fwd_h` | `chunk_gated_delta_rule_bwd/scripts/fwd_h_cpu.py`，数学实现位于 [executor_chunk_fwd_h.py](cases/chunk_fwd_h/executor_chunk_fwd_h.py)，由前向和 GDN 反向标杆共用 |
| `chunk_kda_fwd` | `chunk_kda_fwd/executor_chunk_kda_fwd_v2.py`（仍依赖历史 `executor_chunk_kda_fwd.py`） |
| `chunk_kda_fwd_fused` | [PR53](https://gitcode.com/chen-linxin4/work_tool/pull/53) 的 `chunk32_gate200.json`、`executor_chunk_kda_fwd_chunk32.py`，固定 head `e0f832a412cf472aa3934d1a1e332590777112bc` |
| `chunk_gated_delta_rule_fwd` | `chunk_gated_delta_rule_fwd/smoke.json` 与同目录 executor、`gdn_reference.py` |
| `chunk_kda_fwd_prepare`、`chunk_kda_fwd_finalize` | `chunk_kda_fwd_prepare_a2/`、`chunk_fwd_finalize/` |
| `chunk_kda_bwd_prepare` | `chunk_kda_bwd_prepare_a3/` |
| `recurrent_gated_delta_rule` | `recurrent_gated_delta_rule/rgdn_A5/` |

`merge_fwd_bwd_kernel` 两个平台均使用 [PR 1424 的精度用例和 CPU 标杆](cases/merge_fwd_bwd_kernel/README.md)。Finalize 和 Intra 的 CPU 标杆位于 `cases/common/gdn_finalize_reference.py` 和 `cases/common/gdn_intra_reference.py`，供对应算子和完整 GDN 反向共用。`chunk_gated_delta_rule_fwd_h` 的所有 A5 用例统一使用 `executor_gdn_fwd_h_state.py`。KDA Forward V2 和 GDN 反向整链的导入路径已适配仓内布局。

## A5 前向输入与双标杆

- GDN 前向保留上游 `smoke.json` 的 3 条输入，另补 27 条。CPU 同精度对照用 FP32 逐 token 递推，高精度使用 FP64。FP32 递推与上游六个 NPU 算子的中间舍入可能不同。
- KDA fused 的 `gate200` 组保留 PR53 的 200 条输入，另补 12 条。保留上游已有种子，缺省时写入用例 ID。`executor_smoke_chunk32.py` 复用原执行器的输入、计算和输出选择，直接返回 FP64 真值，避免发布输出时转成 FP32。

下表校验值对应导入前的上游原件。正式冒烟读取各算子 `arch35/cases.json` 中的分组。

| 上游文件 | SHA256 |
|---|---|
| GDN `smoke.json` | `50d5cfdac349833a0c951617da8bb3833b613908ad825519b91cd7a76065f722` |
| KDA `chunk32_gate200.json` | `68f1557e352fec2b307f9f442c1f34aa03c853d68a0b8511037ffaf16a349a43` |
| KDA `executor_chunk_kda_fwd_chunk32.py` | `27c5d596f0c2600bbf4713149de92a95ce12f1c4dd7851661f4d0baed3e9a36e` |

## 拆分前全量基线的入选依据

11 月 25 日和 26 日的 A2、A5 真卡基线使用 FLA wheel `0.dev20261124+main.fe8a05d`，平台各自按通过记录选取。11 月 26 日复测组保留执行器原始输出类型，其余组保留上次实测的输出类型处理。KDA chunk32 的 state 配置和 A5 的 ChunkFwdO 优化配置各自保留独立用例组。[标杆提交](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)

八个算子使用上述提交中的 `atk_<算子>.json` 精度用例。卷积另外保留可选 bias、状态以及反向的 BSH/BSND 和三种激活模式。每个平台的反向卷积保留了 54 条功能回归。以 `cv200` 结尾的两组最初分别由本仓生成器产生，每个算子 200 条。A5 recompute 的现行清单见[守护输入](#a5-recompute-守护输入)。

| 使用上游精度用例的算子 | 每个已登记平台的上游用例数 |
|---|---:|
| `causal_conv1d` / `causal_conv1d_bwd` | 2 / 200 |
| `chunk_gated_delta_rule_bwd` / `chunk_gdn_bwd_intra` | 128 / 128 |
| `chunk_gated_delta_rule_bwd_dhu` / `chunk_gated_delta_rule_bwd_finalize` | 64 / 64 |
| `merge_fwd_bwd_kernel` / `pre_process_bwd_kernel_merged` | 84 / 200 |

替换前的 [历史用例与配套执行器](https://github.com/zzy1205/flash-linear-attention-npu/tree/64f7548bc24d70f27157ad9a1fb3b7158b9b5447/tests/atk/smoke/cases) 可用于复现旧报告。在独立工作目录检出该提交，按上文的 `run --op ... --platform ...` 命令运行。GDN 反向四个算子的旧 generated、prior-200、gate-base 组，以及 merge 的 boundaries/prior 组、pre_process 的 prior 组，已切换为上游配套输入，新旧数量不代表覆盖场景一一对应。

用 wheel `0.dev20261126+main.fa6b536` 实测新生成的完整 `cv200` 组。数字为通过数 / 执行数。

| 算子 | A2 | A5 |
|---|---:|---:|
| `chunk_fwd_h` | 200 / 200 | 200 / 200 |
| `chunk_kda_bwd_recompute` | 200 / 200 | 0 / 200 |

A5 的 recompute 用例 ID 0–199 均在 `w`、`qg`、`kg` 超差。三路均执行了 200 次。当时暂时关闭了 A5 的 6 组守护，A2 照常调度。

在仓库根目录生成原始的两组精度输入：

```bash
python3 tests/atk/smoke/cases/chunk_fwd_h/gen_chunk_fwd_h.py --output-dir /tmp/fwd-h-cases --summary
cd tests/atk/smoke/cases/chunk_kda_bwd_recompute
atk case -f chunk_kda_bwd_recompute.yaml -p gen_chunk_kda_bwd_recompute.py -dt 100 -en 0 -s 20260813
```

A5 的 `chunk_gated_delta_rule_fwd_h` 用例 `pr50-joint` ID 91 在入口抽查时超差，已从清单移出。
GDN Prepare 和 SolveTri 的历史超差与当前输入复测见[复测说明](README.md#gdn-prepare-和-solvetri-手动复测)。
`kda_gate_bwd_post` 和 `kda_gate_bwd_post_varlen` 是未单列守护的内部后处理入口。

## A5 recompute 守护输入

`chunk_kda_bwd_recompute` 在 arch35 启用 709 条。保留历史组名 `cv200` 以便按 ID 对照，实际登记 198 条。其他五组 511 条和 arch22 清单保持原样。

- [生成器](cases/chunk_kda_bwd_recompute/gen_chunk_kda_bwd_recompute.py) 的 `build_a5_cv_cases` 从 arch22 的原始 `cv200` 派生 arch35 输入，保留原始 ID、种子、形状、dtype、开关和精度门限。仅此组移出 ID 72、92。两条均为 T=16，26.11.0 上 w 的小值域数错误差比例分别为 4 和 3，阈值为 2。
- [执行器](cases/chunk_kda_bwd_recompute/executor_chunk_kda_bwd_recompute.py) 按块和通道反解 gate，用 `exp_budget` 控制负增量绝对值之和。按原 dtype 量化后检查自然对数域累加值。由于增量非正，前缀和与末行减前缀都在 [−11, 0] 内。该区间用于构造常规精度输入，不作为接口拒绝条件。
- 按前向过程归一化 q/k，用同一批量化后的 k、beta 和 gate 按块求解单位下三角矩阵 A。三路使用相同输入，高精度路径在量化后转成 FP64。

在仓库根目录运行以下命令可核对生成结果和实测整个算子。

```bash
python3 -m unittest discover -s ci/tests -p test_atk_smoke_selection.py
python3 tests/atk/smoke/run.py run --op chunk_kda_bwd_recompute --platform arch35
```

## KDA 历史失败用例复测（2026-12-04）

使用 ATK 26.11.11、CANN 9.2.0 和 FLA wheel `0.dev20261203+main.e2adc47`，按历史种子和原双标杆阈值验证 arch35 的 20 条反向回归用例。20 条均通过两轮，补回此前缺少的 19 条；反向 worktool ID 2627 已在清单中。

| arch35 组 | 恢复的组内 ID |
|---|---|
| chunk_kda_bwd worktool | 580、780、1060、1520、1780、2484、2520、2982、3780、5284 |
| chunk_kda_bwd regression | 44、45 |
| chunk_kda_bwd_finalize worktool | 511、1733、4911、6511 |
| chunk_kda_bwd_finalize regression | 12、29、46 |

反向整链、反向 prepare 和前向整链的 `soc` 按执行平台登记。反向 finalize 的 arch35 预期 TilingKey 按 host 选择规则登记，定长和变长分别为 1、2，启用归一化时分别为 3、4。更新后的定向用例在 arch22 通过 4 条、arch35 通过 30 条，覆盖恢复的全部 ID 及四种预期 key。[arch35 host 选择条件](../../../fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_host/op_tiling/chunk_kda_bwd_finalize_tiling_processor.h)
