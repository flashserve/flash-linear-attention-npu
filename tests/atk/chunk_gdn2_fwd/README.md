# GDN2 前向测试资产

按 2026-11-17 最新确认，公开入口采用三算子组合/融合两条路径按配置分派，不再要求所有配置
单次物理 kernel launch。L2Norm、gate、intra/solve、WY、状态递推、output 是数学阶段。

本目录保存原始场景、C=64 规范化清单、CPU 标杆、CT 比较和开发期真实 A3 Prepare 采数程序。
`dev/prepare_probe.cpp` 直接调用 C++ ACLNN；`dev/check_stage*.py` 对比真实设备中间结果。
A3 BF16/FP16、D64/D128完整前向与Stable已接入；此前安装环境的31例/341项CT0.6.1 L1
通过，包含四布局、非连续输入、raw-g、无初始状态和组合选路，见
[代表矩阵](../../../fla/ops/ascendc/gdn2/docs/evidence/stable_complete_representative_20261118.json)。
A2/A5四工程交叉构建已通过；当前myenv的A3复测31例/341项CT L1通过，A5复测资产见
[平台测试说明](PLATFORM_TESTING.md)。ATK executor尚未接入，开发检查不表示正式ATK验收通过。

## 候选 CPU 标杆

`scripts/cpu_reference.py` 包含逐 token 和 chunk/WY 两种独立数学计算；门控布局由 cu 是否传入解释，
原始 qkv 支持四种 layout。内部 FP64 计算不模拟设备中间舍入。`scripts/check_cpu_reference.py`
检查固定 FLA `naive.py` 的 SHA256，再对照原始 FP32 naive 执行；不导入 NPU DUT。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/scripts/check_cpu_reference.py \
  --fla-naive <FLA 固定 commit 的原始 naive.py> \
  --report fla/ops/ascendc/gdn2/docs/evidence/cpu_reference_20261117.json
```

实际结果和限制见 [开发期验证记录](../../../fla/ops/ascendc/gdn2/docs/validation.md)。
这组 CPU 对照不能替代 FLA Triton、NPU DUT 或 ct L1 验收。

`--gate-dtype-matrix` 在上述组合上增加 g/b/w 各自 BF16/FP32 的八种组合，已执行 768 组并通过。
专用数据保存到 `runs/`，目录、固定 FLA 多序列采数及 CT 双标杆命令见 [RUNS.md](RUNS.md)。
当前四例的 8 项 CT L1 PASS 仅对应 CPU 候选标杆；CPU候选检查不能用来声明设备通过；真实完整DUT和Prepare阶段证据分别独立归档。

## 固化场景

- `model_cases.source.json`：DOCX 附件全部 27 个原始 case，保留 ID、字段、长列表原文及源文件 SHA256。
- `model_cases.json`：后续 generator/executor 应读取的规范化场景源。固定 C=64，覆盖
  `ascend910b`（A2）、`ascend910_93`（A3）、`ascend950`（A5）。A2/A3 共享 arch22 实现族，分别验收。
- [MODEL_CASES.md](MODEL_CASES.md)：全部 27 个场景的可审阅表格，逐项标注原字段、修正后的序列数、chunk 数和尾长。
- `scripts/build_model_cases.py`：从说明书重建这两份清单，不生成 ATK `_perf.json` 或 `_mss.json`。

用户已同意 case 25 按现有 5 条长度修正，case 26/27 的列表按 cu_seqlens 解析为 739/43 条序列，
并要求在保留表格中注明。全部 27 条序列定义已规范化，原始 DOCX 未改写。
K/V、dtype 按用户指示查阅仓内测试后补充：GDN/KDA 共同性能配置为 K=V=128、BF16、C=64；
GDN 精度矩阵另有 FP16，因此保留 BF16/FP16 功能精度覆盖，性能主 dtype 为 BF16。
这些是参考仓内测试推定的配置，依据文件、组合数量与 SHA256 记录在 JSON 和场景表中，
不将 GDN 的 V=256/C=128 或 KDA 的其它档位自动列入此次 GDN2 模型验收。
用户已确认配置与当前仓库 KDA 保持一致。JSON 分别保存公开默认值与当前性能用例的有效配置，
全部 27 个 case 引用 `kda_performance_main`；`normalization_status=confirmed` 不表示设备验收完成。

| 选项 | 公开默认值 | 性能主配置 |
| --- | --- | --- |
| `use_qk_l2norm_in_kernel` | False | False |
| `use_gate_in_kernel` | False | True |
| `safe_gate` | False | True |
| `lower_bound` | None（内部缺省 -5） | -5.0 |
| `state_v_first` | False | True |
| `output_final_state` | False | False |
| `disable_recompute` / `return_intermediate_states` | False / False | False / False |
| `layout` / `epsilon` / `use_exp2` | BSND / 1e-6 / True | BSND / 1e-6 / True |

依据是当前 `_stable.py` 的 `npu_chunk_kda_fwd`、KDA `_perf.json` 的 case 250 和 executor
的 `_public_kwargs`。性能用例与 executor 都没有传 Q/K L2Norm，所以它实际保持 False。
性能输入使用 FP32 raw g、提供 A_log/dt_bias、无 initial_state；scale 按 K**-0.5 计算。
原 KDA 的 B/H/T、packed 单序列元数据不覆盖本目录 27 个独立场景；b/w_gate 也不继承 beta 语义。
L2Norm 开启和其它可选分支仍需功能覆盖。新增范围包括 K=V=64/128、qkv BF16/FP16；
现有 27 个模型 case 的 128/BF16 组合保留为性能主规格，不改写其原始序列数据。

性能目标已由用户确认：`speed_ratio=latency_H200/latency_NPU`，A2/A3 ≥0.5、A5 ≥1.0；
即 A2/A3 耗时不超过 H200 的 2 倍，A5 不超过 H200。上述配置来源与性能目标写入场景 JSON 和表格，
仍需实际标杆、输入值域校准、设备实测及正式 ATK 接入。

```bash
python3 tests/atk/chunk_gdn2_fwd/scripts/build_model_cases.py \
  --repo-test-defaults --resolve-varlen-counts
```

如以后用户明确更改 K/V/dtype，可用显式参数代替仓内参考配置，例如：

```bash
python3 tests/atk/chunk_gdn2_fwd/scripts/build_model_cases.py \
  --key-dim 128 --value-dim 128 --dtypes bfloat16 \
  --resolve-varlen-counts
```

`--resolve-varlen-counts` 的解释严格限定为：case 25 使用现有 5 个长度；case 26/27 的现有列表
分别按 cu_seqlens 解释，得到 739/43 个 sequence；该解释已获用户确认。
重建时带齐 `--repo-test-defaults --resolve-varlen-counts`，或带齐新的显式 K/V/dtype 参数，
避免把已确认字段重新写为空值。

计数字段：

- `sequence_count` 是逻辑序列数；varlen 的 `physical_batch_size=1`，不是逻辑样本数。
- `lengths` 是逐序列长度；varlen 的 `cu_seqlens` 为长度的前缀和，从 0 开始。
- `num_chunks_per_sequence[i]=ceil(lengths[i]/64)`，`num_chunks_total` 为其总和，
  `num_chunks_max_per_sequence` 为单序列最大值；不再使用含义模糊的 `num_chunk` 作输入参数。
- `last_chunk_valid_tokens[i]=(lengths[i]-1)%64+1`，记录尾 chunk 的有效行数。
- `changes` 保留原始错误数值、规范化结果及理由。

原文 case 9–12 的每序列 chunk 数已改为 32/64/128/256；case 17 改为 512，
case 19 改为 79（tail=8），case 20 改为 4（tail=3）。
case 21–24 的等差长度列表完整展开后计算 chunk 总数，不把表中的最大单序列 chunk 数当成总数。

## CT 0.6.1 的实际用法

2026-11-18 用户确认“以ct工具为准”：本任务以 CT0.6.1 L1 双标杆判定设备精度 PASS/FAIL。
开发混合容差继续记录诊断，不作验收否决条件，不改动 CT 默认阈值。


本轮按用户指定使用环境已安装的 `ct-tool 0.6.1`，未安装或升级工具。
仓库通用精度文档另写 0.9.1，本任务的用户指定版本单独在这里记录，不改写全仓规则。

检查命令：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ct --version
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ct --help
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ct dual --help
```

当前工具不接受 `ct -help`，应使用 `-h` 或 `--help`。
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 仅用于 CPU 数据比较，避免 torch 自动加载未初始化 CANN 环境的
torch_npu。真正运行 NPU DUT 时仍须正常 source CANN 和包环境。

双标杆角色固定：

| 参数 | 数据来源 |
| --- | --- |
| test | 本次 NPU DUT 的一个有效输出 |
| gt | 同一输入的独立高精度 CPU 真值 |
| bench | 同一输入、固定版本 FLA 的对应输出；仅在验收规则确认后才用 CPU 同精度替代 |

手工查看报告：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ct dual \
  /tmp/gdn2-results/o_npu.npy /tmp/gdn2-results/o_cpu_fp64.npy /tmp/gdn2-results/o_fla.npy \
  --level L1 --dtype bfloat16
```

BF16 若转成 FP32 存为 `.npy`，比较时仍明确指定逻辑输出 dtype 为 `bfloat16`。
FP32 的 final_state 则使用 `--dtype float32`。`.pt/.pth` 必须保存单个 tensor。
三个文件必须是同一 case、同一 seed、同一输出和相同有效区域；不以抽样 PASS 代替全输出验证。

CT L1 默认包括 MARE 比值≤5、MERE 比值≤1.5、RMSE 比值≤1.5、小值域错误数量比值≤2，
以及非有限值检查。小值域和分母保护使用当前工具版本的实现，记录实际配置；不手工覆盖阈值来获得通过。
混合容差按已经校准的 rtol/atol 另行比较，CT 不运行 FLA，也不替我们生成正确的标杆。

**CT 0.6.1 原生 CLI 即使报告 FAIL 仍可返回退出码 0。自动化必须检查结构化的 `success`，不能只看进程成功。**
本目录提供包装入口：

```bash
python3 tests/atk/chunk_gdn2_fwd/scripts/compare_l1.py \
  /tmp/gdn2-results/o_npu.npy /tmp/gdn2-results/o_cpu_fp64.npy /tmp/gdn2-results/o_fla.npy \
  --dtype bfloat16 --report /tmp/gdn2-results/o_l1.json
```

该入口调用安装的 CT validator，保留默认阈值，检查三个输出的 shape 相同且非空，
保存版本、dtype、配置、误差指标、分项检查和最终 `success`。精度 PASS 返回 0，FAIL 返回 1；
输入或执行错误会抛出异常并返回非零。以后可由 ATK executor 调用此辅助比较，不替代 ATK 正式入口。

本轮只做合成数据的工具连通性检查：正例应 PASS、负例应 FAIL。这不代表 GDN2 已达到 L1；
GDN2 DUT、固定版本上游实测、独立 CPU 标杆和正式输入域仍需按开发阶段完成。

## 后续接入

调用契约确认后，将本清单的原始 case ID 映射到正式 `_perf.json`；按真实逻辑分支建立精度 JSON，
按全部可达 TilingKey 建立 `_mss.json`。补齐 generator、YAML、executor、CPU 标杆和本 README 的覆盖表，
然后按 [ATK 公共规则](../README.md) 执行。当前目录不在正式算子索引中声明已可运行。

## A5 融合 Output 边界修复与指定 27 例回归（2026-11-25）

基于 `gdn2-forward-a5-test` / `83bc621b` 工作区修复，A5 Ascend950PR_9579
NPU 0，CANN 9.2.1，myenv，CT 0.6.1 L1。CANN 9.2.1 超出仓库此前显式验证表。
四工程 run 包已重建安装；加载的 opapi、六个 kernel 及 Python wrapper 通过来源核验。
安装 opapi MD5 为 `ea311750c19d8d1aea25be9ff6ac7189`。

sow_13、sow_18 的融合调用在 Prepare+FwdH 完成后、Output/Finalize 阶段挂起；
限制核数未解决。修复在 L2 将 A5 BF16 D128 dense 整块且满足组合能力的调用选择为
现有三阶段独立 launch。数学参数与精度规则保持原值；这建立阶段边界以避开融合故障，
不表示已经修复底层融合 Finalize 的具体阻塞事件。其他 SoC 未在本轮实测。

严格对 `model_cases.json` 的 sow_01–sow_27 顺序复测（优先 13、18，其余按清单顺序），
27/27 例的 attn_out、final_state 均通过：共 54 份 CT L1 报告 PASS。
固定 FLA commit 为 `b0de6fc886300ef99b019591cd67abca3f77527b`，每例重新运行 FLA 与 DUT。
独立 CPU FP64 标杆复用此前保存的结果，逐例验证确定性输入哈希完全匹配；部分 CPU 标杆
此前按 2048 token 分段计算。本轮未重算 CPU 标杆，也未放宽 CT 阈值。

逐 case 状态、报告、输出、输入哈希、构建/安装日志及源码补丁保存在
[runs/model_cases_a5_boundary_fix_20261125/summary.json](runs/model_cases_a5_boundary_fix_20261125/summary.json)，
构建信息在同目录 `build_manifest.json`，来源核验在 `loaded_version_verification.log`。
旧失败记录和诊断输出继续保留。这是指定模型 case 的正确性回归，不表示正式 ATK 验收，
执行报告中的 wall time 不作为性能结果；CANNBot 性能测试仍未运行。
