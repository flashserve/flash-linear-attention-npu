# A5 上继续 GDN2 前向优化的提示词

复制下面整段给 A5 主机上的 Codex/CANNBot：

```text
请在 A5/Ascend950 上继续本仓 GDN2 前向的构建、正确性验收和性能优化。按本文档持续执行，不要只给计划或停在状态汇报；若遇到精度/构建错误，先定位修复并复测，再进入下一阶段。

## 版本与工作树

本轮期望起点：远端分支 `gdn2-forward-a3-opt`，提交
`942f0a796683a7da80316b573bd738e0cd82f8f1`（包含逐项前向需求核对表）。

先执行并报告：

```bash
git fetch origin
git status --short --branch
git branch --show-current
git rev-parse HEAD
git rev-parse origin/gdn2-forward-a3-opt
```

如果本地分支不存在，从 `origin/gdn2-forward-a3-opt` 建立跟踪分支。如果分支已存在，先检查本地改动，保留用户工作；仅在工作树可安全快进时 `git pull --ff-only`。核实工作树包含期望提交；若远端已有更新，记录实际 SHA 并确认包含该提交，不要 reset、覆盖或 force push。

## 必读文件

1. `fla/ops/ascendc/gdn2/docs/requirements_status.md`：逐条对照项目功能清单，是本次需求范围总表。
2. `fla/ops/ascendc/gdn2/docs/A5_HANDOFF.md`：A5 环境、证据边界、历史瓶颈和操作顺序。
3. `fla/ops/ascendc/gdn2/docs/api.md`、`design.md`、`validation.md`。
4. `tests/atk/chunk_gdn2_fwd/README.md`、`RUNS.md`、`model_cases.json`、`MODEL_CASES.md`。
5. `docs/agents/03-方案设计.md`、`04-算子开发.md`、`05-算子测试.md` 及其引用的精度流程。

按仓库 `AGENTS.md` 与 `docs/agents/` 执行。通过项目已安装的 CANNBot 工作流做 profiling 和同步审查；优先使用 `ops-profiling`、`ascendc-sync-audit`。若不可用，说明缺少什么，并用本仓已有 msprof 流程继续，不要伪称运行过 CANNBot。

## 需求范围与不能改变的约束

- 只实现和验收前向入口 `fla_npu.ops.ascendc.npu_chunk_gdn2_fwd`，使用 Python wrapper + C++ Stable + CANN；不新增 `chunk_gdn2` 兼容入口、不加 ctypes、不修改 KDA ABI、不实现 backward。
- 清单第 21 行 `disable_recompute` 的**前向缓存/返回行为在范围内**；缓存如何被 backward 消费或由 backward 重算不在本期。清单第 22、23 行主输入、状态和参数梯度不做。清单第 30 行只验前缀输出的前向因果性，不验梯度因果性。
- qkv 使用原有一个 `layout` 参数，支持 BSND/BNSD/TND/NTD。门控不加 `gate_layout`：传入 `cu_seqlens` 时 g/b_gate/w_gate 为 TND，不传时为 BSND。`cu_seqlens_cpu` 是可选 Host 镜像，不能替代设备 `cu_seqlens`。
- 支持多条变长序列；每条序列独立按 `chunk_size=64` 切 chunk，不能让 chunk 跨序列。遵循 `requirements_status.md` 中的 K/V 十组、dtype/混合 dtype、HK/HV、状态、空序列、尾区、返回槽和非法参数要求。不得自行缩小范围或将接口声明当作通过证据。
- b_gate 是 K 维擦除门，w_gate 是 V 维写入门；二者按 FLA 输入语义，不套 KDA 标量 beta sigmoid。raw gate、`A_log`、`dt_bias`、safe gate 依 API 契约。最新确认：`safe_gate=True` 时 `lower_bound=None`/省略等价于 `-5.0`。
- `scale=None` 是逻辑 K 的 `K**-0.5`；显式 0 必须保留。Q/K L2Norm、`use_exp2`、KV/VK、`output_final_state` 和 `return_intermediate_states` 均按 API 契约处理。
- A2/A3 使用 arch22 实现族，A5 使用 arch35；本轮只在 A5 实机验收和优化。A3或交叉编译结果不能代替 A5 结果。

## 阶段一：环境与构建

先记录 A5 型号、CANN/driver/firmware/compiler、Python/torch/torch_npu、可用 HBM、当前 SHA 和工作树。查看 `npu-smi info`，不要在设备紧张时并发启动 runner。

按仓库指南完整构建并安装 `chunk_gdn2_fwd`、`chunk_gdn2_fwd_prepare`、`chunk_fwd_h`、`chunk_kda_fwd_finalize`。记录构建命令和日志；核对 Stable wrapper、opapi、optiling 和实际加载的 A5 kernel/TilingKey 都来自本次构建。先跑最小 smoke，确认调用路径、返回结构和实际加载产物，再做批量测试。

若构建失败，定位当前 A5 工具链下的真实失败点；不能把旧 CANN beta 环境的报错推断为 A5 结论，也不能把分离编译冒充完整 OPP 构建。

## 阶段二：当前提交的正确性验收

先建立目录 `tests/atk/chunk_gdn2_fwd/runs/a5_<日期>_<短SHA>/`，所有原始输入、输入哈希、CPU/FLA/DUT 输出、CT JSON、日志和环境信息都放在其中。

使用 CT 0.6.1 L1 默认阈值，不修改阈值。每个输入用独立 CPU FP64 参考作 gt、固定版本 FLA 输出作 bench、A5 当前 DUT 作 test；对所有该 case 要求验收的公开输出逐项比较。CT 可能在 FAIL 时返回 shell exit code 0，必须检查 JSON 的 `success`。混合容差只作定位诊断，不能替代 CT PASS。

固定标杆版本，不得混用：
- 原始 `sow_01`–`sow_27`：运行器固定 FLA commit `b0de6fc886300ef99b019591cd67abca3f77527b`。
- 2026-12 扩展功能 case：使用对应归档 manifest 固定的 FLA；当前证据所用版本为 `59413e6ff8d1a5065ba678c39573d839f02498b1`。

按 `requirements_status.md` 的每一项前向需求逐项建结果，不要只测代表 shape 后就标整项支持。至少按以下顺序：
1. 小型 dense smoke 与旧 raw safe-gate TND 失败复现；失败先定位，不能略过。
2. 代表 CT 配置，确认 `attn_out`、`final_state`、请求返回的中间输出及其 dtype/shape。
3. 全部 K/V 组合、qkv/gate dtype 与混合 dtype、四种 qkv layout、dense/packed、HK/HV 映射。
4. raw gate 开关、A_log/dt_bias、safe_gate 的 None 与 -5 等价、显式 lower_bound、Q/K L2Norm、scale 和 use_exp2。
5. 初态/最终态、KV/VK、disable_recompute 前向返回槽、中间状态、空/重复 cu、子 chunk 边界、无效尾区 NaN poison、reset、非法参数、前向因果性。
6. 当前 SHA 的 `sow_01`–`sow_27` 全量正确性。使用 `model_cases.json` 中 `kda_performance_main`，BF16、K=V=128、C=64，固定输入和参数。

若发生 CT 失败、非有限值、错误路径、挂起或资源压力，先停止批处理，保留失败样本并定位；不得通过放宽阈值、跳过失败输出或换参考版本制造 PASS。需求矩阵中的每项分别标记“通过/失败/未测”，保留对应证据路径。

## 阶段三：当前 SHA 的性能基线与优化

只有正确性回归通过后才测性能。先在 A5 当前 SHA 建立与 KDA 同输入、同参数、同设备、同采样口径的 27 case 基线：每例预热 3 次、采样 5 次；覆盖完整 API 调用的全部设备任务，包括连续化、转置和辅助 kernel。记录逐例总时延、每个 kernel/阶段耗时、实际融合或组合路径、TilingKey、workspace、输入 SHA、OPP SHA、CANN 环境和原始 profiler 文件。

然后用 CANNBot `ops-profiling` 定位主要瓶颈；每轮只改一个主要变量。改动前先依据当前源码和 profile 核算 GM/UB/L1/L0/workspace、地址所有权及 AIC/AIV、MTE 同步；用 `ascendc-sync-audit` 检查同步风险。每个候选按“构建 → 受影响 case 正确性/CT → 27 case 性能”顺序验证，记录收益、回归和是否采纳。先串行用一张卡，确认 HBM 充足后再考虑增加并行；不要让设备 OOM 或导致服务器断连。

历史 A5 `round10_per_head` 仅供定位：旧版本 27 例中 15 例快于 KDA、12 例慢于 KDA；它不是本提交数据。任何性能结论都必须来自当前 SHA 的重新测量。项目目标 A5 相对 H200 `speed_ratio>=1.0`；没有同口径 H200 基线时，不得声称达到该目标。

## 结果与文档

开始时先简报环境、SHA、构建状态和设备余量，然后继续实际执行。结束时报告：需求逐项状态、CT JSON 成功项/失败项、27 例逐 case 延迟和比值、融合/组合路径、主要瓶颈、原始证据目录、当前 Git SHA/工作树状态。同步更新 `requirements_status.md`、`validation.md`、`A5_HANDOFF.md` 和 `tests/atk/chunk_gdn2_fwd/RUNS.md`。未实测的内容明确写“未测”，不将 A3 或历史 A5 数据写成当前 A5 结果。
```
