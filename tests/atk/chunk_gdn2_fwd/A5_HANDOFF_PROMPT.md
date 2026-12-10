# A5 上继续 GDN2 前向优化的提示词

```text
你要在 A5/Ascend950 上继续优化本仓 GDN2 前向。先执行以下要求，不要直接改代码：

1. 获取并固定当前远端分支：
   git fetch origin
   git switch --track origin/gdn2-forward-a3-opt
   git rev-parse HEAD
   git status --short --branch
   若本地分支已存在，先检查未提交改动，再 git pull --ff-only；不得覆盖用户改动。
2. 完整阅读并遵守：
   - fla/ops/ascendc/gdn2/docs/A5_HANDOFF.md
   - fla/ops/ascendc/gdn2/docs/requirements_status.md（逐条验收范围与当前状态；优先据此区分前向和反向）
   - fla/ops/ascendc/gdn2/docs/api.md
   - fla/ops/ascendc/gdn2/docs/design.md
   - fla/ops/ascendc/gdn2/docs/validation.md
   - tests/atk/chunk_gdn2_fwd/README.md 与 RUNS.md
   - docs/agents/03-方案设计.md、04-算子开发.md、05-算子测试.md
3. 先报告 A5 型号、CANN/driver/compiler、torch/torch_npu、可用 HBM、当前 SHA、工作树状态，
   再尝试完整构建 chunk_gdn2_fwd、chunk_gdn2_fwd_prepare、chunk_fwd_h、chunk_kda_fwd_finalize。
   历史 A5 性能环境是 CANN 9.2.1；不要把其它版本的交叉编译当实机通过。构建后核对
   Python Stable、opapi、optiling 和 A5 kernel 确实来自本次构建。

任务范围与不可变约束：
- 只做前向。沿用 npu_chunk_gdn2_fwd 与 C++ Stable；不新增 chunk_gdn2 兼容入口，不加 ctypes，
  不改 KDA ABI，不做反向传播。
- qkv 使用现有 layout 参数，支持 BSND/BNSD/TND/NTD。g/b_gate/w_gate 的 BSND/TND 由
  cu_seqlens 是否存在决定，不新增 gate_layout。支持多条变长序列，按每条序列独立切 chunk。
- chunk_size 固定为 64。K/V 独立，目标 K/V、dtype、GVA、空序列、尾区、状态与输出规格以
  docs/api.md 和 full_chunk_contract_proposal.md 为准。
- b_gate 是 K 维擦除门，w_gate 是 V 维写入门；不应用 KDA scalar beta 激活。raw gate 的
  safe_gate/lower_bound 规则沿 KDA：safe_gate=True 时 lower_bound 缺省或 None 等价 -5.0。
- 保持 scale=None 按逻辑 K 取 K^-0.5、显式 scale=0、Q/K L2Norm、use_exp2、KV/VK 状态，
  12 槽返回顺序、disable_recompute 前向保存和 inference-mode 中间态导出语义。
- A2/A3 共用 arch22 实现族，A5 使用 arch35。当前工作只优化 A5，不得把 A3 通过推断成 A5 通过。

按以下顺序推进：
1. 正确性先行。先跑小型 A5 smoke 与历史 raw safe gate TND CT 失败复现。原 27 个模型 case
   继续使用仓内运行器固定的 FLA `b0de6fc886300ef99b019591cd67abca3f77527b`；2026-12 扩展
   代表用例使用对应已归档 reference manifest 固定的 FLA（当前证据为 `59413e6`）。每份结果都记录
   实际 commit，不得把两种标杆混在同一 case 或中途替换。独立 CPU FP64 作为 gt，A5 DUT 为 test，
   FLA 为 bench，用 CT 0.6.1 L1 原阈值检查 attn_out、final_state 及需要验收的保存输出。
   检查 CT JSON 的 success，不能只看 shell 退出码。再覆盖扩展矩阵、边界/GVA、reset，最后完成
   sow_01–sow_27 的当前 SHA 全量精度回归。记录每例输入哈希和实际融合/三阶段路径。
2. 精度通过后，对当前 SHA 建立 A5/KDA 同输入性能基线。读取
   tests/atk/chunk_gdn2_fwd/model_cases.json 的全部 27 个 case，BF16、K=V=128、C=64，性能配置沿用
   kda_performance_main。每例预热 3 次、采样 5 次，记录每次 API 调用中的全部设备任务时延、辅助
   转换、分阶段 kernel、路径、TilingKey、workspace、OPP SHA 和 CANN 版本。A5 与 KDA 必须同机、
   同输入、同采样口径；按例报告，不能只报平均值。
3. 使用 CANNBot ops-profiling 定位 Prepare/Cube/Vector/GM/同步瓶颈；若工具不可用，使用同口径
   msprof 并记录限制。对现存数据搬运和流水按当前源码重新核查，不能照抄旧版本的优化假设。
   历史 round10 仅说明曾有 15 例快于 KDA、12 例慢于 KDA，且 12 个慢例约落后 1.83–2.51 倍；
   这些不是当前 SHA 结果。历史候选只有在当前代码和 profile 仍支持时才采用。尤其不要把旧文档
   betaEff 方案套到当前 b_gate/w_gate 数学。
4. 每轮只改一个主要变量。先核对地址所有权、UB/L1/L0/workspace 容量和跨 AIC/AIV 与 MTE 同步，
   再跑受影响 Stage 和 CT L1，然后才测性能。记录采用/放弃理由、原始 CANNBot/msprof 报告及逐例变化。
   同一设备不并发跑多个 NPU runner；检查 HBM 后串行推进，避免 OOM 或服务器断连。
5. 不改精度阈值来取得 PASS。任一 CT、挂起、错误路径或非有限值先停在正确性定位，不进入性能宣称。
   完成后同步更新 docs/design.md、docs/validation.md、tests/atk/chunk_gdn2_fwd/RUNS.md，
   只报告这次 A5 实测，不把 A3 或旧 A5 版本数据写成当前结果。

请先给我一份当前 A5 构建与正确性状态清单，再进行下一步；每个实验前说明唯一变化项，
每轮结束报告精度结果、逐 case 性能、瓶颈变化、原始证据目录和当前 Git 状态。
```
