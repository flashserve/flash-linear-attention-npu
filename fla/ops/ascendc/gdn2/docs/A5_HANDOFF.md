# GDN2 前向 A5 优化交接

更新日期：2026-12-10。当前代码分支：`gdn2-forward-a3-opt`。远端分支地址为
`origin/gdn2-forward-a3-opt`。本文件随本轮代码提交推送；在 A5 主机上先拉取该分支并记录实际
`git rev-parse HEAD`，后续测试和性能结果都必须绑定到该 SHA。

## 1. 交接结论

本轮重点是把当前 GDN2 前向代码交给 A5 做构建、正确性确认和后续性能优化。A5 上不要直接沿用
旧提交的通过结论：当前新增的宽度、dtype、空序列、无效尾区和门控扩展只在 A3 做过代表性验证，
A5 完整 OPP、设备正确性及本轮代码的 27 例性能都没有完成。

| 范围 | 当前证据 | A5 上需要做什么 |
| --- | --- | --- |
| 前向接口扩展 | A3 扩展矩阵 30/30、边界/GVA 5/5、reset 3/3 通过 CPU FP64 混合容差或精确比较 | 用同一输入和固定 FLA/CPU 标杆验证 A5 DUT |
| CT L1 | A3 固定 FLA 双标杆 4/4 项通过，覆盖两个配置的 `attn_out` 与 `final_state`；另有一个旧版 raw safe gate TND CT 失败记录 | 先重跑失败 TND case，再测扩展矩阵的 L1；任何失败都保留输出和 CT JSON 并定位 |
| 原 27 模型 case | 历史 A5 `round10_per_head` 有全量性能数据，GDN2 15 例快于 KDA、12 例慢于 KDA；该结果不是本轮扩展代码 | 先对当前 SHA 做 27 例精度，再同配置采集 KDA/GDN2 性能 |
| A5 构建 | 本机 CANN 9.0.0-beta.1 完整 OPP 报 `Vector Thread Loops should be in canonical form!`；beta.2 编译前端异常退出 139；新增通用 AIV key 有分离编译记录 | 使用 A5 主机目标 CANN（历史性能环境为 9.2.1）完整构建并核对实际装载的 OPP、opapi 与 kernel |
| A2/A3 | A2、A3 使用 arch22 实现族，目标 SoC 分别为 `ascend910b`、`ascend910_93` | 本轮重点是 A5/`ascend950`，不要把 A3 通过直接推断为 A5 通过 |

测试证据和限制以 [validation.md](validation.md) 为准。A5 历史完整性能方案、瓶颈和逐例预算见
该文件的“2026-11-25 A5 GDN2 Prepare 性能优化方案”章节。A5 的 27 个输入以
[`model_cases.json`](../../../../../tests/atk/chunk_gdn2_fwd/model_cases.json) 为唯一来源；
变长 case 25/26/27 的已确认解释见
[`MODEL_CASES.md`](../../../../../tests/atk/chunk_gdn2_fwd/MODEL_CASES.md)。
逐条需求来源、前向范围、当前证据和 A5 待验项见
[GDN2 前向需求核对表](requirements_status.md)。本文件第 2 节仅作交接摘要，不代替逐项核对表。

## 2. 已确认的功能要求

下面是 A5 正确性回归必须保留的接口行为。只做前向；清单中的主输入梯度、状态梯度和参数梯度不属于本轮。

| 项目 | 已确认要求 |
| --- | --- |
| 公开入口 | 沿用 `fla_npu.ops.ascendc.npu_chunk_gdn2_fwd`；使用 C++ Stable 适配。不新增 `chunk_gdn2` 兼容入口，不使用 ctypes 适配，不修改 KDA ABI |
| q/k/v layout | 一个现有 `layout` 参数支持 BSND、BNSD、TND、NTD |
| 门控 layout | 不新增 `gate_layout`。`cu_seqlens` 不为空时 g/b_gate/w_gate 是 TND；无 `cu_seqlens` 时为 BSND。qkv layout 独立由 `layout` 控制 |
| 变长 | 支持多条变长序列；packed qkv 的物理 batch 为 1。每条序列从自己的 cu 边界开始递推，chunk 不跨序列。CPU `cu_seqlens_cpu` 镜像沿用 KDA 方式派生 Host 元数据 |
| chunk | `chunk_size=64`；27 个性能 case 及边界验收统一按 C=64 |
| K/V 和 dtype | K/V 独立，目标组合为 32/32、64/64、128/128、256/256、48/32、32/48、128/64、64/128、64/32、128/256；qkv dtype 覆盖 BF16、FP16、FP32。门控 g/b/w 支持清单要求的低精度、FP32 和混合组合 |
| 多头关系 | 支持 HK/HV 不同且 HV 是 HK 的整数倍；覆盖奇数 head。value head 按 GVA 映射到对应 key head |
| scale | `scale=None` 按逻辑 K 使用 `K**-0.5`；显式 0 必须保持 0 |
| 门控语义 | b_gate 是 K 维擦除门，w_gate 是 V 维写入门；两者是输入门值，不套用 KDA scalar beta sigmoid。raw gate、`A_log`、`dt_bias`、safe gate 和 lower bound 按 `api.md`，`safe_gate=True` 且 lower_bound 缺省/None 等价于 -5.0 |
| 状态与输出 | 初态可选，支持 KV/VK；最终状态可选；保留 KDA 的 12 槽返回顺序和相应 dtype/layout 约定；有效区以外的 token 不影响状态或有效输出 |
| 前向保存选项 | `disable_recompute` 是前向中间量保存/重算选择，属于前向要求；`return_intermediate_states` 按 inference mode 的契约验收。只测前向数值与返回值，不实现 backward |
| 其他数值行为 | Q/K L2Norm、softplus/bounded raw gate、自然指数/`use_exp2`、因果输出、空序列、重复 cu 边界、NaN poison 尾区和 -1000 reset 按 `api.md` 与固定 FLA 语义验证 |

正式模型性能主配置沿用仓内 KDA：BF16、K=V=128、C=64、27 例既定 shape 与序列元数据。
该配置的 raw gate 等开关使用 `model_cases.json` 中 `kda_performance_main`，不可自行更换。
项目目标仍为 A5 相对 H200 的 `speed_ratio >= 1.0`，但当前没有同口径 H200 数据，不能仅凭
GDN2/KDA 比较宣称达到该项目目标。GDN2/KDA 的逐例对比用于定位算子开销，不代表两算子数学等价。

## 3. A5 已有优化背景

历史 A5 环境为 Ascend950PR_9579、CANN 9.2.1。已有 `round10_per_head` 全量性能汇总显示：
27 例中 15 例 GDN2 快于 KDA、12 例慢于 KDA；相对早期 GDN2 的时延降幅中位数 59.1%，
加速比几何均值 2.15×。12 个慢例仍约为 KDA 的 1.83–2.51 倍，阶段目标没有达到。
`sow_04` 的代表性同口径重采中，KDA 总设备任务时延约 9.5 ms，GDN2 约 19.7–22.0 ms，
差距主要在 Prepare，FwdH 与 Finalize 合计接近。具体数字属于历史构建和采样轮次，当前 SHA 必须重测。

已有候选包括减少不需要的中间输出写回、减少全量输入布局变换、降低 C2/V3 GM relay、复用向量指数、
改善 Cube/Vector 重叠和按 profile 调整选路。但这些候选源自此前设计/代码状态；动手前必须逐项检查
当前实现与 [design.md](design.md)，确认当前源码仍有该数据搬运或等待瓶颈。历史文档中的 `betaEff`
等旧变量描述不能直接套用到当前 b_gate/w_gate 两门数学。每轮只改变一个主要变量，先 CT，再性能。

## 4. A5 操作顺序

1. 在 A5 获取分支并记录版本、状态和环境：

   ```bash
   git fetch origin
   git switch --track origin/gdn2-forward-a3-opt
   git rev-parse HEAD
   git status --short --branch
   npu-smi info
   ```

   若该本地分支已经存在，先确认无未提交改动，再 `git pull --ff-only`。不要覆盖用户工作树。

2. 记录 A5 型号、CANN/driver/firmware、Python/torch/torch_npu、编译器版本和可用 HBM。历史 A5
   数据来自 CANN 9.2.1；先用目标机实际环境完整构建，不要把本机 beta.1 分离编译当作 A5 构建结果。

3. 构建 `chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize` 四工程，安装后核对
   Python Stable、`libcust_opapi.so`、tiling library、A5 kernel 与构建产物的 SHA。先跑一个小 case 验证
   实际加载路径和 kernel key，再开始批量运行。

4. 精度优先、单设备串行：先跑历史 raw safe gate TND 失败复现，再跑 2 个现有 CT L1 代表配置，随后跑
   新增 K/V/dtype、layout、变长、空序列/GVA/reset 分组。每个公开输出使用相同输入的 DUT、独立 CPU FP64
   和固定 FLA 输出，经 CT 0.6.1 L1 默认阈值比较。混合容差保留为诊断，不能替代 CT。CT CLI 的退出码
   可能在 FAIL 时仍为 0，必须检查 JSON `success`。

5. 当前 SHA 精度稳定后，对 `sow_01`–`sow_27` 执行 27 例正确性回归。使用同一输入哈希、相同调用参数，
   `attn_out` 与 `final_state` 均要通过 CT L1。遇到非有限值、CT 失败、错误路径或挂起时停止性能轮次并先定位。

6. 采集当前版本性能基线，再做优化。每例预热 3 次、正式采样 5 次，沿用历史口径汇总同一次 API 调用
   内所有 device task 时长，包含连续化/转置/辅助任务。记录逐例总时延、Prepare/FwdH/Finalize 或融合任务、
   实际路径、TilingKey、workspace、输入 SHA、OPP SHA 和 CANN 环境。只有同口径数据可与历史 KDA/GDN2 比较。

7. CANNBot 可用时，用 `ops-profiling` 采性能、用 `ascendc-sync-audit` 检查改动流水，并记录 skill 版本、
   原始报告和逐项判断。每轮候选先验证同步/容量，再做 CT，最后测性能；只采用收益大于重复测量波动且
   不损害其他 case 的改动。设备并行只在确认空闲卡且每卡一个 runner 时使用；默认先串行，避免 OOM/断连。

## 5. 可直接使用的提示词

复制 [`A5_HANDOFF_PROMPT.md`](../../../../../tests/atk/chunk_gdn2_fwd/A5_HANDOFF_PROMPT.md) 给 A5 环境中的
Codex/CANNBot。提示词要求先报告构建、正确性和性能基线，再按单变量实验优化；它明确禁止把旧性能记录
当作当前实现的结果。
