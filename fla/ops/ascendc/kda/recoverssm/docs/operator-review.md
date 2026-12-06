# KDA RecoverSSM 融合算子代码检视

## 2026-12-06 · N1–N4 修复复检

`02fb6739` 修复了 N1–N3，N4 的设备表与 workspace 文档已随 `97a47ff1` 修正。本轮按功能、工程结构、DFX 和文档四层复查了分组寻址、逐层契约，以及下列验证入口。

| 编号 | 修复与复验 |
| --- | --- |
| N1 · 分组 head | state 和 correction 按 HV 寻址，K/G 按 `hk = hv // (HV // HK)` 共享。两种卷积布局均验证了 HK/HV=2/4 的 FP32 短前缀、2/6 的 BF16 17-token 跨槽重放。完整写回存储含 stride 间隙，与独立 CPU 标杆逐位一致。HK/HV 为 0/2、2/3、4/2 的输入均触发 161002。 |
| N2 · 可写梯度状态 | Python 把角色和首个违规层号传给 ACLNN V2。initial_state 的非首层和 conv_state 的首层均在执行前返回 161002，诊断包含实际和期望梯度标志，版本计数保持不变。新版 Python 配旧版 V2 时，两个新增描述角色同样在创建 executor 前被拒绝。 |
| N3 · 七张地址及步长表 | ACLNN 与 tiling 共用表名和有效形状。直调 GetWorkspaceSize 对七张表分别注入非法 dtype、非法 shape 和空指针。14 个类型或形状错误返回 161002 并报告表名、实际值和期望值，7 个空指针返回 161001 并报告表名。合法的非连续设备表仍能执行。 |
| N4 · 表与 workspace | 共七张设备输入表，state 和 correction 步长表按需扩展。两种架构的 tiling 用户 workspace 均为 0 B。 |

| 设备 | ATK 精度 | 确定性 | memcheck | 性能用例 | PCW 中位数 | PWC 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 910B3 | 52/52 | 32/32 | 32/32 | 2/2 | 1.2955 ms | 1.7771 ms |
| 950PR | 52/52 | 32/32 | 32/32 | 2/2 | 1.0101 ms | 1.4956 ms |

每台设备的两个性能用例分别采集 20 次融合 kernel 时间，包含 commit 和 compact。msprof 原始列为 `Task Duration(us)`。每台设备的 scanner 日志均记录 32 次启动和 32 次正常结束，错误和告警计数均为 0。另在两台设备上分别通过 42 项定向检查，分组 kernel 直调在两种布局均通过。定向用例和 ATK 生成矩阵均保留在仓库。[定向验证脚本](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/scripts/run_strides.py) · [用例设计](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/test_case_design_report.md)

限定范围的 operator-review 静态扫描为 0 错误、0 告警。以上耗时覆盖 910B3 和 950PR 的冻结典型用例。需求中的 ascend910_93、950DT 同输入原生拼接对照仍待采集。 本轮复核沿用既有分核和流水设计，CANNBot 新版状态记录已核对接口和 CPU 标杆。整算子性能目标尚待上述对照验收。

## 2026-12-06 · R1–R8 修复与四层复检

上一轮的 5 项 P2、3 项 P3 均已修复。复检覆盖当前工作区的公开 Python 入口、Stable、ACLNN V1/V2、tiling、A2/A5 kernel、独立 CPU 标杆、ATK 验收脚本和文档。基点为 `f644f2f9b163`。本轮按 `operator-review` 完成功能、工程结构、DFX 和文档检查。

| 原问题 | 修复和复验 |
| --- | --- |
| R1 · 非法请求改变 CPU 标杆结果 | CPU 独立判断源块、目标块、提交长度、边界哨兵与切点。定向回归在一个批次混入负索引、越界、非法切点及一个有效提交，逐位核对完整状态池和卷积池。[CPU 标杆](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/reference.py) · [设备回归](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/scripts/run_strides.py) |
| R2 · 旧报表被当成本轮报表 | runner 为每次执行原子创建独立目录。回归在相同父目录连续执行两次，首次产出有效 Excel，第二次模拟工具成功退出但没有产出，验收按预期失败。[公共 runner](../../../../../../tests/atk/run_test_cpu.sh) |
| R3 · 扫描日志截断仍可通过 | 检查所选工具、同名 kernel 的启动与正常结束、报表中的用例 ID 和逐行执行及内存检测状态。RecoverSSM 另核对融合 kernel 的完成总次数与所选用例数相等。空日志、孤立或缺失的结束、工具名错误、中途截断、错误行、重复用例和失败的报表行均有回归。扫描器日志本身只提供 kernel 名称与次数。[检查器](../../../../../../tests/atk/common/check_atk_result.py) · [证据归属和日志回归](../../../../../../tests/atk/common/test_check_atk_result.py) |
| R4 · 参数错误绕过 ACLNN | 新增配对的 V2 查询和执行入口，传递逐层元数据；L2 在创建 executor 前校验列表长度、rank、shape、dtype 和设备，报告参数名、实际值及期望值。V1 保留原签名并检查实际张量描述。两条入口的 INT64 请求均得到含 `commit_lens`、INT64、INT32 和 `161002` 的诊断；后续层异构、空列表、CPU 张量、非张量和错误 rank 也有设备回归。InferShape 的空 shape 分支由源码核对。[ACLNN 实现](../op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.cpp) · [接口协议](api.md) |
| R5 · 原位写入元数据缺失 | 两个公开名称均登记 `initial_state`、`conv_state`。在设备上调用一次，两个版本号各递增 1，返回值为 `None`。[注册表](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py) |
| R6 · A2 UB 门槛偏高 | Host 从 kernel 的槽位常量计算预算。含 2048 B 保护空间，A2 准入门槛为 150528 B，A5 为 232448 B。分别使用该资源判据编译并运行边界回归，覆盖门槛前一字节和门槛值。[共享常量](../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h) · [资源边界测试](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/host/tiling_budget_test.cpp) |
| R7 · 多卡调用前提缺失 | API 说明当前线程的设备必须与输入一致，示例使用 `torch.npu.device(device)`。本轮分别在 910B3 的设备 6 和 950PR 的设备 4 执行。[设备与 stream 约定](api.md) |
| R8 · 两份索引漏登 | 仓库算子表登记 `recoverssm`，ATK 表登记公开算子名。签名回归固定十个位置参数、必传的 `conv_state_layout` 关键字和 `None` 返回值。对照 `v26.11.0` 和 v26.9.1 契约，均无已发布同名入口。[算子索引](../../../../../../docs/op_list.md) · [ATK 索引](../../../../../../tests/atk/README.md) |

### CANN 9.3.0 设备结果

| 设备 | 精度 | 确定性 | 内存检测 | 性能采样 | PCW / PWC 融合 kernel 中位数（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910B3 | 52/52 | 32/32 | 32/32 | 2/2 | 1.3061 / 1.7804 |
| 950PR | 52/52 | 32/32 | 32/32 | 2/2 | 1.0042 / 1.4906 |

两台设备的三份用例 JSON 和两份冻结输入 NPZ 的 SHA256 一致。每台设备另通过 34 组公开入口及 ACLNN 定向回归、3 项检查器回归；两种布局的直调 kernel 均与独立 CPU 标杆的完整存储一致（含 stride 间隙）。两份 memcheck 原始日志均有 32 次启动和 32 次正常结束，错误和告警均为 0。性能来自每种布局各 20 条完整 commit + compact 融合 kernel 的 `Task Duration(us)`。完整 ATK 使用的 Stable 库与最终参数名整理后重编的库，其可执行 `.text` 段在同一平台逐字节相同；最终库另跑了 34 组定向回归。原始 Excel、CSV、日志和 SHA256 清单位于算子目录下 `msprof_raw/atk_review_fix_20261206/{910B3,950PR}/`。

### 静态检查及覆盖边界

- 仓内历史 issue 分类 188 条，GitHub 当前已完成 issue 268 条，各映射到 21 条规则，覆盖校验通过。按标题和标签没有 RecoverSSM 专项；按公共规则复核请求跳过、stride 地址、写回等待以及 A2/A5 分核与 UB 准入。[请求与写回](../op_kernel/kda_recoverssm_commit_compact_fused.h)
- 用 Git 跟踪及未忽略的交付文件建立临时目录，运行 `static_review.py --op recoverssm --fail-on-warning` 和调用层、ATK、文档的路径检查，结果为 0 个错误、0 个告警。原工作区同范围产生的 11 个 `STRUCT-ARTIFACT` 均经 `git check-ignore` 确认。全仓无路径限定的 diff 模式在指向仓外的 skill 链接处退出，限定本算子及调用路径的 diff 检查已执行。
- Stable 检查覆盖命名重载及参数数量。仓库 40 个适配签名核对通过，本算子的两处 ACLNN 转发与头文件一致。Stable 检查器回归共 54 项，53 项通过，1 项因本地未构建生成的哈希模块而跳过；双平台实际重新构建并加载了 Stable 库。
- 本轮 ATK 精度使用独立 CPU 标杆。历史 17-token 混合精度舍入问题仍单独跟踪，本轮未取得对应的冻结设备标杆输出。

## 上一轮双平台 ATK 修复后复检（修复前记录）

检视对象为基点 `f644f2f9b163` 上的当前工作区，包括未跟踪的算子和 ATK 源码。按 `operator-review` 检视公开 Python 入口、Stable、ACLNN、tiling、A2/A5 kernel、ATK 验收和文档。当时记录了 **5 项 P2、3 项 P3**，本轮复验见上。910B3 补跑了定向用例，950PR 核查上一轮完整验收的本地原始记录。

### R1 · P2 · CPU 标杆与设备对非法请求的处理不同

【review】

- 问题分类为测试问题，精度级别 lv1，细粒度根因为索引/计数。
- 位置在 `tests/atk/kda_recoverssm_commit_compact_fused/reference.py:35` 的请求循环和 `op_kernel/kda_recoverssm_commit_compact_fused.h:165` 的 `ValidRequest`。API 约定设备逐条跳过非法请求。CPU 只跳过零步请求，随后直接按 Python 索引读取源块并写回目标块。（额外发现）
- 910B3 使用 FP32、PCW、两块、单层单头、`T=S=W=1`，两个状态块初值为 7 和 13，卷积块为 11 和 19，最终目标为块 0。`src=-1` 时设备保持 7、11，CPU 得到 13、19。`src=2` 时设备同样保持原值，CPU 抛出 `IndexError`。
- 建议在独立 CPU 标杆按文档逐项判定源块、目标块、提交长度、边界哨兵和切点。增加一个混合批次，让有效请求正常提交，并逐位断言非法请求涉及的池保持原值。

### R2 · P2 · 复用输出目录时，旧 Excel 能通过本轮验收

【review】

- 问题分类为测试问题，精度级别 lv0，细粒度根因为结果归属。位置在 `tests/atk/run_test_cpu.sh:356`、`tests/atk/common/check_atk_result.py:30` 和 `:224`。
- 默认目录可跨运行复用，检查器按修改时间取匹配的报告。`--require-report` 只要求目录中存在一份报告。当本轮 ATK 返回成功却未产出 Excel，上轮文件会被当成本轮结果。对应历史规则 TEST-COVERAGE 和公共 runner 误判 [#365](https://github.com/flashserve/flash-linear-attention-npu/issues/365)。
- 隔离复现只放入上一轮的真实 `perf.xlsx`，把修改时间设为 2020 年，未执行性能用例。当前检查器以 `--require-report` 返回 0 并报告 2/2 通过。
- 建议为每次运行建立独立子目录，将本次目录交给四阶段检查器，或从 ATK 获取本次确切的报告路径。回归应先运行成功一次，再在相同输出根目录模拟第二轮未产出报告，断言第二轮失败。

### R3 · P2 · 扫描器日志中断仍有机会通过看护

【review】

- 问题分类为测试问题，精度级别 lv0，细粒度根因为扫描完整性。位置在 `tests/atk/run_test_cpu.sh:440`、`:452` 和 `tests/atk/common/check_atk_result.py:237`。
- 原始日志只检查非空和指定的错误前缀。扫描器已启动但缺少结束记录时，脚本不会识别该缺口。若 Excel 已标记通过，整个检查仍可能通过。（额外发现）
- 取真机日志的第一条融合 kernel 启动记录，保留 1 次启动、0 次结束，单独执行现有 Bash 日志判据，退出码为 0。同目录放入真实通过的内存 Excel，检查器也返回 0。已归档的 A2 和 A5 日志分别具备完整的 32 对记录。
- 建议按所选工具匹配本次扫描的启动、结束与最终状态，再对照实际执行的用例及预期 kernel 发射。为单 kernel 的本算子覆盖空日志、仅有启动、用例中途截断和 32 例完整成功四种情况。

### R4 · P2 · Python 提前拦截参数，错误绕过 ACLNN 结构化报告

【review】

- 问题分类为编码红线问题，精度级别 lv1，细粒度根因为错误上报。位置在 `torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py:720`、`:733`、`:774` 和 `op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:129`。
- 合法元数据中仅将 `commit_lens` 改为 INT64，910B3 的公开入口立即抛出 `ValueError`，消息笼统指向五个请求数组，缺少具体参数名、实际 dtype 和 ACLNN 状态。tiling 的同一约束使用参数名，却只报告期望值。公开路径还自行检查 shape、dtype 和列表。算子 API 第 195 行记录了部分 Python 异常，仓库适配规则要求公开约束由 ACLNN/L2 或 tiling 拦截。映射 DFX-VALIDATION、DFX-MESSAGE。
- shape 推导也有诊断缺口。在 `op_host/kda_recoverssm_commit_compact_fused_infershape.cpp:11`，任一必需的输入或输出 shape 指针为空时直接返回 `GRAPH_FAILED`，调用方看不到缺失的是哪个参数。该分支通过源码核对。
- 建议先统一可由 descriptor 表达的请求数组、缓存及首层约束，结构化报告指出具体参数、实参与期望值，并给 shape 推导失败补上参数和阶段。逐层列表的约束应在丢失描述符前设计可校验的传递方式。保留 Python、dispatcher 两条负向回归，共同断言参数名、实际 dtype 和约定状态码。

### R5 · P2 · 公开原位写入元数据缺少本算子

【review】

- 问题分类为兼容性问题，精度级别 lv1，细粒度根因为原位接口契约。位置在 `torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py:84`、`_stable.py:799` 和 `_stable.py:2442`。
- 入口对两组张量手动递增版本并标记为自行处理原位契约。910B3 运行包中，按注册名查询 `MUTATED_ARGUMENTS` 得到 `None`。依赖公开元数据的工具无法识别 `initial_state` 和 `conv_state` 会被修改。（额外发现）
- 建议在注册表中声明两个参数，保留已有版本号处理。回归同时断言元数据和一次真实调用后两组张量的版本改变量，防止重复递增。

### R6 · P3 · A2 的 UB 准入门槛比文档预算多 10,240 B

【review】

- 问题分类为 cleancode，精度级别 lv3，细粒度根因为内存容量/超限。位置在 `op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:146`、`op_kernel/kda_recoverssm_commit_compact_fused.h:56` 和 `docs/design.md:213`。
- 逐槽求和得到 A2 每 AIV 148,480 B，文档另留 2,048 B guard。Host 以 158,720 B 加同一 guard 计算门槛。若资源描述给出 150,528 至 160,767 B，当前分支会拒绝。910B3 实机已通过，影响由门槛算术推导。（额外发现）
- 建议从相同的槽容量常量计算门槛。如另有 10,240 B 的平台预留，须单独命名并在设计说明用途。在 tiling 资源桩校验门槛减一和恰好等于门槛两种场景。

### R7 · P3 · 算子 API 缺少多卡调用的当前设备前提

【review】

- 问题分类为 cleancode，精度级别 lv1，细粒度根因为文档约束。位置在 `docs/api.md:152`、`:191` 及 `torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py:281`、`:798`。
- 独立阅读算子 API 只会看到“所有张量使用同一设备”。实际取 stream 时读取线程当前设备，公共架构文档第 343–346 行要求调用方在调用前设置同一卡。若调用线程当前卡和所有张量所在卡不同，两项输入会描述不同设备。现有定向脚本先设置设备，未触发此场景。（额外发现）
- 建议在算子入口示例中给出设备作用域，并在多卡使用说明中链接[公共设备约定](../../../../../../docs/architecture/torch-npu-decoupled-architecture.md)。该约定已明确，可沿用现有运行时实现。

### R8 · P3 · 算子与 ATK 总索引缺项

【review】

- 问题分类为 cleancode，精度级别 lv1，细粒度根因为工程结构。位置在 `docs/op_list.md:40`、`tests/atk/README.md:275`，对照公开导出 `torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py:70`。
- 公开入口、算子 README、ATK 验收资产均已存在，两个总表均查不到该条目。按名执行可以到达实现，按索引寻找接口、测试或派生契约清单会漏掉它。（额外发现）
- 建议在 KDA 分类登记入口、算子文档和对应 ATK 目录，校验链接可达，并使后续版本的公开接口快照包含该新入口。

### 扫描依据与复验边界

- 仓内 issue 快照 188 条，另按 GitHub 已完成 issue 分页取回 268 条并校验唯一编号，两份均通过 `check_issue_coverage.py`、映射 21 条规则。按标题和标签检索没有 RecoverSSM 专项。分核、事件、状态、dtype、步长和精度规则分别核对了 `Process:78`、`ReplayHead:519`、`ReadRequest:282`、`StoreState:343` 和 `TransferVector:210`。公开 ABI 对照本地发布标签 `v26.11.0` 及 `v26.9.1` 契约，均无旧版同名入口。当前签名为 10 个张量或列表参数和 1 个必传关键字，返回 `None`。Stable 覆盖检查命中，按本仓 ACLNN 头文件核对 1 个调用点、0 处不匹配。
- 限定范围的 `static_review.py` 选中目标算子 1 个，报告 11 个 `STRUCT-ARTIFACT`、0 个 warning。11 个路径逐一通过 `git check-ignore`。全仓 diff 扫描在仓外 skill 符号链接处退出，四层结论依据算子及其调用与测试路径。
- 复核了两端新构建的 kernel 头文件摘要、四份 Excel 和扫描器原始日志。每台设备精度 52/52、确定性 32/32、内存 32/32、性能采样 2/2。两份原始内存日志均为 32 次启动、32 次正常结束、0 错误、0 告警。间接分配只在扫描时按实际 storage 登记，流同步后撤销。A2 的 `ResetMask()` 位于工作循环退出后，覆盖空请求路径。另在 910B3 用逐元素变化的状态做单步恒等递推，FP32 和 BF16 各 16,384 个目标元素均与输入值相等。本轮的定向用例未覆盖历史记录中尚待验收的 17-token 混合精度边界。[双平台验收记录](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md#a2-与-a5-内存诊断及复测)

## 2026-12-05 初检及历史复验

2026-12-05，检视 `kda_recoverssm_commit_compact_fused` 当前工作区实现。Git 基点为 `f644f2f9b163`，包含本地未提交和未跟踪实现。范围包括 Python 入口、Stable ABI、ACLNN L2/L0、host tiling、A2/A3 与 A5 kernel、测试和文档。

**初检结论（修复前）**：先修复两处静默错误，再做发布验收。初检有 2 项 P1、7 项 P2、1 项 P3。两项 P1 均在 950PR 的公开 Python 入口复现；紧密输入的原 baseline 通过。共用实现已静态覆盖 A2/A3，本轮设备复验使用 950PR、CANN 9.3.0。

### 2026-12-05 Ascend C 算子复检

本轮复检发现的 1 项 P2 和 1 项 P3 均已修复。使用 Ascend950PR 设备 4 和 CANN 9.3.0 重新编译 ACLNN，在独立测试包中运行公开入口和 ACLNN 回归。

| 优先级、分类与依据 | 原问题 | 修复 | 复验 |
| --- | --- | --- | --- |
| P2 · 兼容性问题 · lv1 · 参数异常契约 | 公开入口曾提前抛出 `ValueError`，调用方按文档捕获 `RuntimeError` 时会遗漏非法布局。 | [Python 适配器](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py) 将未知布局编码为 `-1`。[ACLNN L2](../op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.cpp) 在解释轴序前校验布局码，报告 `conv_state_layout`、实际码和两个合法值。缓存容量也交由 L2 检查。[参数与异常](api.md#6-支持范围与异常) | 950PR 上公开入口传未知布局、直接下发布局码 `7` 均得到 `RuntimeError`，包含 `161002`、参数名、实际码及合法值。`S=9、W=8` 命中 `dimensions`。包含原有 29 项在内，[定向回归](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/scripts/run_strides.py) 共 32/32 通过。 |
| P3 · cleancode · lv1 · 验证记录使用机器路径 | V07 的两个根目录字段曾含测试账号和临时路径。 | [V07 清单](validation/a5/V07.json) 改用归档名、相对成员路径和 SHA256 定位证据。 | 核对归档及两份原始 CSV 的 SHA256。两次采集共 60 条融合算子耗时与清单逐项相同，精度计数及各文件原有摘要保留。 |

**复检依据**

- 已核对 [V07](validation/a5/V07.md) 记录的 3 份 kernel 源文件，SHA256 全部匹配。A5 的 FP32 状态分支使用定制指数和融合乘加，BF16 状态分支使用原生指数以及分开的乘法和加法。六组 FP32 精度结果取自 V07，32 项接口与步长回归使用本次修复的 ACLNN。
- 仓内 issue 快照覆盖 188 条已完成 issue、21 条规则。另以 GitHub 只读分页查询重新生成临时分类，覆盖 268 条已完成 issue、21 条规则，按标题和标签未发现 RecoverSSM 专项。限定算子目录、host、kernel、API 和设计的静态扫描选中 1 个算子，报 11 个本地生成物、0 个 warning，11 个文件均命中 Git 忽略规则。全仓 `--diff-base origin/main` 检查在解析仓库外的 skill 符号链接时退出，本轮结论限于上述算子范围。

## 修复与复验（2026-12-05）

下表对应下文原始检视意见的编号。公开 Python 参数和 ACLNN 参数顺序沿用初检基线。第 3 项按确认后的分段规则重新验收；后文初检记录保留当时的口径。

| 意见 | 修复与证据 |
| --- | --- |
| 1、2 | 每层 state 和 correction 支持独立四轴步长，conv 支持独立三轴，K/G 分别读取五轴，五个请求向量及七张内部表按各自视图寻址。A5 下一任务预取读取下一层布局。950PR 公开接口与 ACLNN 共 29 项定向回归通过，覆盖非零 storage offset、跨层不同步长、转置、切片、只读广播、超过 AIV 数的任务、填充区与可写别名。910B3 直调分别实例化 FP32、全 BF16，两个布局共 4 组完整 backing storage 对照通过。 |
| 3 | 950PR 的 A5 指数近似和融合乘加修复已通过六组 FP32 状态用例复验。全 BF16 典型用例及 17-token 混合精度的最终验收仍待完成。[A5 复验记录](validation/a5/V07.md)。此前按[现行分段容差](api.md#7-标杆与精度)在 950PR / CANN 9.3.0 使用同一 CPU 标杆和冻结输入复测。128 层典型用例的 FP32 PCW/PWC 各有 5 个状态元素超差，最大绝对误差均为 1.49011612e-7；BF16 分别有 1310/1984 个超差，最大绝对误差均为 0.0009765625。两种精度的卷积池及未写状态块均逐位一致。17-token 回归在 16 个模式中通过 12 个，模式 1、5、9、13 仍超差。原统一容差下的典型计数为 FP32 0/0、BF16 1192/1805。 |
| 4、5 | S=0 在 PCW/PWC 均原位保持状态。非空 K/G 的共享存储和 128 元素起点偏移在 ACLNN L2 统一检查。非共享缓存经 dispatcher 返回 161002，原因包含 k/g、实际偏移与 shared=false。 |
| 6 | L0 视图创建与 AiCore launcher 均有阶段化结构化报告，L2 向调用方透传实际错误码。L2 检查两个原位输出与输入的存储、offset、dtype、shape 和 stride。 |
| 7 | 已接入 [ATK 测试目录](../../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md)。950PR 精度 52/52、确定性 32/32、内存检查 32/32。另执行两个模型性能 case 和四组既有 Verify+Group Commit。ATK 精度样例使用可精确表示的值定位寻址错误；原始浮点模型和独立舍入回归分别执行。 |
| 8、9、10 | 已补算子 README 和参考链接。工作树保留原始采集，按算子 .gitignore 排除本地 profiler 输出、缓存和压缩包。V06 记录交换归档名和校验值。按 Git 提交范围复检选中 1 个算子，0 error、0 warning。包含历史原始数据的本地目录仍会报 7 项产物。设计已注明全空请求在设备端跳过写入。 |

## 可核对的实测证据

| 950PR 试验 | 输入及对照 | 结果 |
| --- | --- | --- |
| 状态块步长 | 原 baseline：D=2、P=3、H=4、K=V=128，源块 [1,2]、提交长度 [2,8]。加倍每层底层块数，取偶数块作为逻辑视图，奇数块填 0.7。与同一设备的紧密输入对照。 | 调用返回，最大状态绝对误差 0.5857541，填充区 131072 个元素被改写。 |
| 请求数组步长 | 同一 baseline，仅将 `commit_lens` 换成逻辑值相同、stride=2 的 INT32 视图。 | 最大状态绝对误差 0.4166415，卷积结果也不相等。 |
| 空缓存 | 标准空 correction 和 packed K/G，S=0，两请求的提交长度全为 0。 | Python 在 correction 步长检查处抛出 ValueError。 |
| 两入口一致性 | K 与 G 分别来自两个内容相同的 packed 缓存。沿用正常 wrapper 生成的其他实参，经 Stable dispatcher 进入实际 ACLNN。 | 底层入口接受，输出通过 CPU 对照；Python 源码的共享地址检查拒绝此输入。 |
| 长序列、混合 dtype | Torch CPU seed 23；D=1、P=3、H=2、K=V=128、S=T=17、C=7、W=20；源及最终块为 1，第 8 步写边界块 2。按 state、correction、packed K/G、conv 的先后次序取 `randn * 0.025`，对 key 沿 K 归一化，gate 取负绝对值。每种组合先转换输入 dtype，再以相同输入独立执行 CPU FP32 replay。偶数模式 PWC，奇数模式 PCW。 | 16 个 dtype 组合卷积逐位通过；12 个模式状态通过文档阈值，模式 1、5、9、13 存在超差。FP64 复核及写回前 FP32 数值见第 3 项。 |

表中的模式编码依次以 1、2、4、8 表示 state、correction、K/G、conv 使用 BF16，其余张量使用 FP32。这组长序列测试覆盖 16 个 dtype 组合，每个组合测试一种卷积布局。

## 检视意见

位置默认相对于算子目录。`_stable.py` 指仓库 [Python 适配器](../../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py)，主 kernel 头指 [CommitKernel 实现](../op_kernel/kda_recoverssm_commit_compact_fused.h)。各项按根因合并；“额外发现”表示没有本算子专属的历史问题单与之对应。

### 1. P1 状态池块步长被忽略，写进了填充区

【review】

- 问题分类：编码红线问题
- 精度级别：lv1
- 细粒度根因：越界/地址偏移
- 位置：`_stable.py:763` 检查三个内轴；`op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:167` 固化 `H*128*128`；`op_kernel/kda_recoverssm_commit_compact_fused.h:164` 以该值寻址。
- 问题：Python 检查能放过 `stride(0) != H*V*K` 的层视图。设计文档第 40 行允许各层块步长不同，API 文档第 41 行又规定 state 块必须紧密。两种约定均无法解释当前行为。（额外发现）
- 可能导致的结果：950PR baseline 的每层视图取 `backing[::2]`，实际块步长 131072，紧密值 65536。调用返回成功，完整状态池最大绝对误差 0.5857541，两个层的填充区共 131072 个 FP32 元素被改写。
- 建议的修改方法：按设计从每层描述符保存 state 的 P 轴步长，普通寻址和下一任务预取使用同一张步长表。若选择仅支持紧密块，统一两份契约，在能看见逐层描述符的入口逐层拒绝该输入。回归断言逻辑状态与全部填充字节。

### 2. P1 五个请求数组按连续内存读取

【review】

- 问题分类：编码红线问题
- 精度级别：lv0
- 细粒度根因：索引/计数
- 位置：`_stable.py:793`，`op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:136`，`op_kernel/kda_recoverssm_commit_compact_fused.h:193` 的 `commitLens_.GetValue(request)` 以及第 195–198 行。
- 问题：入口只检查 rank、dtype、长度，设备侧对所有请求张量均使用单位步长。公开约束允许一维视图。（额外发现）
- 可能导致的结果：仅将 baseline 的 `commit_lens=[2,8]` 改为 `[2,0,8,0][::2]`，逻辑值不变。950PR 返回成功，第二个请求实际读到 0；最终 KDA 最大绝对误差 0.4166415，卷积池也与连续输入不同。
- 建议的修改方法：在 ACLNN 归一化这五个小数组为连续视图或将实际步长交给 kernel。逐个轮换非连续的请求数组，覆盖有边界和无边界两种路径。

### 3. P2 BF16 快照在舍入边界超过公开精度阈值

【review】

- 问题分类：测试问题
- 精度级别：lv1
- 细粒度根因：累加顺序/舍入
- 位置：`docs/api.md:204` 的逐元素阈值；`op_kernel/arch35/kda_recoverssm_replay.h:19`、第 29–36 行的 FP32 递推；`op_kernel/kda_recoverssm_commit_compact_fused.h:273` 的 BF16 写回。
- 问题：使用归一化 key、非正 log-decay 和同一份缓存做 17 步重放，16 个 dtype 组合中模式 1、5、9、13 超过 `2^-14*(1+abs(expected))`。共同条件为 state=BF16、correction=FP32。卷积 16/16 逐位相等。现有组提交验证脚本第 49 行采用端到端 `3e-3` 容差，独立的严格 replay 约束需要单独断言。（额外发现）
- 可能导致的结果：模式 1，最终块 1、head 1、行 0、列 15：CPU FP64 为 −0.03601073582580553，CPU FP32 为 −0.0360107384622097，NPU FP32 为 −0.0360107421875。CPU/NPU 的 BF16 写回分别为 −0.035888671875 和 −0.0361328125，差一个 BF16 ULP（0.000244140625）。NPU FP32 值按最近偶数舍入恰好得到实测值。证据定位到舍入边界，尚不足以归因于某条 Exp 或 Mul 指令。
- 建议的修改方法：将此输入冻结为独立 CPU replay 回归，分别记录写回前 FP32 误差与写回后 BF16 ULP。若维持当前阈值，定位递推差异并复验；如精度契约要允许相邻 BF16 值，按接口/标杆评审明确数值口径。

### 4. P2 常规构造的 S=0 空缓存被拒绝

【review】

- 问题分类：编码红线问题
- 精度级别：lv1
- 细粒度根因：shape/校验缺失
- 位置：`_stable.py:765` 的 `correction_tensor.stride(1) != cache_tokens * value_dim`，对照 `docs/api.md:45` 和 `op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:39`。
- 问题：合法的零容量缓存没有元素可读，PyTorch 仍可为它保留非零 head stride。wrapper 对这个空轴套用了非空缓存的步长等式。（额外发现）
- 可能导致的结果：950PR 上，五个请求数组合法，`commit_lens` 全零。标准 `torch.empty((3,4,0,128))` 的 stride 是 `(512,128,128,1)`，调用在入队前抛出 `ValueError: correction layers must have dense [P,H,S,V] blocks`。
- 建议的修改方法：给空缓存定义独立的校验路径，保留设备、dtype、形状约束，跳过无实际寻址的步长限制。增加公开 Python 和 ACLNN 的空缓存用例，断言两个状态池逐位保持。

### 5. P2 K/G 共享存储条件仅由 Python 拦截

【review】

- 问题分类：编码红线问题
- 精度级别：lv1
- 细粒度根因：shape/校验缺失
- 位置：`_stable.py:779`–791，`op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:36` 的 `PackedKgStride` 和 `op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.cpp:46`。
- 问题：Python 对地址差、dtype、布局等自行抛错。ACLNN/tiling 对 K/G 检查形状与步长，但没有落实公开的同一缓存、相距 K 个元素的约束。（额外发现）
- 可能导致的结果：950PR 上将 g 换成另一份相同内容的 packed 缓存视图，经内部 dispatcher 进入同一个 ACLNN，调用成功且结果与参考相符。公开 Python 会因两者首地址差不符而拒绝。相同的越约输入得到两种结果。
- 建议的修改方法：将可由 descriptor 判断的约束统一放到 ACLNN L2 并结构化报错；逐层列表若需要保留元数据，应在适配到地址表之前设计可校验的表示。使用 Python、C++ 两个入口断言同一约束。

### 6. P2 ACLNN 下发失败时丢失阶段与实际状态码

【review】

- 问题分类：编码红线问题
- 精度级别：lv0
- 细粒度根因：错误上报
- 位置：`op_host/op_api/kda_recoverssm_commit_compact_fused.cpp:60`、69；`op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.cpp:60`、71。
- 问题：L0 对 `ADD_TO_LAUNCHER_LIST_AICORE` 的失败只用 `OP_LOGE_WITHOUT_REPORT`，返回空输出。L2 又将其折叠成 `ACLNN_ERR_INNER_NULLPTR`。同类日志还在 L0 第 37、42、55 行，L2 第 43、49 行的参数报告也没有指出具体实参和值。
- 可能导致的结果：调用方无法从该失败分支的结构化报告区分参数、视图创建和 launcher 故障，统一的内部空指针码无法还原 `ret`。
- 建议的修改方法：按阶段保留真实失败原因，用 `op_common/log/log.h` 的结构化宏记录参数名、实际和期望值。负向用例须共同断言错误码和消息。

### 7. P2 缺少仓内可执行的 ATK 交付

【review】

- 问题分类：测试问题
- 精度级别：lv1
- 细粒度根因：测试覆盖
- 位置：`verify_group_commit/prepare_inputs.py:59`、`verify_group_commit/run_cases.py:49`、仓库 `tests/atk/README.md:7`。
- 问题：独立脚本能够跑四组既有输入，仓库 `tests/atk/` 中按目录名和公开算子名均未找到对应的 reference、executor、用例 YAML 和三份验收 JSON。
- 可能导致的结果：仓库 ATK 无法直接回归本报告中的非连续输入、空缓存、BF16 舍入边界或参数级 DFX。四组 baseline 数据也不能替代跨平台的完整矩阵。
- 建议的修改方法：按仓内 ATK 工程样例接入独立 CPU 标杆和公开入口，将本次失败输入列为带精确断言的用例，分别覆盖精度、非法参数与内存看护。保留原有冻结输入。

### 8. P2 缺少根 README，按算子名运行检视会漏扫整个算子

【review】

- 问题分类：cleancode
- 精度级别：lv1
- 细粒度根因：工程结构
- 位置：`CMakeLists.txt:1` 所在目录缺少 `README.md`；`docs/agents/skills/operator-review/scripts/static_review.py:289` 由 README 枚举算子。
- 问题：`static_review.py --op recoverssm` 实际返回空的 `selected_operators` 和 0 告警；显式指定 host、kernel 和文档路径才扫描到本算子。
- 可能导致的结果：按算子名执行门禁时，即使未扫描任何源码也会显示零告警。
- 建议的修改方法：补算子根 README 并登记公开入口，在按名检视中断言选中目标数为 1。

### 9. P2 源码交付与本地采集材料混放

【review】

- 问题分类：cleancode
- 精度级别：lv1
- 细粒度根因：交付资产边界
- 位置：`docs/validation/a5/V06.md:16` 与 `docs/validation/a2/V02.md:18`，以及算子目录中的 `msprof_raw/`、`__pycache__/`。
- 问题：验证文档引用用户级测试目录，当前工作区的源码旁含原始 profiler 目录、输出和 Python 缓存。该算子目录当前未被 Git 跟踪。
- 可能导致的结果：若整目录提交或分发，会连带调试信息及大文件；现在看到的本地数据不能视作已经进入发布包。
- 建议的修改方法：保留用户要求保存的原始采集，在发布材料中使用可共享的归档与校验值，公开示例使用相对路径，并为源码提交设置明确的产物排除范围。

### 10. P3 全空请求的启动行为与设计不一致

【review】

- 问题分类：cleancode
- 精度级别：lv1
- 细粒度根因：文档契约
- 位置：`docs/design.md:124` 写明全空时跳过 kernel 启动；`op_host/kda_recoverssm_commit_compact_fused_tiling.cpp:153`、`op_kernel/kda_recoverssm_commit_compact_fused.cpp:23`、主 kernel 头第 193–194 行。
- 问题：实际任务数由 D×B 决定。D、B 都大于零时，设备收到任务后才逐请求读取 `commit_lens` 并跳过空请求。（额外发现）
- 可能导致的结果：全零提交长度仍会入队；输出语义是保持原值。依照文档估算空批耗时或发射次数会失准。
- 建议的修改方法：将设计说明更新为设备端跳过空请求。若确需免发射，应由已有 host 侧全空信息触发，避免为判空额外同步设备数据。

## 白盒核对

| 核对项 | 代码位置及判断依据 |
| --- | --- |
| 分核与边界 | host tiling 第 148–183 行选择 DAV_2201 / DAV_3510 并设置 blockDim。主 kernel 头第 69–128 行分派 (层,请求)；A2/A3 两个 AIV 各负责 64 行，A5 单个 AIV 负责 128 行。PWC 小窗口由 lane 0 搬运，第 558–573 行。单请求边界合法性在第 147–158 行判断，跨请求读写集合互斥由调用方保证。 |
| 内存 | 主 kernel 头第 56–66 行分配两个 state 槽、一个快照槽、两套 K/G/correction 槽、scratch 和卷积槽。按代码合计 A2/A3 为 147456 B、A5 为 229376 B，卷积各占 4096 B；tiling 第 157–159 行按各平台门槛加 guard，第 181 行将用户 workspace 设为 0。状态池块寻址与请求数组寻址分别见第 1、2 项。 |
| 流水、精度与确定性 | 主 kernel 头第 394–435 行的短 head 快路在复用 live 槽前等待 MTE3→MTE2；第 438–486 行覆盖多批 token，V→MTE2 保护下一次复用；第 601–625 行的双目标密集卷积先加载源窗口再写。A5 向量计算在 arch35 replay 第 15–36 行。本次普通运行和数值对照不能代替跨核 racecheck。 |
| 公开接口兼容性 | 比对最近本地发布标签 `v26.11.0`（`fcfff860756f`）的 Python、Stable、旧调用路径与仓库 `v26.9.1` 契约，未找到此算子的旧公开入口。当前导出 10 个可按位置传入的必填参数及 1 个必填关键字 `conv_state_layout`，返回 None。此前工作区存在的显式 K/G 块步长未计为已发布 ABI。 |
| 构建与追溯 | host CMake 第 8–11 行、`op_kernel/recoverssm.cpp`、首选编译单元和 Stable 注册逐项核对。Stable 覆盖检查命中本算子，ACLNN ABI 工具检查 1 个调用点且无不匹配。上一轮 950PR 的过滤构建、逐字节 K/G 填充测试记录见 [验证文档](validation.md)。 |

## 检视工具与覆盖边界

- 仓库自带的 issue 快照覆盖 188 条已完成记录、21 项规则。另用 GitHub 只读查询分页读取本次可见的 267 条已完成 issue，在临时目录用同一套 `classify/build_catalog` 规则生成分类并运行 `check_issue_coverage.py`，267 条均通过。按公开名、目录名及 RecoverSSM 拼写查标题和标签，无算子专属条目。适用的共性规则包括 FUNC-STATE、FUNC-DTYPE-FORMAT、FUNC-MEMORY、FUNC-SHAPE、FUNC-SYNC、FUNC-PRECISION、DFX、工程、测试和文档规则。
- 以显式路径运行 `static_review.py --op recoverssm --op kda_recoverssm_commit_compact_fused --path <算子>/op_host --path <算子>/op_kernel --path <算子>/docs/api.md --path <算子>/docs/design.md`，实际选中本算子，得到 21 个 error、0 个 warning。其中 7 个是 DFX（6 处 WITHOUT_REPORT、1 处重叠的 launcher 报告规则），6 个是失效文档链接，8 个是结构项（1 个缺失 README、7 个本地产物）。代码检视还覆盖了规则脚本不会检查的实际数值和 Python 适配行为。
- 全仓 `--diff-base origin/main` 扫描在解析仓库外的技能符号链接时抛出 `ValueError`，没有形成全仓结论。本报告使用显式限定范围的检查。A2/A3 的本轮证据限于源码与既有记录，本轮未运行 sanitizer。
