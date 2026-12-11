# GDN2 开发期验证记录

记录日期：2026-11-18（Asia/Shanghai）。本文件记录实际运行结果和剩余阶段，不作为设备验收声明。

2026-11-18 用户确认“以ct工具为准”：本任务精度 PASS/FAIL 采用 **CT0.6.1 L1 双标杆**，
CPU FP64 为 gt、固定 FLA 设备结果为 bench、AscendC 为 test。本文此前保留的混合容差继续
输出诊断数据，不能作为否决标准；它们是开发者临时值，不来自项目书或 CT 默认阈值。
此用户要求优先于仓库通用流程关于混合容差作为唯一判据的规定。不升级 CT，不修改 L1 默认阈值。

首个 FP16/D128 融合完整前向的11项 CT L1 均通过。按临时混合容差，final_state/h 分别
2/3个元素超限，同一输入的固定 FLA 也分别有1/2个元素超限，
详见[保留的旧判据失败报告](evidence/forward_fused_fp16_mixed_failure_20261118.json)与
[阈值对照诊断](evidence/fp16_state_tolerance_diagnosis_20261118.json)。
[局部状态检查](evidence/fp16_local_state_20261118.json)从实际 Prepare/H/v_new 边界输入
核对两个消费者，final_state 最大差 2.98e-8；这是定位证据，不替代完整独立双标杆。

BF16 融合四布局44项与 Stable 两路22项通过；
[msprof 选路证据](evidence/route_dispatch_20261118.json)确认融合一次核心 launch、组合三次核心
launch，辅助转置另计。此处没有用首次调用耗时或单次采样声明性能目标达标。

D64 BF16 增量：五例 S0→S7 的35次截止运行全部通过（[摘要](evidence/prepare_bf16_d64_stages_20261118.json)），
stop=7/8 的60项输出逐位一致（[报告](evidence/prepare_bf16_d64_normal_vs_trace_20261118.json)）。
S1 trace 的同核复用同步问题已按相同输入修复并留存失败数据（[前后对照](evidence/d64_trace_reuse_fix_20261118.json)）。
固定 FLA 新采集 D64/H2/长度[1,64,65]/state_v_first 输入；Prepare 七项与 C++ 融合四布局44项
CT L1 通过，分别见[Prepare](evidence/prepare_bf16_d64_fixed_fla_20261118.json)和[完整前向](evidence/forward_bf16_d64_20261118.json)。
BF16/FP16、D64/D128的Stable已放行并通过代表矩阵；A2/A5交叉构建通过，A5实机待用户验证。

新增raw-g标杆覆盖已执行：固定 FLA 的 `chunk_gdn2_fwd` 本身支持 `use_gate_in_kernel`、
A_log/dt_bias 与 lower_bound；参考执行器增加 activated/softplus/safe 三种输入生成模式，
直接调用原始 FLA 激活路径，不在 CPU adapter 中代算激活。raw-g 值域沿现有局部检查使用
N(-2,0.3)、A_log=N(-1,0.1)、dt_bias=N(0,0.05)，两门仍为[0,1]。
softplus/safe×BF16/FP16×D64/D128共8例/88项CT L1通过；另有两例无初始状态22项通过。

## 平台补齐与myenv迁移（2026-11-18）

A2、A5以及当前A3四工程包均构建成功：
[A2包审计](evidence/a2_cross_build_20261118.json)、
[A5包审计](evidence/a5_cross_build_20261118.json)、
[A3当前包审计](evidence/a3_myenv_build_20261118.json)。A2复用arch22，A5移植FP32 Cube搬运并
共用GDN2 Vector数学；详细静态资源核对见[平台资源](evidence/platform_resource_review_20261118.json)。
A5首轮编译的3101/3510配置缺失通过仓库自有compat头修复，失败日志保留在/tmp，未改第三方文件。
受影响的ChunkFwdH与KDA Finalize入口各增加一个兼容头include，不改其数学或ABI。

S6新增生命周期保护：将MTE3_V通知移动到QGscaled/QG/KG全部输出读取之后，保证下一D64任务
Vector清零不能覆盖尚未被MTE3读完的私有Q/K。这是审查发现的潜在边，不将其写成已观测普通前向失败。
通知/等待数量不变，当前myenv重建后的31例/341项代表矩阵CT L1全部通过；D64同核复用回归另行归档。

myenv原fla_npu1.0.0整体备份到runs/myenv_migration_20261118；首次新安装发现85个旧OPP内核残留，
已在卸载新wheel后将残留完整移动到备份目录，再安装当前wheel和本轮A3 run包。
清洁安装后opapi与6个目标内核全部与构建产物一致。首例BF16/D128/BNSD的11项CT L1通过；
当前使用[可复用测试入口](../../../../../tests/atk/chunk_gdn2_fwd/dev/run_platform_matrix.py)进行完整代表矩阵复测。
参考输入/固定FLA结果已打包26 MiB，保留全部文件SHA256，供A5独立复测。

## 1. 当前阶段

| 阶段 | 当前状态 | 证据或缺口 |
| --- | --- | --- |
| 01 接口确认 | 主要要求已由用户确认；接口草案已落盘 | [api.md](api.md)；状态 alias、空序列、两门 dtype 等剩余边界需要收敛 |
| 02 标杆生成 | 768 组 CPU 对照、4 个固定 FLA Triton Ascend 参考 case 与 CPU 候选 CT 检查完成 | [CPU 检查](evidence/cpu_gate_dtype_matrix_20261117.json)、[四例摘要](evidence/reference_matrix_20261117/summary.json)；仍待完整分支与正式CT验收；混合容差仅诊断 |
| 03 方案设计 | 已固化当前正确性优先实现设计，R01 例外由用户确认 | [design.md](design.md)、[资源核算](evidence/design_resources_20261118.json)；Stage 改动按设计逐步验证 |
| 04 算子开发 | A3 BF16/FP16、D64/D128融合及BF16/D128三算子已跑通，Stable31例/341项通过；A2/A5交叉构建通过 | 此前代表矩阵31例/341项；myenv重建后31例/341项复测通过；A5由用户实机测试，不以交叉编译冒充精度通过 |
| 05 算子测试 | 开发期 NPU 正确性检查已有结果；正式 ATK 尚未开始 | 开发精度与 CT0.6.1 L1 报告见下文；无完整目标矩阵或性能达标结论 |

## 本轮增量：FP16/D128 私有 Prepare

[汇总](evidence/prepare_fp16_summary_20261118.json)记录五类输入在 S0、S1、S2、S3、S4/5、
S6、S7 各截止点的真实 NPU 结果及前序回归。输入覆盖 identity、norm+varlen、raw-g
softplus、safe gate、B=4/GVA/尾块/同核 slot 多次复用。全部混合容差与局部 CT L1 检查通过。
五例正常执行 stop=7 与完整采数 stop=8 的 12 项输出分别逐位相同，共 60 项。

同一固定 FLA FP16/D128 变长输入另外完成正常 Prepare：
[七项报告](evidence/prepare_fp16_fixed_fla_20261118.json)中的 gk/Aqk/Akk/W/U/Qg/Kg
全部通过独立 CPU FP64 混合容差和固定 FLA 设备 bench 的 CT0.6.1 L1。
FP16 容差在首次设备运行前固定为 1e-3/5e-5，gk 仍为 1e-5/1e-6；CT 不覆盖阈值。
这是 Prepare 证据，不能据此声明 FP16 完整前向或融合路径通过。

## 2. CPU 实现与实际结果

代码：`tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py`。
包含独立逐 token 状态递推和 chunk/WY 展开，输入规范化分别解析 qkv layout 与门控布局。
内部以 FP64 计算，原始 BF16/FP16 输入先保留已量化值再提升计算类型。
返回的中间量属于数学参考，不模拟每个 Ascend Cube/cast 的舍入，不作为公开接口 fallback。

对照：固定 FLA commit `b0de6fc886300ef99b019591cd67abca3f77527b` 的原始
[`fla/ops/gdn2/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/naive.py)。
运行原始 `naive_recurrent_gdn2`，没有修改原参考源文件。检查程序先核对 SHA256，
将多序列输入按真实边界分段传给原始单序列/定长入口；raw-g 激活和可选 Q/K L2Norm 在 CPU adapter
完成。原参考内部强制 FP32，不把这一执行称为 FLA Triton kernel 对齐。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/scripts/check_cpu_reference.py \
  --fla-naive <固定版本的原始 naive.py> \
  --report fla/ops/ascendc/gdn2/docs/evidence/cpu_reference_20261117.json
```

已执行 96 组：K=V=64/128、BF16/FP16 输入、BSND/BNSD/TND/NTD、cu 有/无、长度 1/64/65，
包含初始状态与 state_v_first、raw-g softplus/safe sigmoid、Q/K L2Norm、变长及数学空序列处理。
另有一个可人工核算的单 channel 门控例子，结果严格等于 1.75。

| 比较 | 输出最大绝对误差 | 最终状态最大绝对误差 | 检查用混合容差 |
| --- | --- | --- | --- |
| FP64 chunk vs FP64 token recurrence | 2.0816681711721685e-17 | 2.0122792321330962e-16 | rtol=1e-10，atol=1e-11 |
| FP64 chunk vs 原始 FLA naive FP32 | 5.6482811865155025e-9 | 5.4579993219450174e-8 | 候选 rtol=2e-4，atol=2e-6 |

上表只是 CPU 参考检查标准，不是 NPU 容差或 L1 达标标准。没有正式输入值域校准结果，
没有 AscendC DUT 的 ct dual 结果，不用这组 CPU 结果替代验收。

随后运行 `--gate-dtype-matrix`，将 g/b/w 的 BF16/FP32 八种组合与原几何矩阵交叉，
768 组通过；[结构化结果](evidence/cpu_gate_dtype_matrix_20261117.json)。FP64 chunk 与逐
token 输出/状态最大绝对差为 `2.7755575615628914e-17 / 3.2959746043559335e-16`，
对原始 FLA naive 为 `6.2472436113125696e-9 / 7.498209231293629e-8`。容差未改变。

## 3. 固定 FLA Triton Ascend 实际运行

新增 `tests/atk/chunk_gdn2_fwd/scripts/run_fla_triton_reference.py`。脚本在独立的固定版本 FLA
源码目录执行，核对实际函数来源与文件摘要，不导入 GDN2 AscendC DUT；将相同输入、CPU FP64
输出和 Triton 输出保存为 `.pt` 文件。摘要见 [参考执行记录](evidence/fla_triton_probe_20261117.json)。

当前 Triton=3.2.0 不识别固定 FLA FwdH 的 `enable_ubuf_saving=True` 编译选项。
未适配的原始运行在这里失败。参考 adapter 仅在运行时移除这一编译提示，保留原始源文件、数学
计算和其它选项；启用 adapter 后 `[B,S,H,K,V]=[1,16,1,64,64]`、qkv BF16、g/b/w FP32、
有初始状态的参考前向执行完成，输出与状态均有限。`einops` 安装在临时隔离依赖目录，未修改
当前 conda 的安装内容。

与同一输入的 CPU FP64 对比：attn_out 最大绝对差 `8.435258230104874e-5`，final_state
最大绝对差 `8.474593588605195e-4`。这些是观测值，不作为 PASS；不根据误差反向放宽容差，
没有 ct L1 或设备性能达标声明。单 case 执行不等于阶段 02 整体完成。

复现前 source CANN，准备固定版本 FLA 和依赖：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/scripts/run_fla_triton_reference.py \
  --fla-root <固定版本 FLA 源码目录> \
  --drop-unsupported-ubuf-option \
  --output-dir <本次参考采数目录>
```

CPU 检查还补充了 4 个非法输入拒绝和 use_exp2 两种编码的数学等价性检查；这不扩展产品 K/V
支持范围。完整输入值域、混合容差与 L1 证据仍需按阶段 02 固化。

启用 `--save-intermediates` 后采集了该单例全部中间量，见
[Stage 观测摘要](evidence/fla_triton_stages_20261117.json)。Aqk、Akk、qg、kg、h 与 CPU
真值直接转为 BF16 后完全相同；gk 的最大绝对差为 `2.18e-7`；W/U 对舍入后 CPU 结果还相差
最多 `0.001953125`。因此额外误差可从 WY 路径继续分析，不能将最终绝对误差解释为数学不符。
用已存 BF16 v_new 重建状态并不模拟 FwdH 内部未舍入的值，相关 identity 差异也不是错误证明。

执行器新增 D=64/128、BF16/FP16、多序列长度、state_v_first 参数；Aqk/Akk 比较按每条序列的
实际 chunk 有效列构造 mask，不将尾块或跨序列 padding 当成有效值。

## 3.1 专用测试目录及 CT 双标杆

用户要求基线由本任务实跑生成，并使用 CT 双标杆。脚本与数据组织见
[RUNS.md](../../../../../tests/atk/chunk_gdn2_fwd/RUNS.md)。张量保存在对应 `runs/`，
精简 JSON 证据随文档保存。当前主机未发现 CUDA/H200；用户最新确认当前先在昇腾保证精度和正确性，
H200 性能基线延后，不作为当前正确性工作的前置输入。

新增 `scripts/run_dual_benchmark.py`，实际调用已安装 CT 0.6.1 的 L1 validator，保留默认阈值。
默认模式中 test=CPU chunk 候选转为输出 dtype，gt=CPU 逐 token FP64，bench=固定 FLA Triton
真实输出；单例的 attn_out 与 final_state 均 PASS。见
[CPU 候选 CT 报告](evidence/ct_cpu_candidate_single_20261117/dual_benchmark_report.json)。
此模式明确标注 `implementation_role=cpu_candidate_only`、`ascendc_acceptance=false`。
它是标杆检查，不是 AscendC DUT、其它可见输出或整算子验收。

真实 DUT 模式要求读取同一 inputs.pt 的 SHA256，并提交真实的两个 DUT 输出；缺失输入
证据或输出直接失败，不能把 FLA 转存成 DUT。后续正式测试仍需覆盖混合容差、全部有效输出、
ATK、确定性、内存与各平台性能。

### 变长参考超时与编译调度对照

同一固定 FLA 版本，D=128、BF16、H=2、长度 `[1,64,65]`、state_v_first=True，
原调度配置未在外部时限返回。分别保存了 [120 秒记录](evidence/fla_varlen_timeout_20261117.json)、
[逐阶段记录](evidence/fla_varlen_trace_timeout_20261117.json)和
[FwdH 内部调用记录](evidence/fla_varlen_trace_inner_timeout_20261117.json)。
cumsum、intra、FwdH gate 预处理和 tile 选择都返回，停留在 `_launch_core_grid` 内；
这些记录本身不能区分编译耗时和设备执行问题。自己的进程终止后，npu-smi 确认设备 0 无本次进程。

增加 `--disable-unit-flag`，只把 FwdH 编译调度选项 `unit_flag=True` 改为 False，不改原始
参考文件或公式。同一 case 随后约 11.78 秒完成（包括 JIT/诊断同步，不能当作性能数据），
见 [适配后的参考报告](evidence/fla_varlen_unit_off_20261117.json)。输出/最终状态相对 CPU FP64
最大绝对差为 `8.32778759773771e-5 / 7.49495920970164e-4`，均有限；实际 NPU initial_state
未被修改。这个对照支持继续使用显式记录的适配模式采集精度参考，不推断其它工具链的行为。

对应 [CPU 候选 CT 检查](evidence/ct_cpu_candidate_varlen_20261117/dual_benchmark_report.json)
的两项 L1 均 PASS，角色仍为 cpu_candidate_only。全零输出负例被 CT 拒绝，
不同输入 SHA256 的 DUT 见证也已验证会报错。尚无 AscendC DUT 的 L1 结果。

### 四个已执行的代表 case

统一证据见 [四例目录](evidence/reference_matrix_20261117/summary.json)，每例含固定 FLA
源文件摘要、观测值与两份 CT 原始报告。CT 的 test 均为 CPU 候选，不能计为 DUT PASS。

| case | qkv | 几何与边界 | CPU 候选 attn_out / final_state CT L1 |
| --- | --- | --- | --- |
| bf16_d64 | BF16，D=64 | B=1，S=16，H=1 | PASS / PASS |
| bf16_d128_varlen | BF16，D=128 | B=1，T=130，H=2，长度 1/64/65，V-first | PASS / PASS |
| fp16_d64 | FP16，D=64 | B=1，S=65，H=2，跨 chunk | PASS / PASS |
| fp16_d128_varlen | FP16，D=128 | B=1，T=130，H=2，长度 1/64/65，V-first | PASS / PASS |

FP16 D=64 首次在 60 秒的整体采数时限退出，定时 Python 栈显示当时包含编译器子进程等待；
已完成的编译缓存保留后重跑完成。该总时限事件不直接判作 kernel 执行超时或精度失败。

再次核对当前 KDA Host，修正候选 CPU 对未启用 raw-g 参数的处理和 safe lower_bound 范围；
重新执行 768 组，仍全部通过，非法输入拒绝增加到 5 项，新增忽略未启用 raw-g 参数的等价性检查。
当前仍缺独立 raw-g/GVA/其它开关的完整固定 FLA 设备对照、全部输出的混合容差与值域校准，
不能将四个代表 case 标成阶段 02 全部验收。

## 4. CANNBot 技术资料

采用 `cann/cannbot-skills` 固定版本 `9e668d756695598e022d0e82de1978672e4ac497`，
具体路径和快照 SHA256 已记录于
[源码级修改指南](../../../../../辅助文件/GDN2_forward_KDA源码级修改指南.md)。
仅作为架构参数、内存、跨 pipe 事件和跨代指数精度资料；开发流程仍按本仓 AGENTS/docs/agents。

已识别的设计约束：两个向量门不能直接塞入标量 beta 区域；以每个 AIV 的实际切片计算 UB；
MTE2→V、V→MTE3 和 AIV→AIC ready/free 都需闭环；融合路径的 A5 提前 score 缩放与 direct seed
必须与通用/tail 路径一致。尚未将这些约束转成已评审的最终地址表或 kernel 实现。


## 2026-11-18：实现开始与 Stage0 闭环

用户明确允许保留 KDA 的每个 AIV 处理完整 head 的分工，作为 R01 例外；性能基线延后。
独立开发 conda 环境为 `/tmp/gdn2-dev-env-20261118`（myenv 的 --copy 克隆），CANN 9.0 beta1，
目标 SoC=ascend910_93。原环境未安装替换 wheel。
新增 `chunk_gdn2_fwd_prepare` 的 op 定义、私有 L0/L2、tiling、有限模板和 A2/A3 Stage0 采数路径。
内部仅 BNSD、FP32 三门、BF16 D128，用于组合路径；公开范围保持 api.md，尚未接入完整前向。
私有 stop_stage 暂仅支持0，后续阶段不会执行继承的 KDA 标量 beta 数学。

构建首轮因新声明生成器漏掉类型和名称之间空格而失败，已修正；失败日志 `/tmp/gdn2-stage0-wheel.log`。
下一轮构建日志 `/tmp/gdn2-stage0-wheel-2.log`。本条记录不声明构建或设备测试通过。
Stage0 使用 `dev/prepare_probe.cpp` 直接采集真实 AscendC 输出，以相同二进制输入对比 CPU FP64/FP32，
后续仍须补固定 FLA 双标杆整算子验收；不把 Stage0 的双 CPU 比较称为完整前向通过。


Stage0 设备闭环：完整wheel构建与独立环境安装完成；clone中的三份旧分发共享fla_npu目录，
首次MD5检查发现85个旧kernel，已仅在独立环境卸载旧分发并重装，原myenv不受影响。
CANN 9.0将Gdn2转换成gdn_2_fwd/gdn2fwd而构建实际为gdn2_fwd，首次GetWorkspace在kernel前失败；
依据opbase的BinConfigJsonDict接口登记实际JSON名后修复。run包按标准--install，opapi/kernel MD5均[OK]。

5个真实A3 Stage0 case共25项输出比较均通过预设混合容差及ct0.6.1 L1（CPU FP64/FP32阶段双标杆）：
identity、norm+varlen/GVA、raw-g softplus、raw-g safe、B4/S257/HV3/HK1。
任务记录全部通过；最后一例24个AIC、40个work、60个活跃AIV记录，同一core/slot最多实际使用2次。
该记录覆盖奇数head尾任务、S非64倍数与多次同槽使用，不能代表后续跨核ready/free已经通过。
证据在[evidence/stage0_20261118](evidence/stage0_20261118)。完整前向尚未实现/验收；开始Stage1。


Stage1 设备闭环：5例的Qplus/Kplus/Kminus共15项通过预设BF16混合容差及ct0.6.1 L1；
同时回归Stage0的25项输出、全部任务trace和同核slot复用均通过。证据见[evidence/stage1_20261118](evidence/stage1_20261118)。
safe-gate的指数重标定中间量可能很大，绝对差按其量级记录，没有据此修改预设容差。
仅Kplus在FP32中逐通道乘b_gate后再cast；Qplus和Kminus未乘擦除门。开始C2/Stage2。


Stage2 首轮采数诊断：safe-gate 的全部raw矩阵（含将被mask的上三角）混合容差通过，
但raw Akk的CT RMSE比例为1.606，L1失败；报告保留为
[stage2_unmasked_diagnostic_20261118.json](evidence/stage2_unmasked_diagnostic_20261118.json)。
检查点将raw中间量的非因果上三角也纳入了比较；这些值在Stage3被丢弃，可能因指数重标定很大。
依据精度路由“共同准备”的有效区规则修正采数mask：Aqk列j<=i，Akk列j<i；
不改输入、不改kernel、不改rtol/atol或CT配置。重新检查因果有效区后再决定Stage2是否通过。


Stage2因果有效区重查5例10项CT L1与混合容差全部通过；未改变kernel和容差。
Aqk因果区最大绝对差6.18e-8、Akk严格下三角最大绝对差2.65e-8。
S0/S1回归通过；24核40work的复用及奇数head尾部空AIV集合参与通过。
证据[evidence/stage2_20261118](evidence/stage2_20261118)。开始Stage3。


Stage3 5例的Aqk、Akk叶块、X0、negX1、B和内部FP32叶逆共30项混合容差/CT L1均通过；
S0–2与同核任务复用回归通过。证据[evidence/stage3_20261118](evidence/stage3_20261118)。
源码自检曾发现脚本替换把一处行复制误写为Muls(...,0)，在任何该版本设备测试前修正为Adds(...,0)，
废弃首次构建并重新构建安装校验；正式Stage3采数全部来自修正后的产物。开始C4/C5。


C4/C5五例检查通过：T、下左块、完整FP32 Akk与公开BF16 Akk均通过混合容差/CT L1；
S0–3及同核复用回归通过。完整内部Akk对CPU FP64全三角逆最大绝对差4.37e-8。
证据[evidence/stage45_20261118](evidence/stage45_20261118)。开始V6，分别构造擦除/写入两路RHS。


Stage6五例25项（擦除RHS、写入RHS、qg/kg/qgScaled）通过预设混合容差和CT0.6.1 L1，
前序S0–5回归及同核slot复用通过。证据[evidence/stage6_20261118](evidence/stage6_20261118)。
两RHS最大绝对差2.82e-8/7.45e-9，直接使用不同通道的两门，未再施加sigmoid。
进入C7前根据L1地址自检新增score/inverse lane的MTE1_MTE2释放事件，保护跨work复用；详见设计更新。


S7局部五例W/U混合容差和CT L1通过；正常7与采数8五例60个输出逐位相同。
但完整Prepare与固定FLA的真实双标杆出现Aqk/Akk L1失败（混合容差仍通过）：
Aqk的small-error count=401而bench=0；Akk的max-relative和small-error失败。保留
[失败报告](evidence/prepare_fixed_fla_bf16_score_failure_20261118.json)。gk/W/U/Qg/Kg的L1通过。
定位固定FLA chunk_intra.py可见跨band score使用FP32操作数，现有KDA复用S1将指数重标定的Qplus/Kplus/Kminus
额外舍入成BF16，导致近零score相对误差。返回阶段03，将GDN2 score操作数与C2改为FP32，
通过同一输入重新验证后才接入完整前向。不修改输入、容差或CT规则。


FP32 S1局部采数修正：norm_varlen的S0 q_hat有1个BF16相邻值差异（0.05078125/0.051025390625），
k_hat对FP64理论值有2个相邻值差异、对CPU FP32舍入值完全一致。S0仍单独按原精度标准验收。
S1 oracle改用真实采集的S0 q_hat/k_hat/gk，分别执行CPU FP64/FP32指数及乘法，
与S2/S6的局部检查原则相同；不改输入、kernel或混合容差。修正前报告保留，完整FLA双标杆不变。


FP32 S1五例15项混合容差全部通过，S0和复用trace回归通过，证据evidence/stage1_fp32_20261118。
开始FP32 C2：实际调用仓内CATLASS AtlasA2 CopyL1ToL0B<float,zN>，
源zN[n,128]、目标nZ[128,n]，由Load3D kExtension=n/mExtension=128实现右矩阵打包。
L0A按16x8 FP32分形堆叠Qplus/Kplus，MMAD关闭HF32，保持原raw relay/FIX写回。
Host当前只放行至S2，后续阶段待本轮重新验证。


C2最小用例暴露右矩阵装载方向错误，尚未运行后续阶段；失败报告stage2_fp32_load_direction_failure_20261118.json留存。
ND[n,128]经Nd2Nz后物理zN[n,128]，等价于数学转置后的nZ[128,n]（逐元素offset一致）。
不能对zN helper传交换后的目标维度企图转置；正确做法是按nZ[128,n] view使用CATLASS
CopyL1ToL0B<float,nZ,A1>的无转置Load2D路径，完整搬入16*(n/16)个FP32 16x8分形。
其他资源/同步不变。以同一最小输入重查，再扩展原五例。


FP32 C2五例混合容差及CT L1均通过，S0/S1和同槽复用回归通过；证据evidence/stage2_fp32_20261118。
后续S3–S7的GDN2数学实现此前已逐Stage验证，本轮不改其计算/同步，只验证新的score值和GM偏移。
私有开发入口放行已实现的stop=0/1/2/3/5/6/7/8（不开放4），按3→5→6→8逐轮执行，
每轮前序回归通过才进入下一轮；正常7与debug8最后逐位检查。此举不声明后续阶段本轮已通过。

FP32 score修订后的stop=3五例局部检查及前序回归全部通过，证据evidence/stage3_fp32_20261118。

FP32 score修订后的stop=5五例局部检查及前序回归全部通过，证据evidence/stage5_fp32_20261118。

FP32 score修订后的stop=6五例局部检查及前序回归全部通过，证据evidence/stage6_fp32_20261118。

FP32 score修订后的stop=8五例局部检查及前序回归全部通过，证据evidence/stage8_fp32_20261118。

FP32 score修订完成当前Prepare闭环：五例S0–S7混合容差/局部CT检查及真实同核复用通过；
正常7/debug8五例60个输出逐位相同。使用原固定FLA变长BF16/D128输入重新运行真实Prepare，
gk/Aqk/Akk/W/U/Qg/Kg七项全部通过原混合容差和CT0.6.1 L1，未改变输入或阈值。
证据：prepare_fixed_fla_fp32_score_20261118.json、prepare_fp32_normal_vs_trace_20261118.json。
此前BF16 score失败报告保留。该结果是Prepare验收，不是完整前向通过；开始调用层接入。

完整前向首轮采数前固定开发混合容差到dev/forward_precision.json：gk保持1e-5/1e-6；
BF16计算链输出（含FP32存储final_state）采用8e-3/5e-4，原因是最终状态仍消费BF16 W/U/KG/v_new。
这是开发阈值，不声称项目正式验收阈值已确认。CT0.6.1 L1按输出逻辑dtype、固定FLA设备bench及原默认规则执行。
新增完整ACLNN/Stable后已重建完整wheel，独立环境安装后opapi及3个kernel.o MD5全部OK，证据forward_artifact_md5_20261118.txt。


完整C++ ACLNN四种qkv layout使用相同固定FLA变长输入，11个输出的混合容差/CT L1全部通过，初始状态未修改。
Stable首轮在GetWorkspace（进入kernel前）被L2的ND格式校验拒绝。定位plog发现通用tensor holder按rank4
推断NCHW；C++ runner显式ND所以通过。GDN2适配改用已有nd_tensor/nd_optional_tensor/nd_logical_out_tensor，
保留每tensor真实stride并使用已存在的ND描述符契约，不删除格式检查、不改公共helper。
失败日志stable_descriptor_format_failure_20261118.log保留，重建完整wheel后用相同输入重跑Stable。


Stable第二轮已通过格式校验，但Prepare tiling拒绝chunk_indices：Python与KDA L0使用规范扁平int64数组，
新的私有tiling却只接受[NT,2]。C++ runner之前省略ci，未覆盖此差异。修正私有tiling同时接受
[2*NT]和[NT,2]两种等价描述，仍逐项严格检查规范pair顺序；不删除ci或规避其校验。
失败日志stable_flat_chunk_indices_failure_20261118.log保留，按host/tiling改动构建安装run包后同输入重试。

完整调用层当前闭环：C++四布局、Stable变长四布局、Stable定长四布局及六输入分别非连续的NTD，
共13例/143项实际输出的混合容差和固定FLA CT0.6.1 L1通过；4个caller-provided norm保存出口
在identity分支与原q/k、rstd=1一致，initial_state未修改且第12槽保持对象身份。
另有12组公开契约检查通过CPU FP64混合容差（不是这些case的固定FLA L1）：B2/GVA1:3、门dtype八组合、
非连续initial_state、raw-g/safe-g/norm/exp及错误gate rank拒绝。见forward_summary_20261118.json与stable_contract_20261118.json。
Stable覆盖、schema/run ABI和本算子Stable/aclnn顺序检查通过。ATK未安装，未声明正式ATK或性能通过。
代码审查将任务数量检查改为除法上界，避免三因子乘法溢出；功能/ABI不变，最后重建安装并复测代表用例及契约矩阵。

最后Host任务上界修订已按标准run包装回独立环境，opapi/3个kernel.o MD5全部OK，Stable .so在wheel/安装目录SHA256一致。
新进程复跑C++ NTD、Stable dense BSND、Stable非连续NTD的33项固定FLA双标杆及12组契约检查全部通过。

## 当前myenv完整代表矩阵

[实际汇总](evidence/stable_myenv_a3_20261118.json)记录31例/341项CT0.6.1 L1全部通过，
环境为myenv、torch2.7.1+cpu、torch_npu2.7.1.post6、CANN9.0.0-beta.1、Ascend910_9382。
包括基本四布局16例、各dtype/维度的非连续输入4例、raw-g两激活8例、无初始状态2例、
关闭norm时以数学无效的epsilon变化触发三算子1例。每例11项输出均用独立CPU FP64和
固定FLA设备输出比较；额外核对归一化保存量及initial_state只读/None/返回对象行为。
这不是完整27个模型case、正式ATK或性能验收。

D64同步变更回归：BF16/FP16的同核reuse输入分别在S6和完整S7采数截止通过，
正常/采数两组各12项输出逐位一致，见[回归报告](evidence/prepare_d64_myenv_sync_20261118.json)。
本轮没有改变门控值、CT版本或L1阈值。

## 2026-11-25 A5 GDN2 Prepare 性能优化方案

### 基线与实际选路

范围为 [model_cases.json](../../../../../tests/atk/chunk_gdn2_fwd/model_cases.json) 的
`sow_01`–`sow_27`。数据来自 Ascend950PR_9579 NPU 0、CANN 9.2.1、分支
`gdn2-forward-a5-test` 的 `83bc621b` 加 dense 融合挂起修复。本环境使用 CANN
`msprof --task-time=l2 --ai-core=on` 直接采集。每次调用累加属于该调用的设备任务时长，
排除 3 次预热，取后 5 次的中位数。表中各阶段分别取中位数，分项与总时长可能略有出入。
[完整基线和原始 profile](../../../../../tests/atk/chunk_gdn2_fwd/runs/a5_gdn2_kda_27_perf_20261125/performance_report.md)。

| Case | 算子 | 实际路径 | 转置 ms | Prepare ms | FwdH ms | Finalize ms | 融合任务合计 ms | 总计 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sow_03 | KDA | 融合 | 0.018 | — | — | — | 53.871 | 53.889 |
| sow_03 | GDN2 | 三算子 | 6.757 | 36.816 | 2.456 | 2.216 | — | 48.248 |
| sow_04 | KDA | 三算子 | 0.000 | 4.830 | 2.484 | 2.213 | — | 9.518 |
| sow_04 | GDN2 | 三算子 | 6.754 | 36.822 | 2.469 | 2.215 | — | 48.264 |
| sow_21 | KDA | 三算子 | 0.000 | 1.266 | 0.896 | 0.582 | — | 2.745 |
| sow_21 | GDN2 | 三算子 | 1.800 | 9.499 | 0.883 | 0.583 | — | 12.767 |
| sow_27 | KDA | 融合 | 0.256 | — | — | — | 26.754 | 27.011 |
| sow_27 | GDN2 | 融合 | 0.437 | — | — | — | 3.624 | 4.060 |

sow_27 的 KDA 每次调用有 4 个 `ChunkKdaFwd` 任务和 4 个转置任务，GDN2 有 1 个
`ChunkGdn2Fwd` 和 6 个转置任务。表中保留同一次 API 调用内的全部这些任务。

12 个慢 4.27–5.12 倍的 case 均为双方三算子。GDN2 Prepare 为 KDA Prepare 的 6.25–7.68 倍，
占 GDN2 总时长的 73%–77%，约占两者差值的 82%–83%。转置约占 GDN2 总时长的 13%–14%。
按其他耗时不变估算，完全减掉转置后，这 12 例仍需 KDA 的 3.68–4.41 倍时长。

定长 KDA 阈值量为 `ceil(S/64)*HV`，GDN2 为 `B*ceil(S/64)*HV`。A5 整块 dense 还会命中
GDN2 当前独立 launch 保护，低于 4096 的 sow_13 和 sow_18 实际走三算子。这两例之前在融合
Finalize 挂起，需保留该保护。sow_27 用作小变长融合路径回归对照。
[KDA Stable](../../../../../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp)、
[GDN2 ACLNN](../chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp)。

### 量测口径

- 前后对比固定上一轮适配器及输入生成方式。实际使用 `use_gate_in_kernel=False`，
  未传 `A_log/dt_bias`，`state_v_first=False`、`output_final_state=False`。q/k/v 是 BF16，
  g/b/w 是 FP32，KDA beta 是 BF16。优化收益先比较同输入的新旧 GDN2，KDA 用于同形状
  工作负载对照，标量 beta 与 GDN2 向量 b/w 的数学语义不同。
- 仓库说明的性能主配置使用 `use_gate_in_kernel=True`、`safe_gate=True`、
  `lower_bound=-5`、`state_v_first=True`，并提供 `A_log/dt_bias`。如采用此配置，
  先单独采同口径 KDA 和旧 GDN2 基线。两套配置均用同一份 27 例清单。H200 项目目标另需
  同口径 H200 数据。
- 用 `dev/cannbot_perf/prepare_cannbot_perf_cases.py` 生成任务，校验恰好 27 个 ID。
  CANNBot 可用时走 `ops-profiling`。若直接采 msprof，基线与候选用相同设置并注明。
  统计调用内的设备任务，包括实际出现的 Transpose、Contiguous、Cast 和主计算任务。
  另记各阶段时长、GetWorkspaceSize、输入哈希、实际 layout、路径、TilingKey、设备与包哈希。

### 实施顺序与验证

先用当前已修复的 A5 构建作对照，逐项隔离收益。在 Prepare 收敛之后再调整阈值。
完整移植 KDA 流水会同时改变资源映射、同步和数值行为，拆为独立实验。
现有 timeline 只能定位 Prepare 整核。执行第一轮时同时保留旧 Prepare 的 PipeUtilization
和 Memory 数据，作为核内 C2、V3、C7、同步等待与 GM 搬运假设的对照。短路采数只用于
定位和验证阶段结果，时间仍以正常完整调用为准。

| 轮次 | 改动与代码落点 | 验证证据 |
| --- | --- | --- |
| 1a 按需写回 | 在 `aclnn_chunk_gdn2_fwd.cpp` 区分公开请求与内部必需张量。私有 Prepare L0 传 mode，tiling 与 kernel 实际采用。默认前向跳过未请求的 qg 和四项 norm 保存量。保留 Aqk/Akk、gk/kg/w/u 和 qg_scaled。有保存请求或开发期 trace 时先沿用 Save。 | Prepare 现有 12 个 REQUIRED 输出。确认私有注册可用的小占位或空槽契约后，再去掉大分配。分别记录禁写的 Prepare 收益和去分配的 workspace 收益，核对公开保存槽、dtype 和 caller-provided buffer。融合入口后续单独评估。 |
| 1b 去全量转置 | 把 compose 选择移到 `HeadMajor` 前。扩展 A5 私有 Prepare 的 tiling 与 infer shape，由 S0/S6 按 token stride 读取连续 BSND/TND。q/k 用 HK，v/g/b/w 用 HV。输入门布局由 cu 独立决定。packed 走无拷贝 view 或原 rank3，仍按真实序列切 chunk。输出沿用现有 head-major 契约。 | 检查六张输入的 transpose 消失，且未引入同等全量 copy。检验尾块、GVA、非连续输入与混合 layout，无法表达时走 canonical 路径。设备 profile 和 workspace 共同确认收益。 |
| 2 C2→V3 直写 | 先保持 CG=2 和单 bank。在 GDN2 A5 Cube 参考 KDA C310 Fixpipe 指定 AIV owner，FP32 直写对应 AIV 的 compact raw 区，由 V3 原址消费。保留 Kplus 擦除门、band 排列和 FP32 舍入点。首版仅覆盖满 chunk，尾块和 trace 保留 GM relay。 | 对照 S2 raw、S3 Aqk/叶逆、S5 Akk、S7 W/U，再核对整算子。使用正常路径的采数钩子或可保持直写的验证方式，避免只测到 trace 的旧 GM 路径。验证首任务、同一 launch 内连续复用、最后任务、无效 head 和满块/尾块混跑。用 MTE2/Fixpipe 数据确认搬运变化。 |
| 3a/3b Vector | 分开验证 S1 复用 Qplus/Kplus 的公共指数项以及删除 V0 的全 1 betaEff GM 写回。前者保持乘法顺序，后者先审计 workspace 及 debug 消费者，保留 L2Norm 使用的局部 scratch。A5 使用共享 Vector，实现时优先用私有 A5 策略隔离。 | 两轮独立比较 stage 输出、Prepare 时延与 GM 流量。共享逻辑变更须执行受影响路径回归。 |
| 4a 流水 | CG=2 单 bank → CG=2 双 bank → 容量允许时评估 CG=4。考虑按 tile/阶段缩短 b/w 驻留。依据 `Nbase*ceil(HV/CG)` 和实际 AIC 数核算 wave、tail 和核间分配。 | 每轮给出 AIV 所有权、UB/L1/L0 峰值和最大连续空闲区、ready/free 事件表。检查 slot 回绕及连续任务，使用 PipeUtilization、尾核和同步证据选择。 |
| 4b C7 精度 | 独立评估 W、U 各自 RHS 的舍入点，再单独评估 Akk 操作数 dtype。采用当前 FP32 作为对照，保持累加和输出转换定义。C2 延续 FP32。 | 检查 W/U、v_new/H 和 attn_out/final_state 的误差传播，公开 Aqk/Akk 继续满足原精度契约。任一 CT 失败则该候选回退。 |
| 5 选路 | Prepare 收敛后，仅用 27 例中两条路径均验证正确的输入测交叉点。比较总 chunk-head、序列数、长度和 tail 的作用。维持 dense 整块保护。 | 先做每条路径正确性，超时不进入交叉点估计。回归 sow_13/18 的独立 launch 和 sow_27 的融合表现。 |

sow_04 有 1024 个全局 chunk 和 32 个 head。六张输入全量转置的逻辑 GM 读写量为
`2*(3*2+3*4)*65536*32*128 = 9 GiB`。默认前向未请求的 qg、q_hat/k_hat、q_rstd/k_rstd
按当前张量形状合计约 1.52 GiB，代表潜在写回与张量分配体积，实际 workspace 峰值取决于
executor 的生命周期复用。C2 满块 compact raw 为
`2*16*(16+32+48+64)*4 = 20 KiB/head/chunk`。去掉一次 GM 写和一次读，sow_04 的逻辑流量
最多减少 1.25 GiB。实际 HBM 流量受 cache 影响，relay 随核复用，1.25 GiB 也并非 workspace 容量差。

直写候选复用 A5 每 AIV 已分配的 184 KiB，容量上限 248 KiB。目标区是现有 V3 的
`[0xD000,0x12000)`，提交实现前应证明 S1 对重叠区域的最后读写已结束。事件顺序为
`S1 释放目的区 → C2 Fixpipe 完成 → ready → V3 最后一次读取 → free`。验证每个 owner 的
读写范围、首尾任务和复用。双 bank 阶段另算容量，现有剩余空间无法直接复制 72 KiB 私有 bank。

#### 首轮实施检查点

- **1a 复用现有 `Forward` 枚举。** 私有 Prepare 当前 L0 固定 mode=2，tiling 只接受 2，
  kernel 固定实例化 Save。三个位置一起接通 `Forward=3`，仅在 A5 组合入口且五个保存槽均未
  请求时使用。先保留描述符确认 V0/V6 的公开写回消失，再单独验证去掉大张量分配。保留
  V0 写入供 S1/S6 消费的内部 qhat/khat workspace，保留 V6 的 qg_scaled。
  API 调用含任一保存槽时检查旧 Save 走法和请求输出。KDA 的私有 Prepare 用空指针承接禁用输出，
  GDN2 采用该做法前须验证自身注册、infer shape 和 launcher 都支持空槽。
- **1b 先让六张输入同为 token-major 的连续 BSND/TND 走快路径。** 复用
  `QkInputOffset`、`ValueInputOffset` 和 `RawGateInputOffset`，把 tiling 的
  `inputSequenceMajor` 从固定 false 按真实输入设置。TND 若视图补成 `[1,T,H,D]`，验证
  view/storage shape 一致、无拷贝且 chunk 仍用 cu 定位。row gap 以字节计，为
  `(H-1)*D*sizeof(T)`。S0 的 q/k 取 HK，v 和 FP32 三张向量门取 HV。现有 q/k、v、g
  已按该逻辑计算 gap，**S0 的 b_gate 和 S6 的 w_gate 当前硬编码 gap=0**，必须一起修正。
  混合布局和非连续输入继续使用 canonical 转换。sow_04 核对定长多 batch，sow_21 核对
  TND，sow_25/26 核对序列边界和尾块。
- **2 保留同一二进制中的 GM 路径供验证和回退。** 直写判据由 Cube 和 Vector 共享，
  满块才能命中，避免 producer 和 consumer 各选一条路。验证直写时记录分支命中次数和
  compact raw 数据，有 trace 时需确认它没有让被验证的任务改走 GM。sow_04 核对连续满块复用，
  sow_25/26 核对满块与尾块之间的事件配对。若 workspace 初版仍保留 relay，单独记录消除的
  搬运量，等两条路径的容量与生命周期都验证后再评估缩小分配。

三步分别留存候选构建和 profile，采用上一轮通过验证的构建作为下一步对照。若单步出现
新挂起、输出差异或可复现的时延退化，回退该步并保留原始日志。功能回归复用上述 27 例中
适用输入和已有保存输出检查入口，模型性能范围仍为原清单。

每个候选单独构建安装，核对 Stable/opapi/kernel 哈希，使用同输入前后对照。先用现有
Prepare probe 和 `dev/run_model_case_correctness.py` 对原 27 例中的相关用例分批筛选。
优化过程中以小规模正确性抽查筛选候选，再用 A5 性能数据检查阶段预算。性能达到目标后，
对同一构建执行原 27 例全量正确性及性能回归。CT 保持独立 CPU FP64、
固定 FLA `b0de6fc886300ef99b019591cd67abca3f77527b` 和 CT 0.6.1 L1 原阈值，两项输出
`attn_out` 与 `final_state` 均须通过。按需写回、layout、直写类变更还要核对共有 stage
输出逐位一致。记录设备失败、workspace/OOM、FLA 非有限值、CT 精度失败及未测原因。

用相同配置复采确认目标阶段和 API 设备任务总时长的改善超过基线波动，逐例查看回归。
建议用 1.5× KDA 作为 12 个慢例的阶段预算，KDA 持平作为进一步对照。两者都是估算目标，
达到与否以实测为准。

### 逐例预算

下表使用同一份 27 例 BF16 D128 清单。单位为 ms。预算等于目标总时间减去当前 GDN2 的
FwdH 和 Finalize，由新 Prepare 和残余输入转换共同使用。其余用例以保持当前 GDN2 时延为
观察点，sow_13 另列与 KDA 持平预算。实际采用取决于候选测量和下游耗时变化。

| Case | qkv shape | GDN2 路径 | KDA | GDN2 | GDN2 Prepare | GDN2 转置 | Prepare + 转换预算 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| sow_01 | `[64,1024,8,128]` | 三算子 | 13.383 | 12.112 | 9.208 | 1.754 | 10.962（保当前时延） |
| sow_02 | `[32,2048,16,128]` | 三算子 | 26.958 | 24.217 | 18.491 | 3.409 | 21.902（保当前时延） |
| sow_03 | `[16,4096,32,128]` | 三算子 | 53.889 | 48.248 | 36.816 | 6.757 | 43.576（保当前时延） |
| sow_04 | `[8,8192,32,128]` | 三算子 | 9.518 | 48.264 | 36.822 | 6.754 | 9.593（1.5×） / 4.834（持平） |
| sow_05 | `[128,1024,4,128]` | 三算子 | 13.394 | 12.107 | 9.225 | 1.739 | 10.964（保当前时延） |
| sow_06 | `[64,4096,8,128]` | 三算子 | 53.715 | 48.347 | 36.790 | 6.902 | 43.694（保当前时延） |
| sow_07 | `[32,8192,16,128]` | 三算子 | 108.131 | 96.514 | 73.631 | 13.466 | 87.095（保当前时延） |
| sow_08 | `[16,16384,32,128]` | 三算子 | 42.995 | 192.819 | 147.391 | 26.779 | 45.855（1.5×） / 24.357（持平） |
| sow_09 | `[64,2048,8,128]` | 三算子 | 26.851 | 24.300 | 18.470 | 3.524 | 21.995（保当前时延） |
| sow_10 | `[32,4096,16,128]` | 三算子 | 53.943 | 48.230 | 36.808 | 6.763 | 43.572（保当前时延） |
| sow_11 | `[16,8192,32,128]` | 三算子 | 19.010 | 96.600 | 73.751 | 13.456 | 19.116（1.5×） / 9.611（持平） |
| sow_12 | `[8,16384,32,128]` | 三算子 | 19.498 | 96.591 | 73.879 | 13.452 | 19.987（1.5×） / 10.238（持平） |
| sow_13 | `[1,1024,4,128]` | 三算子 | 0.178 | 0.228 | 0.134 | 0.036 | 0.121（持平） |
| sow_14 | `[48,2048,8,128]` | 三算子 | 20.124 | 18.036 | 13.764 | 2.581 | 16.344（保当前时延） |
| sow_15 | `[24,4096,16,128]` | 三算子 | 40.393 | 36.086 | 27.580 | 5.084 | 32.664（保当前时延） |
| sow_16 | `[12,8192,32,128]` | 三算子 | 14.071 | 72.104 | 55.160 | 10.080 | 14.246（1.5×） / 7.210（持平） |
| sow_17 | `[1,32768,32,128]` | 三算子 | 5.372 | 24.765 | 18.432 | 3.409 | 5.136（1.5×） / 2.450（持平） |
| sow_18 | `[8,4096,2,128]` | 三算子 | 1.781 | 1.763 | 1.213 | 0.255 | 1.469（保当前时延） |
| sow_19 | `[1,5000,8,128]` | 融合 | 1.743 | 1.688 | — | 0.153 | 按当前整链时延复查 |
| sow_20 | `[21,195,32,128]` | 融合 | 4.558 | 3.768 | — | 0.436 | 按当前整链时延复查 |
| sow_21 | `[33792,16,128]` | 三算子 | 2.745 | 12.767 | 9.499 | 1.800 | 2.651（1.5×） / 1.279（持平） |
| sow_22 | `[133120,8,128]` | 三算子 | 5.421 | 25.048 | 18.656 | 3.455 | 5.198（1.5×） / 2.487（持平） |
| sow_23 | `[69632,32,128]` | 三算子 | 11.335 | 52.370 | 39.088 | 7.171 | 10.892（1.5×） / 5.224（持平） |
| sow_24 | `[73728,32,128]` | 三算子 | 12.047 | 55.383 | 41.281 | 7.585 | 11.552（1.5×） / 5.529（持平） |
| sow_25 | `[18284,32,128]` | 三算子 | 3.288 | 14.051 | 10.297 | 1.935 | 3.113（1.5×） / 1.469（持平） |
| sow_26 | `[65536,32,128]` | 三算子 | 10.827 | 50.633 | 38.398 | 6.766 | 10.767（1.5×） / 5.353（持平） |
| sow_27 | `[4096,32,128]` | 融合 | 27.011 | 4.060 | — | 0.437 | 按当前整链时延复查 |

12 个慢例即使消除转置，要达到 1.5× KDA 预算，Prepare 仍需约 3.2–3.9 倍提速。
逐项写回和搬运的静态估算不足以保证这个收益。每轮依据剩余 Prepare 时间决定是否进入
流水或 C7 精度实验，并用同口径实测更新可达性。

### A5 优化候选执行记录

按需写回分为两轮。第一轮保留输出描述符大小，仅关闭五个未请求保存槽的写回。
sow_13/04/21 的两个 CT L1 输出均通过。第二轮仿照 KDA 的 REQUIRED 输出占位方式，
以零元素 ND 描述符代替五个大分配。sow_13/18/21 的两个 CT L1 输出均通过。
两轮的 sow_13 均验证 Forward/Save 的 attn_out、final_state、Aqk、Akk 逐位一致，
并检查了调用者提供的 q_hat 和 k_rstd 缓冲。sow_08 同描述符 workspace 查询为
43,052,139,008 → 38,757,171,712 B，减少 4 GiB。两轮均重新构建安装并校验 opapi、
tiling 和关联 kernel 的文件哈希。原始记录位于
`tests/atk/chunk_gdn2_fwd/runs/a5_prepare_optimization_20261125/round1a{,_alloc}/`。

随后在 A5 Forward 三算子路径直接读取连续 BSND/TND 输入。sow_08 的同口径 workspace
进一步降到 19,429,815,808 B。C2 满块 FP32 raw score 直写 UB 后，按当时的验证顺序执行
了这版的完整正确性回归，27 例的 attn_out 和 final_state 均通过 CT L1，54 份 DUT 输出
与原 A5 输出逐位一致。记录位于 `round2/correctness/summary.json` 和
`round2/bitwise_full.log`。`round2/performance/` 保存中间版实测。sow_04 六次输入转置消失，
总时延从 48.264 降至 40.751 ms，Prepare 从 36.822 降至 36.079 ms。

S1 用同一个 FP32 指数因子生成 Qplus 与 Kplus。`round3a` 抽查 sow_04/13/21/25，两个
CT L1 输出均通过，8 份 DUT 输出逐位一致。下表从同一用例清单取样，A5 `Ascend950PR_9579`、
CANN 9.2.1、直接使用 CANN `msprof`，预热 3 次，采样 5 次，报告设备任务耗时和的中位数。
KDA 标量 beta 和 GDN2 向量门语义各异，数据用于同形状 workload 性能比较。

| Case | KDA 基线 (ms) | GDN2 优化前 (ms) | GDN2 S1 版 (ms) | GDN2 / KDA |
| --- | ---: | ---: | ---: | ---: |
| sow_04 | 9.518 | 48.264 | 38.799 | 4.08× |
| sow_21 | 2.745 | 12.767 | 10.276 | 3.74× |
| sow_25 | 3.288 | 14.051 | 11.381 | 3.46× |

S1 版其余 24 例性能未测，其余 23 例正确性待测。三个筛选用例仍高于 1.5× 阶段预算。
原始记录位于 `round3a/correctness/summary.json`、`round3a/bitwise.log` 和
`round3a/profile_screen/comparison.json`。

V3 首版的独立 Save/Forward 对照发现，Forward 的 Akk 次对角线被置零，影响 attn_out 和
final_state，Aqk 逐位一致。诊断保存在 `round3b/saved_outputs_diagnosis.log`。修正版将紧邻
上一行留在寄存器中，按原 source 顺序完成末项 FP32 乘减。sow_13 的四个公共输出恢复逐位
一致。`round3b_fix` 的 sow_04/13/21/25 两个 CT L1 输出均通过，8 份输出与原 A5 DUT
逐位一致。sow_04/21/25 总时延分别为 29.206、7.801、8.698 ms，Prepare 分别为
24.544、6.340、6.891 ms。sow_04 的 AIV Vector 计数由 S1 版的 22.392 ms 降至
12.804 ms，AIC MAC 计数约为 5.83 ms。原始数据位于 `round3b_fix/profile_screen/`。

后续候选继续只抽查 sow_04/13/21/25，分别验证 V6 整块写回、S1 寄存器计算、V0
寄存器前缀和与 UB 保留 G、V6 寄存器计算。每版的两个 CT L1 输出均通过，与原 A5 DUT
逐位一致。`round6` 累计优化将 sow_04 的总时延降至 21.960 ms，Prepare 降至
17.285 ms。AIV Vector 计数从原版 24.356 ms 降至 6.622 ms，AIC MAC 从
5.810 ms 到 5.829 ms。基线 KDA 同项分别为 3.368 ms 和 1.054 ms。

### CANNBot 对照分析

使用 `cann/cannbot` 的 `68ce58b` 版本中 `ops-profiling-report` 的 msprof 专项工具，
逐份读取原 A5 的 54 个原件并独立核对每次调用的设备任务和耗时。报告和逐例归因分别保存在
`cannbot_diagnosis/baseline_review/` 与 `cannbot_diagnosis/baseline_attribution.json`。
原版有 12 例两边都走三算子且 GDN2 慢 4.27–5.12 倍。Prepare 的耗时差占总差的
82.1%–83.0%，输入转置占 17.0%–18.0%。sow_03 实际为 KDA 融合、GDN2 三算子，
sow_04 两边均为三算子，sow_27 两边均为融合。选路差异解释了部分领先用例，三算子之间
仍需看 Prepare。sow_04 的两个调用使用相同的 FwdH 与 Finalize 运行时 kernel。

在 A5 上另用 CANNBot 生成采集命令，复测 `round6` 的 sow_04。当前仓库 KDA 的设备任务
时延为 9.496 ms，GDN2 为 21.957 ms。Prepare 分别为 4.817 和 17.287 ms，两个后段
kernel 时延合计分别为 4.685 和 4.668 ms。原始采集、命令、设备绑定和装包校验位于
`cannbot_diagnosis/fresh_round6/`。仍按同形状 workload 解读 KDA 和 GDN2 的差距。

同一个 case 的 CANNBot `msopprof` 专项采集确认双方各使用 28 AIC、56 AIV。
下表是 `PipeUtilization.csv` 中按物理子核统计的中位数，单位为 ms。管线可并行，
各列为独立观测。

| 实现 | AIC Cube | AIC MTE2 | AIV Vector | AIV MTE2 | AIV MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| KDA | 0.477 | 2.485 | 3.312 | 2.120 | 1.471 |
| GDN2 round6 | 4.901 | 2.339 | 6.620 | 1.973 | 2.433 |

目前 AIC 和 AIV 的读搬运时间接近。Cube 算术、Vector 算术及 AIV 写回仍存在差距。源码上
KDA 的 C2 和 C7 使用 BF16 操作数，GDN2 使用 FP32，并计算两张逐维门。KDA 还按 head
发出独立的 ready/free，V6 可与 C4/C5 重叠。硬件计数能定位管线，当前采样还无法分别量化
C2 与 C7 的精度代价或同步空泡。专项原件、子核统计及 CANNBot 汇总报告分别位于
`fresh_round6/msopprof/`、`fresh_round6/per_core_pipe.json` 和 `fresh_round6/consolidated/`。

在 `round7` 验证了 KDA 式的 V6 与 C4/C5 重叠。sow_04/13/21/25 的两个 CT L1
输出均通过，8 份输出与原 A5 DUT 逐位一致。CANNBot 新采 sow_04/21/25，耗时依次由
21.960、5.936、6.703 ms 降至 20.427、5.561、6.298 ms。

`round8` 测试 C7 一次装载 Akk，并在独立 L0B/L0C 区间执行两路 RHS。4 例抽查逐位一致，
三例性能中位数为 20.470、5.567、6.315 ms，未取得加速。`round9_c7_hf32` 单独测试 C7
HF32，C2 仍为 FP32。4 例 CT L1 均通过，sow_13 的 Aqk/Akk 逐位一致，attn_out 和
final_state 相对 FP32 候选分别有 22,065 和 17,838 个元素变化。三例性能中位数为
20.426、5.557、6.293 ms。回退这两版 C7 变更，后续流水对齐用 FP32 实现。

`round10_per_head` 让 A5 Forward 组合路径按 head 交接 C2/V3/C4/V6 及 workspace 回收，
保持 CG=2 和当前精度。sow_04/13/21/25 的 CT L1 两项全部通过，8 份输出逐位一致。
CANNBot 对 sow_04/21/25 的新采总时延为 19.698、5.378、6.089 ms，Prepare 为
15.030、3.922、4.284 ms。每例按同一输入适配器对照 CANNBot 复核的原 A5 基线。
sow_04 的同口径 CANNBot msprof 计数中，逐 head 版与 round7 的 AIC MAC 和 AIV Vector
时间接近，Prepare 从 15.769 降至 15.030 ms。这个对照与缩短交接等待的机制一致。
逐 head 版的 AIC MAC、AIV Vector、AIV MTE3 计数分别为 5.783、6.616、2.252 ms，
KDA 对应为 1.053、3.416、1.471 ms，原件索引在
`cannbot_diagnosis/sow_04_fresh_network_counters.json`。

满块每 head 的 Cube 调用形状相同。C2 为四次 `32×128 @ 128×N`，其中 N 为
16/32/48/64，C4/C5 为两次 `32×32 @ 32×32`，C7 为两次 `64×64 @ 64×128`，
共 1,769,472 次乘加。C7 HF32 对照中，sow_04 的 Prepare AIC MAC 计数从 5.754
降至 3.188 ms，Prepare 总时间仅由 15.803 降至 15.763 ms。这个对照表明本配置下缩短
C7 计算对整核关键路径影响有限。计数原件索引见
`cannbot_diagnosis/c7_fp32_hf32_network_counters.json`。

CANNBot 完成 `round10_per_head` 的 sow_01–sow_27 全量性能采集。预热 3 次、采样 5 次，
使用同一已校验的 A5 构建和用例适配器。KDA 对照采用 CANNBot 逐次复核的原 A5 全量基线，
另外在同期重采 sow_04 核对。GDN2 15 例快于 KDA、12 例慢于 KDA。相对原 GDN2，
27 例时延降幅中位数为 59.1%，加速比几何均值为 2.15×。原 12 个慢例当前处于
1.83–2.51×，均高于 1.5× 阶段预算，因此这版只保留已有的 4 例 CT L1 抽查。

sow_26 的差距最大。KDA 与 GDN2 的 Prepare 为 5.352 和 21.794 ms，两个后段 kernel
合计分别为 5.471 和 5.441 ms。此 case 在 1,370 个 chunk 中有 728 个尾块，满块专用的
寄存器运算、FP32 raw score 直写和 RHS 整块写回只有 642 个满块可用。尾块占比为下一轮
归因的线索，当前 profile 粒度仍是整个 Prepare。

完整逐例性能、正确性状态和原始采集见
`tests/atk/chunk_gdn2_fwd/runs/a5_prepare_optimization_20261125/round10_per_head/cannbot_full27/`。

### A3 Prepare 输入布局候选

依据 CANNBot `68ce58b` 的 `ascendc-performance-review` 检查点 PRC-MEM-005，以及
`cannbot-skills` `5cdfa18` 的 arch22 适用性矩阵，静态核对 A3 输入搬运。组合入口此前对
连续 BSND/TND 的 q/k/v/g/b_gate/w_gate 逐个转置，Prepare 随后才按 chunk 读取。
`LoadRows128` 已能用 `DataCopyPad` 按固定 GM 行距在一次提交中搬入一个 chunk 的有效行，
行宽为 `D*sizeof(T)`，目标 UB 沿用原矩阵，容量与事件分配沿用现有设计。
KDA 的 arch22 Prepare 也使用同类带步长搬运。
[原取数实现](../chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L122) ·
[KDA 参考](../../kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L246)

候选在 `Ascend910_93*` 的现有 BF16 D128 三算子路径启用输入直读，条件为连续 BSND/TND、
三张 FP32 门及 layout 与 cu 一致。以满 64 行为例，每个 BF16 张量单次搬入 16 KiB，
每个 FP32 门单次搬入 32 KiB。TND 用长度为 1 的 batch 视图，输出和后段算子沿用
head-major 布局。省下的六个转置临时张量总大小按 `B*S*D*(4*HK+14*HV)` 字节估算；
实际 workspace 峰值和时延还取决于 executor 复用和 A3 步长搬运效率。

按用户要求，本候选只实施代码和静态核对。A3 构建、正确性与性能均未执行。优化适用范围
和实际收益待使用原模型清单验证。

## 2026-12-09 全功能清单的前向标杆

本轮进入仓库阶段 02。按 [前向接口确认稿](full_chunk_contract_proposal.md) 扩展独立 CPU 标杆，
用 CANNBot Skills `ops-precision-standard` 的高精度标杆方法和 `ascendc-st-design` 的因子划分。
设备验收按此前确认的 CT 0.6.1 L1 双标杆执行。下方混合容差仅用于本轮 CPU 标杆交叉检查。

| 接口语义 | 参考位置 | CPU 实现 |
| --- | --- | --- |
| 不等 K/V、逻辑 K 默认 scale、显式 0、独立两门 | [FLA naive.py](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/fla/ops/gdn2/naive.py#L21) | FP64 逐 token 递推和独立 chunk WY，两条路径交叉检查。 |
| raw gate 可选参数、显式 lower_bound、L2Norm 和中间状态 | [FLA Chunk API](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/fla/ops/gdn2/chunk.py#L189) · [FLA gate](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/fla/ops/common/gate.py#L244) | `upstream_gate=True` 按是否提供 lower_bound 选择激活。参照 FLA norm 公式归一化逻辑 K。h 记录每 chunk 进入时的状态。 |
| 非整齐边界、空段、poison 尾区 | [FLA tests](https://github.com/fla-org/flash-linear-attention/blob/59413e6ff8d1a5065ba678c39573d839f02498b1/tests/ops/test_gdn2.py#L825) | 按 cu 计算有效区后再读值。重复边界跳过更新，保留对应 h0。对比只取有效 token，参考文件的无效行固定为零。 |
| CPU 边界镜像 | [KDA 适配](../../../../../torch_custom/fla_npu/fla_npu/adapters/triton_ascend_kda.py#L178) | CPU 能直接读取两份边界并检查一致性。设备接口的镜像用途和避免同步约定见接口确认稿。 |

脚本 `tests/atk/chunk_gdn2_fwd/scripts/check_forward_checklist_reference.py` 以固定种子 20261209
产生 10 组 K/V × 3 种 qkv dtype × dense/packed，共 60 例。Q/K 为归一化随机值，V 由标准正态缩放 0.2，
两门从 [0,1) 采样，额外覆盖 0 衰减、-1000 reset、raw ±80 饱和、可选 A_log/dt_bias、不同 lower_bound
和 NaN 尾区。比较 FP64 逐 token 和 chunk 的 o/ht，再用未修改的固定 FLA CPU naive 核对 o/ht/h。
FP64 比较使用 rtol=1e-10、atol=1e-11，CPU naive 比较使用 rtol=2e-4、atol=2e-6。
60 例均通过，o/ht/h 相对 FP32 naive 的最大绝对差分别为 3.05e-8、3.12e-7、3.38e-7（向上取整）。
另通过子 chunk 边界 `[0,16,64]` 的解析结果、前缀因果性及 5 项非法输入检查。
[逐例结构化证据](evidence/forward_checklist_cpu_20261209.json)

默认旧 gate 语义保留给历史用例，并复跑原 768 组 CPU 对照全部通过。现有算子支持限制与前向保存槽、
推理模式等接口校验仍由实际产品调用验收。扩展规格的设备精度、各 tiling 分支以及测试输入的值域校准需另行记录。

CPU 检查复现命令：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tests/atk/chunk_gdn2_fwd/scripts/check_forward_checklist_reference.py \
  --fla-naive <FLA-59413e6-checkout>/fla/ops/gdn2/naive.py \
  --sha256 df0f28d9f22a2c4ea0946adf0f5b947c503a22ee26e9e27da2fa5fa0cac27839 \
  --report <output-json>
```

### A3 上的固定 FLA 对齐

用固定 FLA `59413e6` 的 Triton Ascend 路径执行一个代表用例。q/k/v/b/w 为 BF16，g 为 FP32，
K=48、V=32、cu=[0,16,64]，raw safe gate 的 lower_bound=-5，省略 A_log，状态布局为 VK。
FLA 的 o 与 ht 均有限，对同输入 FP64 参考的最大绝对误差分别为 4.3032e-5、1.5062e-7。
rtol=0.008、atol=0.0005 的诊断比较中，两项正确结果均通过。全零、scale 减半与状态通道错位的对照均被拒绝。
该阈值和输入值域只在这个代表用例试验。后续设备矩阵仍需对其它 dtype、K/V 和特殊边界做对齐。

myenv 使用 Triton 3.2.0。适配仅移除该编译器未识别的 `enable_ubuf_saving` 并设置 `unit_flag=False`，
保持固定源码和计算公式。原始输入、两份输出、复现脚本和日志位于
`tests/atk/chunk_gdn2_fwd/runs/forward_checklist_stage02_20261209/`。
[逐输出指标和证据摘要](evidence/forward_checklist_a3_fla_alignment_20261209.json)

## 2026-12-09 前向扩展设计验证计划

当前处于阶段 03。[扩展设计](design.md#3-验收清单前向扩展设计2026-12-09)已列出旧路径约束、通用模板和单槽资源预算。
现有标杆可作为开发输入。CPU 组合矩阵已运行，新增规格的 A3 设备对齐目前只有 BF16 K48/V32 一例。
先补齐 dtype、最大维度和特殊值的设备参考采数，再执行对应的 DUT 精度验证。设备判定使用 CT 0.6.1 L1。

| 验证分组 | 组合与触发分支 | 依据与判定 |
| --- | --- | --- |
| Host 元数据、API | CPU 镜像有/无，两份值的调用契约；四布局；输入非连续；`scale=None/0/显式数值`；错误 layout、rank、dtype、shape、chunk64 之外、cu 越界/递减、错误 h0 | 核对 Host 得出的唯一规范 cu/ci、容量/有效长度、stride、TilingKey 和错误行为。CPU 镜像时检查不读设备 cu。 |
| 宽度、dtype 与 norm | 10 组 K/V × 3 种 qkv dtype。优先 BF16 K48/V32、K32/V48、K128/V256、K256/V256 及 FP32 K64/V128。raw/gate FP16、BF16、FP32 和混合组合，norm 开/关 | 先查 Q̂/K̂、gk、Aqk/Akk、W/U，再查 delta、h、o、ht。逐输出校验逻辑宽度、dtype、有效区及 CT。至少交叉覆盖正反方向不等维，K 归约大于 64，V 分片大于 128。 |
| Gate 模式与指数 | 预激活/softplus/bounded，safe 开关、可选 A_log/dt_bias、-5/-2/-0.01，特设 `safe=False+bounded`；0 衰减，±80 饱和，-1000 reset 跨 16/32/64 边界 | 对照激活、score 与状态，检查 NaN/Inf。raw safe gate 的 None 和 -5 必须等价。对 reset 用同一有效区比较 CPU 和设备，并确认没有无效的正指数求值。 |
| 序列边界与状态 | 多 batch、奇数 head、T=1/15/63/64/65/70、`cu=[0,16,64]`、首/中/尾空段、总有效 token 为 0、NaN 尾区；h0 有/无，KV/VK | 每个 nonempty chunk 独立有效行和全局索引。空序列 ht 等于 h0 或零。两份仅尾区不同的输入应得到相同有效 o 和 ht。改变未来 token 的成对用例检查前缀 o。 |
| 保存与推理 | `disable_recompute=True/False`，`return_intermediate_states=True` 的推理模式和合法组合，`output_final_state=True/False` | 数据一致性与返回槽判定分开。对 h 校验 dtype、布局和每 chunk 的更新前状态，检查开启缓存不改变 o/ht。 |
| 同步与原路径 | 至少一组单核多 work、跨核 wave、一个 AIV 无有效行、连续不同 shape；分别跑 arch22/35 | 跟踪每阶段第一次生产、最后读取、槽回绕；核对实际路径，执行内存检查和顺序回归。旧路径复跑 27 例精度和同配置性能，参考 [A3 现有结果](../../../../../tests/atk/chunk_gdn2_fwd/A3OPT_27_CASES_PRECISION_AND_PRIOR_PERF_20261203.md)。 |

阶段评审状态：

- R01/R20 已写明通用模板的双 AIV 分片、CG=1 与旧路径的区别。CG 取值和小 head 并行度待上板。
- R03/R08/R11/R17 已核算 K/V=256 情形下的容量与单槽回收条件。各架构的布局和事件分配仍需小样例验证。
- R04/R06/R07/R10/R14 已标明跨 AIC/AIV 数据中转，以及 T 在 L1 驻留的候选。GM 额外搬运和跨核事件由实际指令核验。
- R21 已明确 -1000 reset 处理和有效位 mask。FP32 输入的正增量和三角求解稳定值域需要参考用例覆盖。
- 当前待审项为低层 raw gate 激活编码、两代通信实体及新增规格设备标杆矩阵。此设计还未完成整体评审。

### 2026-12-10 raw safe gate 默认下界

用户确认沿用 KDA 的 `lower_bound=None → -5.0`。CPU 标杆与清单检查脚本已同步。
原先预期拒绝缺省下界的用例改为比较缺省和显式 -5 的 11 个数值输出，要求逐元素完全相同。
新增规格的 60 例 CPU 矩阵、子 chunk 边界、因果性和其余 4 项非法输入均通过，历史 CPU 回归 768/768 通过。
两份报告位于 `tests/atk/chunk_gdn2_fwd/runs/safe_gate_default_20261210/`。

## 2026-12-10 前向接口增量的 A3 实测

基点为 `gdn2-forward-a3-opt` 的 `826e48f3`。使用 myenv、CANN 9.0.0-beta.1 和
`ascend910_93` 构建 wheel，隔离安装后调用 Python Stable 入口。设备加载的 OPP 同时导出原
`aclnnChunkGdn2Fwd` 和带 bounded 标志的 V2 符号。

| 检查 | A3 本轮结果 |
| --- | --- |
| Wrapper 参数校验及 Stub 转发 | 13 项非法参数检查和 4 项转发检查通过。模拟设备边界张量拒绝任何取值，传 CPU 镜像的调用仍正确生成 Host chunk 索引。 |
| 安装后的 Stable 接口 | 20/20 通过，使用 CPU FP64 混合容差或精确比较。覆盖 FP16/BF16/FP32 门控、混合门控 dtype、raw 激活开关、可选 A_log 和推理 h。raw bounded 分别走融合和三算子。 |
| TND 实机等价性 | BF16、K=V=64、H=2、cu=[0,16,65]。CPU 镜像和原读回边界等价，缺省 scale 和显式 K⁻¹ᐟ² 等价，`scale=0` 的 attn_out 全零且状态不变。raw safe gate 的 None 和 -5.0 逐元素一致。 |
| 同一 TND case 的 CT 0.6.1 L1 双标杆 | DUT、CPU FP64 和固定 FLA `59413e6` 输出均有限。attn_out 的小值错误数 DUT 207、FLA 0，小值规则失败。final_state 的最大/平均相对误差比为 8271.28/104.74，超出阈值 5.0/1.5。 |
| 等价的预激活对照 | 将同一 raw g 的 `-2 × sigmoid(g)` 作为已激活 g 走原 aclnn 入口。attn_out 完全相同，final_state 最大绝对差 3.73e-9，CT 复现相同失败项。raw bounded 的 A_log 缺省与显式零完全相同。 |

固定 FLA 使用 Triton Ascend 3.2.0，沿用标杆阶段的编译参数适配，移除不识别的
`enable_ubuf_saving` 并设置 `unit_flag=False`。本轮使用同种子、同输入做三方对照。
CT 与 CPU 混合容差的结果分别记录。预激活对照说明该 CT 失败可在原分支调用方式下复现，
首次产生足以影响 L1 的误差的位置仍待定位。

另用 CPU FP64 做 `g=-1000` 定点 reset 诊断。S=65、H=1，分别在 token 4/20/33 的偶数
K 通道注入 reset，对照同 shape 的无 reset 输入。D64 融合、D128 三算子结果均有限，但
在 Prepare 暴露的 Aqk/Akk 上已有明显偏差。例如 token 20，Akk 的最大绝对差在两条
路径分别为 0.15381、0.07438，对应 attn_out 为 0.01494、0.00837。无 reset 时 D64
的 Akk 最大绝对差约 4.84e-4。该诊断用于核对设计中的分侧指数限幅风险，验收仍需 CT。

原始报告、等价对照、张量、复现脚本和 wheel 已保存在
[`forward_impl_a3_20261210`](../../../../../tests/atk/chunk_gdn2_fwd/runs/forward_impl_a3_20261210/)。
该 wheel 的 SHA256 为 `f904090201d864aa828c9f2dace0d1a171bb3b11bf355ebe83ca974fc14998b0`。
独立 K/V、FP32 QKV、空序列、带无效尾区和 reset 修复属于后续通用模板。
A2/A5 和原 27 例矩阵本轮未复测。

## 2026-12-10 通用前向与 reset 验证

基点 `826e48f3` 加当前 GDN2 改动。A3 使用 `myenv`、CANN 9.0.0-beta.1，
从隔离目录加载新 wheel 和随包 OPP。证据归档在
[`extended_forward_a3_20261210`](../../../../../tests/atk/chunk_gdn2_fwd/runs/extended_forward_a3_20261210/)。

| 检查 | 结果 | 范围 |
| --- | --- | --- |
| Stable wrapper | 13 项异常校验、5 项参数转发通过 | 含 FP32 QKV、K≠V 和重复边界的派发检查 |
| A3 扩展矩阵 | 30/30 通过 | 清单 10 组 K/V × BF16/FP16/FP32，覆盖四种布局、原始与激活门控、±80、尾区和保存量，比较 11 个数值输出 |
| A3 边界与 GVA | 5/5 通过 | 空序列、零 token 容量、NaN 无效尾区、VK 状态、GVA 1:3、归一化保存量、前缀因果性和 `scale=0` |
| A3 旧路径 reset | 3/3 通过 | BF16 D64、FP16 D64 融合以及 BF16 D128 三算子，S=65。Akk 最大绝对差依次为 4.76e-4、8.30e-5、2.84e-4 |
| A3 固定 FLA 双标杆 | 4/4 项 CT 0.6.1 L1 通过 | BF16 K48/V32 与 BF16 D64 packed，均核对 attn_out 和 final_state；后者沿用首轮未通过的相同输入和标杆 |
| A2 | OPP 构建完成 | CANN 9.0.0-beta.1、ascend910b；设备精度待测 |
| A5 | 通用 key 有独立编译证据，完整 OPP 构建受阻 | 见下方分离编译 |

30 组规格、5 组边界和 3 组 reset 使用 CPU FP64 混合容差或逐位核对做开发诊断。
归一化最初使用 Vector Rsqrt，FP32 GVA 用例的 attn_out 最大绝对差为 1.55e-5；
改用 FP32 Sqrt 加倒数后，原用例按原容差通过。两组正式 CT 对比复用了固定 FLA
`59413e6` 的同输入输出和独立 CPU 标杆。27 个原 D128 模型 case 的最新代码精度与性能均待复跑。

### CANNBot 同步审查

`ascendc-sync-audit` 的两份原始报告保留在运行目录。检查 5 个文件，规则扫描器列出 58 条红线候选、
36 条高级别候选和 8 条性能候选，数据流扫描器未列出额外命中。逐条结论尚待核验。
通用路径重点检查 MTE2→V 取数、V→MTE3 输出、MTE3→MTE2 的回读与槽复用，模板 Sync
辅助函数在同一事件上发出并等待。旧路径重点检查 V1 写入的 K/V RHS relay 在 V3/V6 读取前的
就绪顺序，V6 读完后才覆盖同一槽。两份静态报告连同 A3 已执行的边界和跨 chunk 用例一起使用。

### A5 分离编译

默认 CANN beta.1 完整 OPP 在 Bisheng AIV 后端报 `Vector Thread Loops should be in canonical form!`。
用 `826e48f3` 的完整 Prepare 设备源码替换当前同名设备源码，在同一工具链、同一 dtype 编译档位和
原编译选项下单独编译，也复现了同类错误。当前源码在 beta.2 尝试完整编译时，Bisheng frontend
返回 139。之前的 A5 设备性能数据使用 CANN 9.2.1，本机未找到该版本。

另用 `asc_opc --tiling_key=6,7,22` 单独编译新增的 AIV-only 模板，三个 dtype 编译档位均生成
VectorCore 对象文件。该检查用于把新增模板与旧混合核 Prepare 的编译问题分开。
A5 完整 OPP、实际运行和 reset 分支的同步仍需要在目标工具链验证。
