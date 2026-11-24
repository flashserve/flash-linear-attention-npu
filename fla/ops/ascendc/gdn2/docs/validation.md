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
