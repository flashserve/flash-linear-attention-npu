# 基于 KDA 实现 GDN2 前向：源码级修改指南

> 更新日期：2026-11-19。源码基线：本工作树 Git HEAD `67dc99d77381ba5940783626a5a1839ea74ea424`。本文中的源码链接指向当前 KDA 的参考位置与已实现的 GDN2 对应位置；修改应落实到 `fla/ops/ascendc/gdn2/` 下的对应实现或必要的接入文件。
>
> 本文随实现持续更新，同时记录修改地图和实际进度。A3 BF16/D128 已跑通融合与三算子两条路径，Stable 已接入；原13例/143项及本轮融合/选路检查证据分别留存。BF16/FP16、D64/D128 的 C++ 融合前向均已完成四布局代表用例验证；D64 两种 dtype 的 Prepare 各五例S0→S7通过，正常/采数各60项逐位一致。此前Stable安装环境31例/341项CT L1与12项接口检查通过。A2/A5四工程交叉构建通过；当前myenv的A3代表矩阵已完成31例/341项CT L1复测。A2/A5实机正确性结果未计入上述数据，A5实机验证由用户另行执行。2026-11-18 用户确认以 CT 工具为准：CT0.6.1 L1 双标杆是精度通过依据，混合容差只作诊断。这些结果不代表完整目标矩阵或正式 ATK 通过。

## 已实现配置与验证范围

下表概括当前代码支持的主要配置，以及已有设备验证覆盖。**支持范围不等于每个维度做过笛卡尔积穷举**；验证列只陈述实际跑过的代表集。

| 配置项 | 当前实现范围 | 已有验证 |
| --- | --- | --- |
| q/k/v 数据类型 | 三者同 dtype：BF16 或 FP16 | A3 上两种 dtype 均有融合前向验证；BF16/D128 另有三算子路径验证 |
| 特征维度 | `K=V=D`，`D=64` 或 `128`；chunk 固定为 `64` | 两种 D、两种 dtype 均有融合前向代表验证；D64 的 BF16/FP16 Prepare 均完成五例 S0→S7 检查 |
| qkv layout | BSND、BNSD、TND、NTD；由公开 `layout` 参数指定 | BF16/FP16 × D64/D128 的 C++ 融合前向均覆盖四种 layout 代表用例；Stable 矩阵也覆盖四种 layout |
| 门控 layout | `cu_seqlens=None` 时 g/b_gate/w_gate 为 BSND；提供 `cu_seqlens` 时为 TND。门值 b/w 直接按 FLA 语义使用；raw-g 可走 softplus 或 safe-gate 激活 | A3 Stable 矩阵覆盖两类门控模式；raw-g 的 softplus/safe-gate × 两种 dtype × 两种 D 共 8 个组合、88 项 CT L1 检查通过 |
| 序列形态 | 定长 batch；或由 `cu_seqlens` 描述的 packed 多序列变长输入，chunk 按每条序列独立划分 | 代表矩阵含定长和 packed/变长用例；不代表所有长度、序列数与 layout 的组合都已测 |
| 注意力头关系 | 当前项目书验收 case 按同头配置（`HV=HK`）：项目书只列一个 `head_num`，留存的 [27 例清单](../tests/atk/chunk_gdn2_fwd/model_cases.json#L1)也标记 `HK_equals_HV: true`。GQA/GVA 不属于这批 case 的验收要求 | 另有 `B=2, HK=1, HV=3` 的 GVA 接口/数值点检，使用 CPU FP64 混合容差；它是额外扩展检查，不是项目书指定 case 的 CT L1 结果，也不改变本项目按 `HV=HK` 验收的范围 |
| 执行路径 | 组合路径只用于 BF16/D128：默认配置下工作量达到 `4096`，或启用非默认 Q/K norm、epsilon、`use_exp2=False` 时走 Prepare→ChunkFwdH→Finalize；其余已支持配置走融合路径 | A3 已分别验证融合和组合代表用例；Stable 的31例/341项 CT L1 全通过。选路另有 msprof 核心 kernel 发射记录，不作为性能结论 |
| 芯片实现族 | A2/A3 使用 arch22；A5 使用 arch35 | A2/A3/A5 均完成对应工程交叉构建；当前本机设备精度矩阵是 A3，A2/A5 实机正确性不计入上述通过数 |
| 精度判据 | CT 0.6.1 L1 双标杆；混合容差只作开发诊断 | 当前 A3 Stable 代表矩阵31例、341项输出检查全部通过；这不是正式 ATK 验收，也不代表完整模型集通过 |

接口与选路限制、输入输出形状以及每份报告的具体范围见后文和 GDN2 `docs/api.md`、`docs/validation.md`；若表格中的“支持”与后续实现状态有差异，以代码和对应设备报告为准。

## 修改层级总览

从 KDA 适配 GDN2 的改动按调用链分布在以下层级。核心新增工作集中在 GDN2 Prepare 的数学与 kernel；其余层负责把新输入/属性传到 kernel、选择执行路线并接上可复用后端。

| 层级 | 主要修改内容 |
| --- | --- |
| Python wrapper | 增加 `npu_chunk_gdn2_fwd` Stable 入口；接收 `q/k/v/g/b_gate/w_gate`，校验 BF16/FP16、D=64/128、layout 和 chunk_size；把 `cu_seqlens`、raw-g 选项、保存输出选项传给 C++ Stable；按能力与工作量选择融合或组合路线。无新增 ctypes wrapper。 |
| C++ Stable 适配 | 新增 GDN2 schema 和 boxed adapter；解析四值 qkv layout，推导输出形状、可选槽位和 workspace 参数；按相同条件选择融合入口或 Prepare→ChunkFwdH→Finalize 组合入口。既有 KDA Stable ABI 不变。 |
| ACLNN/L2 Host 适配 | 新增 GDN2 前向与 Prepare 的参数校验和执行器编排；处理输入连续化、layout 到内部格式的转换、门控 FP32 输入、内部张量分配及输出回写；在组合路线中依次调用 GDN2 Prepare、GDN FwdH 和 KDA Finalize。 |
| Op 定义与 InferShape/InferDataType | 为 GDN2 注册输入、属性、输出及类型/形状推导；区分 qkv layout 与由 `cu_seqlens` 决定的门控 rank；派生 attn、状态、中间保存量和 workspace 所需的 shape/dtype。 |
| Host tiling | 校验 D=64/128、chunk_size=64、head 与序列元数据；按每条变长序列计算 chunk 数和任务量；设置核心数、模板 key、workspace 区间及 arch22/arch35 分派，并限制组合路径的能力范围。 |
| GDN2 Prepare kernel | 新增 arch22/arch35 的 Vector/Cube 实现；处理 Q/K norm、raw-g 激活与 cumsum、逐通道擦除门 `b_gate`、逐通道写入门 `w_gate`，生成 Aqk/Akk/W/U 等后续阶段输入。score、solve、RHS 的关键累积采用 FP32。 |
| GDN2 融合 kernel 与后端 | 新增 `ChunkGdn2Fwd` 单核心 launch 路径，在同一 kernel 内执行 Prepare、FwdH、Finalize，以全核屏障保护阶段间 GM 数据依赖；调用 GDN CATLASS FwdH 和 KDA Finalize 的设备端实现。组合路线则由 Host 分别 launch 三个核心算子。 |
| 构建接入与验证 | 新增 GDN2 CMake/OPP/Stable 构建登记、A2/A3/A5 交叉构建和 CT 双标杆测试资产。为 CANN 9.0 A5 编译兼容，在既有 GDN FwdH、KDA Finalize 入口各加一行兼容头文件 include；没有改变这两个算子的数学或公开 ABI。 |


2026-11-18：GDN2 的 AIC/AIV 任务划分沿用 KDA：一个 AIC 下的两个 AIV 分别负责完整 head。文中“R01 例外”只表示这项映射不同于仓库通用 R01 的“两 AIV 横切同一任务”，不是偏离 KDA。另有一项 GDN2 特有的资源取舍：b_gate/w_gate 需要在 UB 中以 FP32 驻留，因此每个 AIV 只启用一个计算 bank，原第二 bank 的空间用于门控数据；并行组宽从 KDA 的 4 缩为 2。这可能减少在途工作量，属于正确性优先的资源选择，不改变数学计算；当前没有性能数据判断其影响。用户要求先完成昇腾正确性，性能基线延后。详见[实现设计](../fla/ops/ascendc/gdn2/docs/design.md#L28)。

2026-11-18 实现进度：新增独立 [GDN2 Prepare 工程](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/CMakeLists.txt#L1)，不改动既有 KDA ABI。当前完成私有 Prepare 的 q/k/v/g/b_gate/w_gate 参数及 12 个内部输出定义，去掉标量 beta 的公开属性和输出；组合 L2 已负责将原始 layout 规范成内部 BNSD、门控转为 FP32。私有 `stop_stage` 仅供开发期采数，不增加公开前向参数。Host 仅放行当前已编码的截止 Stage，防止尚未验证的后续 KDA 脚手架被当成 GDN2 数学执行；当前 A3 已实现 BF16/D128 三算子及 BF16/FP16、D64/D128 融合前向，实际覆盖见最新汇总。

Stage0 已在 A3 构建并运行：5个case、25项真实输出的混合容差和CT0.6.1 L1阶段检查通过；
同核slot复用记录通过（24核/40work/60活跃AIV记录，单槽实际使用2次）。
新增的 [GDN2 L0 JSON登记](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/chunk_gdn2_fwd_prepare.cpp#L1)
修复当前CANN数字名称转换与构建文件名不一致，未修改公共命名规则。
Stage0–7 的 A3 五例局部检查及前序回归已通过；固定 FLA 首次发现的 Aqk/Akk L1 失败已通过 S1/C2 FP32 修订解决。原 BF16/D128 组合13例/143项之后，已补融合路径、D64/FP16和安装后Stable矩阵；A5代码及交叉构建已补齐，A2/A5尚未在本轮设备环境完成实机验证。

- [算子定义](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_def.cpp#L1)：两门分别为 K/V 维 FP32 内部输入，无标量 beta 激活接口。
- [Host tiling](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_tiling.cpp#L1)：校验内部 BNSD、cu/规范 chunk_indices，按每组两个 HV 分配任务与 workspace；这是内部实现约束，不改变四种公开 qkv layout 的目标。
- [A2/A3 V0 与采数路径](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L1)：保留 Q/K norm 和 g 变换/cumsum，独立搬入逐通道擦除门，使用原第二 bank 预算；开发路径不等待未运行的 Cube 阶段。
- [C++ 采数程序](../tests/atk/chunk_gdn2_fwd/dev/prepare_probe.cpp#L1)、[Stage0 双 CPU 标杆检查](../tests/atk/chunk_gdn2_fwd/dev/stage0.py#L1)：直接调用私有 ACLNN，不接入 ctypes。Stage0 的 CPU FP32 bench 用于定位，不冒称固定 FLA 整算子验收；实际构建、NPU 和 CT 结果继续记录在 [validation.md](../fla/ops/ascendc/gdn2/docs/validation.md#L1)。


## 实施进展：随每项改动更新

| 编号 | 实际改动及跳转 | 验证与当前状态 |
| --- | --- | --- |
| I01 | 新增 [CPU 输入规范化](../tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py#L48)，独立处理 qkv layout 与 cu 驱动的门控布局 | CPU 路径支持定长/变长、初始状态、state_v_first、raw-g 与 Q/K L2Norm；这是候选标杆，不是 NPU 实现 |
| I02 | 新增 [逐 token 递推参考](../tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py#L144)和 [chunk/WY 参考](../tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py#L166) | 两种数学实现分开计算；chunk 参考提供 gk/Aqk/Akk/W/U/qg/kg/v_new/h，用于后续逐 Stage 对齐 |
| I03 | 新增 [CPU 检查程序](../tests/atk/chunk_gdn2_fwd/scripts/check_cpu_reference.py#L36) | 已运行 96 组组合，覆盖 K=V=64/128、BF16/FP16 输入、四种 qkv layout、cu 有/无、长度 1/64/65；对照固定 FLA 的原始 `naive.py` 在 CPU 执行结果 |
| I04 | [完整 GDN2 L2](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L65)、[C++ Stable](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L50)、[Python wrapper](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1276) | A3 BF16/FP16、D64/D128 融合与 BF16/D128 组合已接入；此前安装后Stable31例/341项CT L1通过 |
| I05 | 新增 [接口契约草案](../fla/ops/ascendc/gdn2/docs/api.md#L1)、[开发期验证记录](../fla/ops/ascendc/gdn2/docs/validation.md#L1)和 [CPU 检查结果](../fla/ops/ascendc/gdn2/docs/evidence/cpu_reference_20261117.json#L1) | 已记录用户确认事项、待收敛边界和实际 CPU 对照证据 |
| I06 | 新增 [固定 FLA Triton 参考执行器](../tests/atk/chunk_gdn2_fwd/scripts/run_fla_triton_reference.py#L20)及 [实际运行摘要](../fla/ops/ascendc/gdn2/docs/evidence/fla_triton_probe_20261117.json#L1) | 固定版本 FLA 已实际在 Triton Ascend 路径采集参考；这些参考执行本身不是 DUT 验收，D128完整DUT的L1证据另见当前汇总 |

用户最新指示：当前先在昇腾保证精度和正确性，使用 CT 双标杆；H200 性能基线延后。

### 本轮增量：为融合路径准备 FP16 前端

FP16/D64 已通过 GDN2 融合后端复用通用 Finalize 模板并验证。现有独立 KDA
Finalize 仍限 BF16/D128，因此 GDN2 三算子路径继续保留这一能力限制。

- **Host/类型推导层**：[op 定义](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_def.cpp#L11)
  增加 FP16 输入/输出组合；[InferDataType](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_infershape.cpp#L231)
  的低精度输出跟随 q dtype；[私有 ACLNN](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd_prepare.cpp#L64)
  独立检查 q/k/v 同 dtype。
- **模板分派层**：[tiling key](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_tiling_key.h#L11)
  新增 FP16 布尔轴，共 24 个模板；[kernel 入口](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare.cpp#L11)
  将其传入 CompilePolicy。
- **arch22 Vector/Cube 层**：[Vector 类型](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L25)
  与 [Cube 类型](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_cube.h#L24)
  使用 DataT=half/bfloat16_t。q/k/v、norm 保存量、Aqk/Akk、Qg/Kg/W/U 跟随 DataT；
  score、solve、RHS 保持 FP32；Fixpipe 按 DataT 选择转换方式。两种存储均为 2 字节，
  本增量不增加 UB/L1/GM slot 容量，也不改变 ready/free 同步。
- **开发测试层**：[dtype 合同](../tests/atk/chunk_gdn2_fwd/dev/prepare_dtype.py#L1)
  根据留存输入解码真实存储类型，FP16 预先固定混合容差为 1e-3/5e-5，CT0.6.1
  使用 float16 默认 L1 规则。现已完成五例 S0→S7 逐阶段检查、60 项正常/采数输出逐位一致，
  以及固定 FLA 的 gk/Aqk/Akk/W/U/Qg/Kg 七项混合容差与 L1 检查；
  [实际摘要](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fp16_summary_20261118.json#L1)。

融合路径本轮另新增 [私有 Host 工程](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_host/CMakeLists.txt#L8)、
[融合入口](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd.cpp#L15) 和
[复用后端](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd_backend.h#L1)。
一次 launch 内先运行 GDN2 Prepare，再经全核屏障接 CATLASS FwdH 和 KDA 通用 Finalize。
这是对 KDA 融合路径的 GDN2 前端适配，未转调 KDA 的标量 beta 前端。BF16/D128 四种 layout
的 C++ 融合前向已通过44项输出检查；Stable 的融合/组合两路各11项也通过。
[实际发射记录](../fla/ops/ascendc/gdn2/docs/evidence/route_dispatch_20261118.json#L1)来自 msprof：
融合为一个 ChunkGdn2Fwd 核心 kernel；组合为 Prepare/FwdH/Finalize 三个核心 kernel，
另有记录在案的必要转置辅助 kernel。采样只用于核实选路，不作为性能达标证据。

精度判据补充：`rtol=1e-3、atol=5e-5` 是开发者自行预设的 FP16 诊断值，**不是项目书或
CT 工具规定的阈值，也不是用户确认的验收容差**。首个 FP16 融合用例的11项 CT L1 全部通过；
这组临时混合容差下 DUT 与固定 FLA 的状态均有少量超限，
[原始失败记录](../fla/ops/ascendc/gdn2/docs/evidence/forward_fused_fp16_mixed_failure_20261118.json#L1)
和 [对照定位](../fla/ops/ascendc/gdn2/docs/evidence/fp16_state_tolerance_diagnosis_20261118.json#L1)
保留。用户随后明确“以ct工具为准”，故后续脚本以 CT L1 判定精度，混合误差照常记录，不放宽或隐藏原始诊断值。

### 本轮增量：D64 原生 GM 布局与同步修订

D64 的 GM 输入、公开保存量和状态均保持真实 64 维；Prepare 内部沿用 128 lane tile，
在 UB 搬入时补零，写回时只存 64 个有效通道，没有新增 GM padding tensor。

- **Host/tiling 层**：新增 `headDim`，按 64/128 推导公开 shape、GM 步长和融合后端参数；
  Prepare 内部 slot 仍使用既有 128 维容量。
- **Prepare Vector 搬运层**：[LoadRows128/StoreRows128](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L111)
  将真实通道数与内部行宽分开。q/k/v、g/b/w 逐 tensor 搬运，补零通道不参与公开输出。
- **Prepare 同步层**：[S1 trace 写回完成事件](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L404)
  增加 MTE3→Vector 完成等待。D64 新增的 gate Vector 补零会复用 sharedG，原 MTE3→MTE2
  事件只约束后续搬入，不能阻止 Vector 提前覆盖尚未读完的 trace。原五例中的 reuse 在
  S1 有24条记录的 magic 被覆盖；同输入使用新包复测后60条记录完整，当前继续 S0→S7 回归。
  [修复前后证据](../fla/ops/ascendc/gdn2/docs/evidence/d64_trace_reuse_fix_20261118.json#L1)
  同时校验留存输入摘要一致。

D64 的五例 S0–S7 已全部通过（[35次截止运行汇总](../fla/ops/ascendc/gdn2/docs/evidence/prepare_bf16_d64_stages_20261118.json#L1)），
正常/采数的60项输出逐位一致（[报告](../fla/ops/ascendc/gdn2/docs/evidence/prepare_bf16_d64_normal_vs_trace_20261118.json#L1)）。
四种 layout 的 C++ 融合完整前向44项 CT L1 均通过（[报告](../fla/ops/ascendc/gdn2/docs/evidence/forward_bf16_d64_20261118.json#L1)），
同一固定 FLA 变长输入的 Prepare 七项 CT L1 通过（[报告](../fla/ops/ascendc/gdn2/docs/evidence/prepare_bf16_d64_fixed_fla_20261118.json#L1)）。
FP16/D64 同样完成五例 S0→S7（[报告](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fp16_d64_stages_20261118.json#L1)）、
60项正常/采数一致性（[报告](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fp16_d64_normal_vs_trace_20261118.json#L1)），
以及固定 FLA Prepare 七项和完整前向四布局44项 CT L1（[前向报告](../fla/ops/ascendc/gdn2/docs/evidence/forward_fp16_d64_20261118.json#L1)）。
FP16/D128 四布局44项回归也通过（[报告](../fla/ops/ascendc/gdn2/docs/evidence/forward_fp16_d128_20261118.json#L1)）。
Stable 完整 wheel 安装后16个基本组合与4个非连续输入用例，共220项 CT L1通过
（[报告](../fla/ops/ascendc/gdn2/docs/evidence/stable_matrix_20261118.json#L1)）；
另有12项接口/分支检查通过（[报告](../fla/ops/ascendc/gdn2/docs/evidence/stable_contract_matrix_20261118.json#L1)）。正常/采数一致性使用
[独立执行检查](../tests/atk/chunk_gdn2_fwd/dev/check_normal_vs_trace.py#L1)，先要求 stop=8 的 S7
检查通过，再以相同输入运行 stop=7 并比较全部12项真实输出。

### 本轮增量：Stable 范围放行

- **Python wrapper 层**：[GDN2 dtype/维度校验](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1301)
  从 BF16/D128 扩为同 dtype 的 q/k/v、K=V=64/128、BF16/FP16。
- **C++ Stable 适配层**：[相同范围校验](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L100)
  同步接受 kHalf/kBFloat16 和64/128；公开签名及参数顺序不变，未新增 ctypes。
- **选路层**：沿用已实现的 L2 能力/工作量分派，FP16或D64走融合；BF16/D128 的非默认
  norm/epsilon/use_exp2 与足够大工作量可走三算子。其他 dtype/维度的非默认组合仍由 Host 拦截。

本增量已完成完整 wheel 安装后的 Stable 实测：20例/220项 CT L1 通过。
[wheel 与实际加载文件摘要](../fla/ops/ascendc/gdn2/docs/evidence/stable_matrix_wheel_20261118.json#L1)、
[OPP 逐文件校验](../fla/ops/ascendc/gdn2/docs/evidence/stable_matrix_artifact_md5_20261118.txt#L1)、
[已安装头文件 ABI 核对](../fla/ops/ascendc/gdn2/docs/evidence/stable_matrix_installed_abi_20261118.json#L1)
均已留存。raw-g 的 softplus/safe × BF16/FP16 × D64/D128 八个组合、88项 CT L1 已通过
（[报告](../fla/ops/ascendc/gdn2/docs/evidence/stable_raw_gate_matrix_20261118.json#L1)）；
参考执行器直接调用固定 FLA 的原生 raw-g 路径，不以 CPU 激活替代原参考。
另有[8项调用前参数校验](../fla/ops/ascendc/gdn2/docs/evidence/stable_validation_matrix_20261118.json#L1)通过。
当前继续验证无初始状态和模型case13 shape，不据此声明全部属性或正式 ATK 通过。

本轮新增 I07–I09：

- I07：[门控 dtype 全组合 CPU 检查](../tests/atk/chunk_gdn2_fwd/scripts/check_cpu_reference.py#L36)，768 组对照通过；[原始报告](../fla/ops/ascendc/gdn2/docs/evidence/cpu_gate_dtype_matrix_20261117.json#L1)。在原 96 组几何/布局组合上系统覆盖 g/b/w 各自 BF16/FP32 的八种组合。FP64 chunk 与逐 token 输出/状态最大绝对差为 `2.78e-17/3.30e-16`；对固定 FLA naive FP32 为 `6.25e-9/7.50e-8`。仍为 CPU 对照。
- I08：[固定 FLA 中间量采集](../tests/atk/chunk_gdn2_fwd/scripts/run_fla_triton_reference.py#L20)，[采集摘要](../fla/ops/ascendc/gdn2/docs/evidence/fla_triton_stages_20261117.json#L1)。单个 BF16、D=64、S=16 参考 case 的 Aqk/Akk/qg/kg/h 与 CPU 真值直接转为 BF16 完全一致；W/U 还包含额外的中间舍入差异。该观察不证明 FLA 有数学错误，不自动改变容差。执行器已增加维度、dtype、多序列长度和 state_v_first 选项。
- I09：[CT 双标杆入口](../tests/atk/chunk_gdn2_fwd/scripts/run_dual_benchmark.py#L23)与[测试数据目录说明](../tests/atk/chunk_gdn2_fwd/RUNS.md#L1)。默认 test 为 CPU chunk 候选（转换到公开输出 dtype），gt 为独立 CPU 逐 token FP64，bench 为实际固定 FLA Triton 输出；本例 attn_out/final_state 的 CT L1 均 PASS，[报告](../fla/ops/ascendc/gdn2/docs/evidence/ct_cpu_candidate_single_20261117/dual_benchmark_report.json#L1)明确 `ascendc_acceptance=false`。真实 DUT 模式要求同一输入文件摘要及 AscendC 角色标记，缺失输出直接报错。

本轮变长参考补测：`B=1,T=130,H=2,K=V=128`、长度 `[1,64,65]`、BF16、state_v_first=True 的固定 FLA 调用未在外部时限内返回；[原始超时摘要](../fla/ops/ascendc/gdn2/docs/evidence/fla_varlen_timeout_20261117.json#L1)。逐阶段诊断确认 cumsum/intra 返回、停留在 FwdH 调用内，[诊断摘要](../fla/ops/ascendc/gdn2/docs/evidence/fla_varlen_trace_timeout_20261117.json#L1)。尚未区分编译与设备执行耗时，没有该例的精度/性能结论。自己的测试进程退出后已通过 npu-smi 确认设备 0 无本次进程。CT 全零输出负例被拒绝，[负例报告](../fla/ops/ascendc/gdn2/docs/evidence/ct_cpu_candidate_single_20261117/zero_output_negative.json#L1)；不同输入摘要也已验证会报错。

I10：同一 K=V=128、长度 `[1,64,65]` 的参考在 FwdH `unit_flag=False` 后完成，含 JIT/诊断同步约 `11.78s`（不是性能基线）；[参考摘要](../fla/ops/ascendc/gdn2/docs/evidence/fla_varlen_unit_off_20261117.json#L1)保留两个编译适配。输出/最终状态最大绝对差为 `8.33e-5/7.49e-4`、全部有限，原始 initial_state 未修改。[对应 CPU 候选 CT 双标杆](../fla/ops/ascendc/gdn2/docs/evidence/ct_cpu_candidate_varlen_20261117/dual_benchmark_report.json#L1)的两项 L1 均 PASS，仍明确不是 AscendC DUT 验收。这个对照说明当前旧 Triton 环境的调度选项影响参考可运行性，不能将超时直接归为 GDN2 公式错误，也不代表原配置在其它工具链必然失效。

I11：固定 FLA 实际在昇腾完成四个代表 case，覆盖 `D=64/128 × BF16/FP16`。其中 D=128 使用长度 `[1,64,65]` 的三条序列及 state_v_first，FP16 D=64 使用 S=65 跨 chunk。各 case 的 CPU 候选 attn_out/final_state CT L1 全部通过，共 8 项；[四例摘要与报告目录](../fla/ops/ascendc/gdn2/docs/evidence/reference_matrix_20261117/summary.json#L1)。这只是标杆阶段的代表性对齐，不是完整分支、27 个模型 case 或 AscendC 交付验收。FP16 首轮采数碰到 60 秒总时限，Python 栈显示包含实际编译；保留日志后，利用编译缓存重跑完成，不把它记为设备精度失败。

I12：对照 KDA [Host 开关校验](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L516)，修正 [CPU 标杆 raw-g 参数处理](../tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py#L106)：关闭 use_gate_in_kernel 时不让 safe_gate/A_log/dt_bias 改变已激活 g；启用 safe raw-g 时 lower_bound 限定为 `[-5,0)`。同步接口草案。重新执行全部 768 组通过，非法输入拒绝增至 5 个，新增忽略未启用 raw-g 参数的等价性检查。没有改动既有 KDA。

I03 结果：FP64 chunk 与独立 FP64 逐 token 递推的输出/最终状态最大绝对误差分别为 `2.09e-17`、`2.02e-16`；与固定 FLA naive 的 FP32 输出/状态分别为 `5.65e-9`、`5.46e-8`。检查使用混合容差：CPU 代数 `rtol=1e-10, atol=1e-11`，FLA naive 对照候选 `rtol=2e-4, atol=2e-6`。这些数值不是 NPU 验收阈值，不替代固定 FLA Triton、ct L1 或设备证据。

每完成一项实现，在这里记录文件、对应 L/G/D 修改项、实际执行的检查和剩余问题；下文尚未实现的描述仍按修改计划理解。

I06 原始运行被当前 Triton 3.2 不支持的 `enable_ubuf_saving` 编译选项拦截。参考执行器明确记录移除这一编译提示的运行时 adapter，不改原始 FLA 数学或源文件。适配后实际输出/最终状态与 CPU FP64 的最大绝对差为 `8.44e-5`、`8.48e-4`；只记录观测值，未据此放宽容差，也没有作 L1 达标判断。I03 另补充 4 个非法输入拒绝及 gk 两种指数编码的数学一致性检查，结果已归档。

# 第一部分：layout 导致的改动

## 1. 最新约定与修改边界

| qkv 的 `layout` | q/k 的 shape | v 的 shape |
| --- | --- | --- |
| BSND | `[B,S,N,K]` | `[B,S,N,V]` |
| BNSD | `[B,N,S,K]` | `[B,N,S,V]` |
| TND | `[T,N,K]` | `[T,N,V]` |
| NTD | `[N,T,K]` | `[N,T,V]` |

| `cu_seqlens` | g、b_gate 的 shape | w_gate 的 shape | 序列解释 |
| --- | --- | --- | --- |
| 未传入 | `[B,S,N,K]` | `[B,S,N,V]` | rank-4 qkv 按 B 条定长序列；rank-3 qkv 按 B=1、S=T 对齐门控 |
| 传入 | `[T,N,K]` | `[T,N,V]` | 由累计长度给出每条序列边界；rank-4 qkv 沿用 KDA 的 B=1 容器限制，其 S=T |

这里用 N 表示对标 GDN2 的共同 head 数，KDA 原实现中的 HK/HV 分组能力不能据此自动变成 GDN2 的支持声明。K/V 是特征宽度符号，也不表示本次自动扩展到任意宽度。

四种 qkv layout 与是否传入 `cu_seqlens` 分别判断。比如 NTD qkv 配变长时，q/k/v 是 head-major，三份门仍是 TND；不传 `cu_seqlens` 的 TND qkv 对应单条序列，门按 `[1,T,N,D]` 的 BSND 形状校验。以上是最新规则的 shape 展开；实现时不得悄悄按门的 rank 覆盖规则。

传入 `cu_seqlens` 时，T 是所有有效 token 总数，序列 i 的起点为 `cu[i]`，长度为 `cu[i+1]-cu[i]`。本篇不引入 B>1、带 padding 的 rank-4 qkv 与去 padding 门控之间的新映射；此处 B=1 限制来自现有 KDA 校验。空数组不作为第三种布局模式，应在入口明确规范化或拒绝。

本部分只列原始输入的布局解释、校验和寻址变化。增加 b_gate/w_gate 输入、K/V 向量搬运和门控乘法归第二部分。公开返回内容沿用 KDA 约定；输出 rank 从 qkv 推导，不能由门控 rank 决定。原有逐输入连续化策略继续使用，公开不新增 stride 参数；真正需要改的是连续化之后门控地址不能再服从 qkv 的布局。

## 2. Python wrapper 与 C++ Stable 适配层

**L01 — 保留一个 layout，修正门控校验的依据**

代码位置：[KDA Python wrapper，1323 行](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1323)、[公共 layout 编码，66 行](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L66)。

KDA 当前处理：wrapper 接收一个 `layout`，编码后传 dispatcher；qkv 与原 g/beta 的同布局假设主要在下层校验。

GDN2 的具体修改描述：GDN2 wrapper 仍只传一个四值 layout。门控 rank 根据 `cu_seqlens is not None` 解释，不能把公共 layout 编码用于门控。规范化 cu/chunk_indices 时避免用 Tensor 的隐式布尔值判断是否传入；cu 的合法性与布局推断分开校验。新增两门参数的传递见 G01。

**L02 — Stable 层分开 qkv shape 与门控 shape**

代码位置：[qkv rank 与轴推导，99 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L99)、[输出分配，121 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L121)、[两路 aclnn 选择，185 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L185)。

KDA 当前处理：通过一个 layout 计算 qkv 的轴、物理 batch、输出 rank，再将同一 layout 字符串交给所选 aclnn。

GDN2 的具体修改描述：qkv 继续使用现有 layout 算术；在 GDN2 下层独立检查门控的 BSND/TND shape。两路调用都传同一份 cu 元数据，公开仍只有一个 layout。不能把 cu 非空当作 qkv 必为 rank-3，也不能把 NTD 当作门控 NTD。输出、final_state 和 h 按 qkv rank/逻辑序列数及 chunk 元数据分配，不因门控 rank 切换。

## 3. aclnn/Host 校验与编排层

**L03 — 替换 qkv/g 共用 rank、shape 的判断**

代码位置：[组合/融合共用 shape 解析，274 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L274)、[rank-4 变长容器限制，502 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L502)。

KDA 当前处理：`ResolveShapeInfo` 要求 q/k/v/g 同 rank，并在每个 layout 分支中把 g 当作与 qkv 相同轴顺序。

GDN2 的具体修改描述：GDN2 先按 layout 提取 qkv 逻辑维度，再按 cu 是否传入校验三份门的 BSND/TND shape。解除 g 必须与 q 同 rank、同轴顺序的假设。保留现有 rank-4 变长 B=1 容器边界；TND/NTD 无 cu 时，将 qkv 的 T 对齐到门控 BSND 的 B=1、S=T。门的特征维检查见 G03。

**L04 — 融合路径入口的转置分别处理 qkv 与门控**

代码位置：[融合路径 qHead/gHead 规范化，717 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L717)、[raw-g cumsum tiling 组装，141 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h#L141)。

KDA 当前处理：TND 分支同时将 q/k/v/g 转为 head-major；BSND 保留 qkv sequence-major；其后 `MakeGateTiling` 把 qkv 的 inputRank/inputSequenceMajor 带给 g 的处理。

GDN2 的具体修改描述：GDN2 分别规范化 qkv 与门控：门为 BSND/TND，由 cu 推断，不能套 NTD/BNSD 的 qkv 分支。可在 GDN2 Host 中将门独立转为融合实现要求的 head-major view/数据，或为设备增加内部 gate 顺序信息；本文以保留 sequence-major 原始门、修改设备地址为修改地图。raw-g cumsum 的源 rank/顺序必须同步独立，不能只改 b/w 地址而漏掉 g。内部规范化或转置的实际成本纳入整链。

**L05 — 三算子编排保留两组输入真实 view**

代码位置：[元数据规范化与中间量分配，129 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L129)、[Prepare 调用，218 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L218)。

KDA 当前处理：组合入口规范化各 tensor 元数据，并向 Prepare 传一份 layout；原 Prepare 假设其原始输入遵从同一布局。

GDN2 的具体修改描述：公开 L2 按 layout/cu 分别解析 qkv 与门，逐 tensor 连续化，并按各自真实轴顺序转置为内部 rank-4 BNSD；门另行转成内部 FP32。私有 Prepare 接收这些规范输入，不再解析原始两组布局。不能仅 reshape 门而不搬动数据。后两算子消费规范中间量，不需要接收原始门布局。这是当前实现设计，替代此前在私有 Prepare 内直接解释两组原始布局的建议。

## 4. Prepare Host、InferShape 与 tiling 层

**L06 — Prepare 的 Host 与 tiling 独立解析门控**

代码位置：[独立 Prepare shape 校验，350 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/aclnn_chunk_kda_fwd_prepare.cpp#L350)、[Prepare tiling shape 校验，104 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp#L104)、[cu 识别，228 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp#L228)、[InferShape，169 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_infershape.cpp#L169)。

KDA 当前处理：Host/tiling 用一个 layout 联合判断 qkv/g/beta；InferShape 则主要从 q/v 和 layout 生成规范输出。

GDN2 的具体修改描述：原始 BSND/TND 门的校验放在公开 L2，依 cu 有无判断；私有 Prepare Host/InferShape/tiling 统一校验规范化后的 BNSD rank-4 输入、逻辑 head/特征维和 cu/chunk_indices。不能将公开门的 TND rank 直接传入内部固定 BNSD 的接口。私有入口同样保留自身完整校验，不能只依赖公开 wrapper。输入索引变化归 G06。

## 5. Prepare kernel 参数与地址计算修改位置

组合路径当前把原始 layout 适配放在 L2：q/k/v/g/b/w 分别连续化、必要时转置，私有 Prepare 的输入全部是 rank-4 BNSD。因而此前 L07–L09 所列“在组合 Prepare 内分开解释原始 qkv/g 地址和 DMA stride”的方案已被替代，不再作为该 kernel 的 layout 修改项。门从标量变为向量的参数和地址变化仍须实现，归第二部分。

下列公式说明 L2 必须正确解释的原始输入；它们不是当前内部 BNSD Prepare 可以直接套用的源地址。融合路径若保留原始 sequence-major 门输入，仍需完成第 6 节的独立门地址适配。

### 5.1 连续化后的地址公式

以元素数为单位，d 是 channel，n 是 head：

```text
qkv BSND: ((b*S+s)*N+n)*D+d
qkv BNSD: ((b*N+n)*S+s)*D+d
qkv TND : (t*N+n)*D+d
qkv NTD : (n*T+t)*D+d

无 cu 的门 BSND: ((b*S+s)*N+n)*D+d
有 cu 的门 TND : (t*N+n)*D+d
```

变长序列 i、序列内第 s 个 token 对应 `t=cu[i]+s`，不是 `i*S+s`。qkv 为 rank-4 变长容器时 b=0、S=T。对门使用 D=K 或 V 时，它们的 token 行间隔都是 N*D；对 head-major qkv，该间隔是 D。DMA 参数仍须按照具体 API 的字节/块单位填写。

例：`cu=[0,3,5]`、N=2、K=128，qkv 为 NTD。访问第二条序列的第 0 个 token、head=0、channel=0，t=3。q/k 偏移为 `(0*5+3)*128=384`，门偏移为 `(3*2+0)*128=768`。两条序列各一个 chunk，不能把 5 个 token 合成一条序列递推。

## 6. 融合路径的 layout 修改位置

**L10 — 融合路径 raw-g cumsum 的源布局**

代码位置：[GateRuntimeTiling 生成，141 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h#L141)、[cumsum 门控搬运，290 行](../fla/ops/ascendc/kda/kda_gate_cumsum/op_kernel/kda_gate_cumsum_kernel.h#L290)。

KDA 当前处理：融合实现通过 GateRuntimeTiling 复用 KDA gate-cumsum kernel 的工程代码，源 rank 与顺序来自原共同 layout。

GDN2 的具体修改描述：GDN2 组装 gate tiling 时，源布局按 cu 判成 BSND/TND，内部 gk 输出继续按消费者契约组织。此处的 `inputSequenceMajor` 必须是门源顺序，不能沿用 qkv BNSD/NTD 的 false。A5 computeGateInPrepare 分支还需同步修正内联 raw-g 的地址，见 L11。若复用公共 cumsum helper，限定修改在 GDN2 适配中，避免改变 KDA 的原有行为。

**L11 — 融合 Prepare 的 raw-g 与门控源地址**

代码位置：[A2/A3 QOffset/KVOffset，304 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L304)、[A5 输入地址，1021 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L1021)、[A5 预取 q/k/g 与 seed 数据，1332 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L1332)。

KDA 当前处理：融合 Prepare 使用 qkv 顺序标志解释相关原始输入；A5 同时存在内联 gate、score 和 direct seed 预取。

GDN2 的具体修改描述：逐一拆开 qkv 源地址与 raw-g 源地址；已计算的 gk、W seed 等内部 head-major 地址不能被误改成原始门地址。A5 内联 gate 搬运固定按门的 N*K token 间隔，原始两门固定 sequence-major。A2/A3 的独立 cumsum 输出与 Prepare 读取要保持一致。标量 beta 改向量属于第二部分。

## 7. 变长元数据衔接与后两算子的边界

变长支持已恢复。继续沿用 KDA 的 canonical `chunk_indices`、逐序列 chunk 数、有效行 mask 和状态序列索引。无 cu 时，实际 chunk 总数是 `B*ceil(S/64)`；有 cu 时是 `sum_i ceil((cu[i+1]-cu[i])/64)`，不能用 `ceil(T/64)` 代替。注意当前 KDA 字段 `totalChunks` 在 dense 中是每 batch 的 chunk 数、varlen 中是所有序列的 chunk 数；不能不看上下文就统一乘 B。

相关核对位置：[chunk 计数，236 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L236)、[canonical chunk 索引校验，248 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L248)、[Prepare chunk 定位，119 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_utils.h#L119)。

下面只解释为什么原始 layout 的分离不要求向后两个 kernel 增加门布局分支，不将原样复用列为修改项。

- **ChunkFwdH**：[实际调用，255 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L255)接收 `kgHead/wHead/uHead/gkHead/initialState/cuSeqlens/chunkIndices`，不直接读取原始 q/k/v/g/b/w。rank-3 的规范中间量在 Host 补成 `[1,N,T,D]`，序列边界仍由 cu 传入。因此原始门布局变化不需要新增 FwdH layout 参数。

- **Finalize**：[实际调用，265 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L265)接收 `qgScaled/Aqk/vNew/h/cuSeqlens/chunkIndices/attnLayout`。`attnLayout` 按 qkv 的 rank 取 BSND 或 TND；门为 TND 不代表输出必须 rank-3。它不需要读取原始门布局。

原始 layout 适配集中在输入和 Prepare 侧；两门改变后的中间量数学、dtype、指数域及舍入是否满足现有后两阶段接口，继续在第二部分核对。融合路径内部 FwdH/输出阶段也遵守同一原则，但其融合开关和中间量别名必须按真实调用检查。

# 第二部分：写入门与擦除门分离导致的改动

本部分只记录由 KDA 的标量 `beta` 改为 GDN2 的擦除门 `b_gate` 和写入门 `w_gate` 所产生的前向改动；qkv 的单一 layout 与 cu 推断门布局的规则见第一部分。同一个源文件可能同时涉及两部分，但修改原因分别列出。以下同时记录修改依据与目标范围；A3 私有 Prepare 的实际落地与精度进度见本文开头及末尾，融合路径与公开接入已有A3整算子证据；A5仍未完成，局部Stage结果不能代替完整前向通过。

参考基线：本仓 KDA 的三算子组合与融合两条路径，以及固定版本 FLA `b0de6fc886300ef99b019591cd67abca3f77527b` 的 [GDN2 前向编排](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_fwd.py#L24)、[chunk 内计算](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_intra.py#L51)和 [W/U 计算](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/wy_fast.py#L47)。

## 1. 相对 KDA 的数学变化

KDA 的 `beta` 是每个 token、每个 head 一个标量；GDN2 的 `b_gate` 沿 K 维逐通道控制擦除，`w_gate` 沿 V 维逐通道控制写入。两者是输入数据，不等同于 Prepare 内部的 W/U 中间结果。`g` 仍表示衰减门，与这里的写入门、擦除门分别处理。

对一个 token，令 `S_prev` 为 `[K,V]` 的输入状态、`⊙` 为逐元素乘法：

```text
S_decay = exp(g)[:,None] ⊙ S_prev
delta   = (w_gate ⊙ v) - (b_gate ⊙ k) @ S_decay
S_next  = S_decay + k[:,None] @ delta[None,:]
o       = scale * q @ S_next
```

原 KDA 的标量 beta 同时参与擦除和写入；GDN2 的两个门分别进入两处计算。尤其是 `b_gate` 不能当成一个行标量在点积后乘：`sum_d(b_i,d * k_i,d * x_d)` 一般不等于 `beta_i * sum_d(k_i,d * x_d)`。GDN2 参考路径直接使用输入的两个门，不在这里自动执行 KDA 的 beta sigmoid。若启用 Q/K 归一化，公式中的 q/k 使用归一化后的值。

对长度 `M≤64` 的一个 chunk，令 `G_i=sum_{t≤i} g_t`（本 chunk 内累计，自然指数域）、`A=(I+L)^(-1)`：

```text
L[i,j] = sum_d (b_gate[i,d] * k[i,d]) * k[j,d] * exp(G[i,d]-G[j,d]),  j<i
X[i,:] = b_gate[i,:] ⊙ k[i,:] ⊙ exp(G[i,:])       # W 的输入
Y[i,:] = w_gate[i,:] ⊙ v[i,:]                      # U 的输入
W = A @ X                                           # [M,K]
U = A @ Y                                           # [M,V]
```

`Aqk` 的 query-key score 不乘 `b_gate`；FwdH 使用的 `kg = k ⊙ exp(G_last-G)` 也不乘 `b_gate`。上述为数学关系，实际 cast、指数域及 BF16/FP32 舍入顺序需对照固定版本 FLA 和设备结果确定，不能因代数等价就认定精度相同。

后文的 Qplus、Kplus、Kminus 是为 score 矩阵乘生成的操作数，不是新增公开输入。对同一 score 子块及其参考向量 Gref，KDA 中 `Qplus=q⊙exp(G-Gref)`、`Kplus=k⊙exp(G-Gref)`、`Kminus=k⊙exp(Gref-G)`；因此 Aqk 来自 Qplus 与 Kminus 的点积，Akk 来自 Kplus 与 Kminus 的点积。GDN2 只将 Akk 左操作数改为 `b_gate⊙Kplus`；参考向量和指数域继续按原分块稳定性策略处理。

固定 FLA 的 [score 擦除操作数，128 行](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_intra.py#L128)显式把 FP32 的 b*k 乘积转回 k 的 dtype，再与指数权重参与 score 计算；[W 右操作数，112 行](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/wy_fast.py#L112)则先生成 b*k，乘指数后在 dot 前转成 k 的 dtype。实际计算类型还受输入 dtype 和 Triton 类型提升影响。不能把这两个消费点机械合并成同一个带 BF16 舍入的临时量；下面各平台的修改必须保留独立的精度核对。

## 2. Python 与 C++ 适配层修改位置

### 2.1 Python wrapper 层

**G01 — 前向输入和 beta 选项**

代码位置：[_stable.py：KDA 前向入口](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1323)、[调用 dispatcher](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1385)。

KDA 当前处理：接收一个标量 beta Tensor，可选 `use_beta_sigmoid_in_kernel`、`allow_neg_eigval`，并将 beta 传给下层。

GDN2 的具体修改描述：在 GDN2 入口将 beta 替换成独立的 `b_gate`、`w_gate` 输入，直接采用输入门值。按已确认要求删除 `use_beta_sigmoid_in_kernel`、`allow_neg_eigval` 和 `beta_eff` 输出参数，并同步 schema、aclnn、op 注册和 kernel；不保留无定义的兼容槽位。`g` 的 raw-g 激活与这两个门分开处理。

### 2.2 C++ Stable 适配层

**G02 — schema、参数传递与类型检查**

代码位置：[Stable schema，58 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L58)、[Stable run，75 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L75)、[两条 aclnn 调用的分支，185 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L185)。

KDA 当前处理：schema、run 和两路 aclnn 打包都只有一份 beta。

GDN2 的具体修改描述：GDN2 schema/run/dispatcher 和两路 aclnn 打包顺序一致地传入 b_gate、w_gate；擦除门检查 K 维，写入门检查 V 维。各门 dtype 从自己的 descriptor 读取，不自动声明所有混合 dtype 都支持。保留一个 layout，由 cu 推断门布局。GDN2 仅接入 C++ Stable；不新增 ctypes 原型、wrapper 或类型表。

## 3. aclnn 公共入口与三算子 Host 编排修改位置

### 3.1 aclnn 接口及校验层

**G03 — 输入结构、shape 与连续化**

代码位置：[KDA 参数结构，52 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L52)、[shape 校验](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L274)、[dtype 校验](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L341)、[输入连续化](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L537)。

KDA 当前处理：参数结构保存一个 beta；校验将 beta 当作每 token/head 一个标量，连续化也只处理这一份输入。

GDN2 的具体修改描述：GDN2 参数结构以及融合/三算子两路 aclnn 原型都保存两份门；校验 `b_gate` 的特征维为 K、`w_gate` 的特征维为 V，并各自完成必选输入、dtype 和连续化处理。两门的 B/S/N 对齐规则复用第一部分的 layout 约定；具体 dtype 支持范围不能直接由 KDA 的 beta 推断。

### 3.2 三算子 Host 编排层

**G04 — 将两个门送入 Prepare**

代码位置：[KDA 组合参数结构](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.h#L23)、[组合参数赋值](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L601)、[Prepare 调用](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L218)。

KDA 当前处理：Host 只把 `args.beta` 传入 Prepare，后续 FwdH 和 Finalize 接收 Prepare 及 FwdH 的中间结果。

GDN2 的具体修改描述：组合参数和 Prepare 调用改为分别传递 `b_gate`、`w_gate`，并保证两者不会在 Host 中被合并成标量 beta。FwdH/Finalize 是否仍可复用，按第 7 节的数学与 dtype 条件核实，不在这里增加两门到后续接口的直传参数。

## 4. Prepare Host 注册、校验与 tiling 修改位置

### 4.1 op 注册和 L0/L2 接口

**G05 — 输入注册和参数顺序**

代码位置：[Prepare 输入注册](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_def.cpp#L17)、[Prepare L0 声明](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/chunk_kda_fwd_prepare.h#L19)、[L0 输入与属性打包](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/chunk_kda_fwd_prepare.cpp#L148)、[独立 Prepare aclnn](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/aclnn_chunk_kda_fwd_prepare.cpp#L705)。

KDA 当前处理：op 注册、L0 和独立 aclnn 都只有一个 beta 输入，模板与注册还带有 beta 的 dtype 和可选激活属性。

GDN2 的具体修改描述：基于现有 Prepare 对应实现，将单 beta 输入改为两份门输入，并同步注册、L0 原型、`OP_INPUT`、调用方及需要保留的独立 aclnn 入口。分别维护两门 descriptor 和 dtype；按用户确认删除 beta 激活属性与 `beta_eff` 输出及其索引，不能将旧槽位冒用为某个向量门。其它公开返回槽位按当前约定核对。

**G06 — Prepare shape、dtype 和输入索引**

代码位置：[Prepare 的 beta shape 校验](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/aclnn_chunk_kda_fwd_prepare.cpp#L350)、[dtype 校验](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/op_api/aclnn_chunk_kda_fwd_prepare.cpp#L263)、[输入/属性索引](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.h#L37)、[tiling 输入 shape 读取](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp#L104)。

KDA 当前处理：Prepare 把 beta 校验为 token/head 标量，并通过固定输入索引读取 shape 和 dtype。

GDN2 的具体修改描述：将原 beta 索引替换为两个明确的门输入索引，同步所有后续输入索引和读取位置；按每个门的 K/V 特征维分别校验。Host 校验和 tiling 都要识别各自的 dtype，不能沿用一份 beta descriptor。InferShape 若新增门 shape 校验，也只按两个输入的逻辑维度检查，不把两门当作同一个 Tensor。

### 4.2 tiling key、workspace 和缓冲区

**G07 — 替换标量 beta 的模板和空间假设**

代码位置：[tiling key 中的 beta 类型和模式](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_key.h#L19)、[Host 选择 beta dtype/mode](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp#L578)、[workspace 与 UB/L1 偏移](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h#L150)、[Host workspace 分配](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling.cpp#L564)。

KDA 当前处理：一个 `D_T_BETA`/`BETA_MODE` 控制标量 beta 的类型与变换；`kBetaEff` 等区域按每行一个标量设计。A2/A3 的 W/U 输入还使用 FP32 workspace relay，A5 使用自己的缓冲安排。

GDN2 的具体修改描述：根据确认的两门 dtype 组合重新设计模板选择和 Host 校验，不将 `BETA_MODE` 的 sigmoid 语义直接用于两个门。为每次计算实际需要的 `b_gate[M,K]`、`w_gate[M,V]` 数据块及其生命周期重新规划 UB/L1/workspace 和同步；可按 tile 搬运，不要求整块常驻。两平台分别核算容量、偏移、复用和事件，不能把原来只容纳 `M` 个标量的区域直接当作 `M×K` 或 `M×V` 缓冲。最终空间分配和 cast 时机需在详细设计与精度验证中确定。

## 5. Prepare kernel 修改位置

### 5.1 kernel 入口与参数

**G08 — 两个门的地址和类型**

代码位置：[Prepare kernel 入口](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp#L14)、[KernelArgs](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h#L63)、[原 beta 地址函数](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_utils.h#L284)。

KDA 当前处理：kernel 参数只有 `beta` 指针和一种 beta 存储类型，地址函数计算每 token/head 的标量位置。

GDN2 的具体修改描述：GDN2 对应 kernel 参数分别携带擦除门、写入门指针及各自存储类型，保证 op 注册和 launcher 的参数顺序一致；擦除门按 K 维、写入门按 V 维读取。门控 sequence-major 的设备寻址公式复用第一部分，不在此重复。

### 5.2 A5：arch35 实现

**G09 — V0/V1：从标量 beta 改为擦除门向量**

代码位置：[V0 的 beta 加载和处理](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L1028)、[V1 的 Qplus/Kplus 生成](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L453)、[V1 调用位置](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L1222)。

KDA 当前处理：V0 生成逐行标量 `betaEff`；V1 生成未乘 beta 的 Qplus、Kplus 和 Kminus，供 C2 计算两个 score。

GDN2 的具体修改描述：去掉对 GDN2 两门执行 KDA 标量 beta 变换的假设。在产生 Akk 用的左侧 K 操作数时引入每行 K 维 `b_gate`，使其代表 `b_gate ⊙ k ⊙ exp(G-Gref)`；Aqk 对应的 Qplus 和右侧 Kminus 不乘擦除门。`b_gate` 可以在 V1 使用时按 tile 搬入，具体放置位置与同步属于待完成的资源设计；与参考实现的 cast/exp 顺序需单独对齐。

**G10 — C2/V3：擦除门进入点积，取消行标量缩放**

代码位置：[C2 的 stacked MMAD](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_cube.h#L234)、[V3 对 raw Akk 逐行乘 beta](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L539)。

KDA 当前处理：C2 用 Qplus/Kplus 与 Kminus 生成 raw Aqk/raw Akk，V3 在 mask 后将 raw Akk 每行乘 `betaEff`。

GDN2 的具体修改描述：C2 的 Akk 分支消费已逐通道乘 `b_gate` 的 K 操作数，使擦除门在 K 维归约之前生效；Aqk 分支维持原有语义。V3 不再对 Akk 行使用单个 beta 二次缩放，仍需保留正确的因果 mask、严格下三角和求逆依赖。不得对原始 k、Kminus 或 Aqk 一并乘擦除门。

**G11 — V6/C7：W、U 的右操作数分别用两个门**

代码位置：[V6 的 beta 广播与两路缩放](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L708)、[V6 的 V 搬运与写出](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h#L1354)、[C7 的 W/U 矩阵乘](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_cube.h#L609)。

KDA 当前处理：V6 把同一个 beta 标量广播到 K 和 V 两路，生成 `K_beta_g` 与 `V_beta`；C7 用它们计算 W 和 U。

GDN2 的具体修改描述：分别加载 K 维 `b_gate` 和 V 维 `w_gate`，生成 `X=b_gate ⊙ k ⊙ exp(G)`、`Y=w_gate ⊙ v`，再由 C7 分别计算 `W=A@X`、`U=A@Y`。`qg_scaled` 和 `kg` 不能被写入门或擦除门额外缩放。A5 当前路径对 K 正指数结果存在 BF16 中间舍入，不能直接假定调整乘法顺序后与 FLA 逐位一致。

### 5.3 A2/A3：arch22 实现

**G12 — V0/V1/C2：替换 beta gather 和 score 操作数**

代码位置：[V0 的标量 beta 搬运/gather](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L217)、[V1 入口](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L379)、[V1 向量计算](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L953)、[C2 stacked MMAD](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h#L174)。

KDA 当前处理：V0 以标量 beta 的搬运和 gather 组织数据；V1/C2 计算未加 beta 的 raw Akk。

GDN2 的具体修改描述：为 K 维擦除门建立独立的分块加载和消费路径；V1/C2 的 Akk 左侧操作数引入逐通道 `b_gate`，Aqk 和 Kminus 保持各自语义。不能把原来每行一个 beta 的 gather 偏移表或 UB 区域直接用于门向量。

**G13 — V3/V6/C7：去除标量缩放并分开构造 W/U 输入**

代码位置：[V3 标量 beta 处理](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L1081)、[V6 向量计算](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vec.h#L1280)、[A2/A3 C7](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h#L560)。

KDA 当前处理：V3 用逐行 beta 标量缩放 raw Akk；V6 将同一 beta 广播给 K/V，并把两路 RHS 经 FP32 workspace relay 送往 C7。

GDN2 的具体修改描述：V3 消费已含擦除门的 Akk score，不再执行 beta 行缩放；V6 分别按 `b_gate` 和 `w_gate` 构造 X/Y。重新核对 FP32 relay 的生产者、消费者、大小、重用与同步，并对照 FLA 检查 A2/A3 和 A5 各自的中间舍入；不能仅改指针而保留标量广播。

## 6. 融合路径中的两门修改位置

这条路径是 `chunk_kda_fwd/op_kernel/`，与独立 `chunk_kda_fwd_prepare/op_kernel/` 属于不同实现。不能只完成 G09–G13 就宣布双路径已支持 GDN2。

**G14 — 融合入口、L0 和各 stage 传递两门**

代码位置：[融合 L2 调用，868 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L868)、[融合 L0 声明，18 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd.h#L18)、[设备 stage 分派，23 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd.cpp#L23)、[融合 op 输入注册，44 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_def.cpp#L44)。

KDA 当前处理：融合入口只有一个 beta，按 stage 传入 Prepare/Post-WU 等分支；A5 部分配置分阶段 launch。

GDN2 的具体修改描述：GDN2 同步修改融合 op 注册、aclnn/L0、launcher、kernel 原型及 stage helper，分别传递两门和对应 dtype。全融合与分阶段两种分支均接收 GDN2 输入，不能让某个 helper 仍拿标量 beta。融合路径的 gate 模板、input index、tiling key、workspace 选择也须跟随两门签名更新。

### 6.1 A2/A3：融合实现

**G15 — Akk 点积与 solve 输入**

代码位置：[正负指数操作数生成，954 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L954)、[Aqk/Akk 两路 MMAD，1076 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1076)、[完整块 solve 输入，1320 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1320)、[尾块 solve 输入，1369 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1369)、[按行 solve 输入，1444 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1444)。

KDA 当前处理：生成未乘 beta 的 K 正指数操作数，得到 raw Akk 后，在完整块/尾块/按行 solve 准备中广播 beta 缩放。

GDN2 的具体修改描述：将 Akk 左侧 score 操作数改成 b_gate⊙k⊙exp(G-Gref)，Qplus 和 Kminus 独立保留。完整块、尾块、按行 solve 分支统一取消额外标量 beta 缩放，仍维持严格下三角、单位对角和求逆所需符号。score 暂存与 W seed 若原来共用存储，需要检查生命周期；不能用一个已经乘门的 K 操作数替代未乘门的右操作数。

**G16 — W/U seed 从同一 beta 广播改为两路向量**

代码位置：[原行缩放 helper，1849 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1849)、[W/V 两路 beta 缩放，1919 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h#L1919)、[Post-WU 初始化，159 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_post_wu.h#L159)。

KDA 当前处理：Prepare 在 W seed 与 V seed 两路使用同一逐行 beta；Post-WU 消费这些 seed 与求逆结果。

GDN2 的具体修改描述：W seed 构造成 X=b_gate⊙k⊙exp(G)，V seed 构造成 Y=w_gate⊙v。替换 ScaleRowsByBeta 的标量广播，两个特征宽度和门地址分别处理。Post-WU 使用 A@X、A@Y，按实际成员/helper 引用清理旧 beta 依赖；不能只向 Post-WU 增加指针却继续读旧 seed。

### 6.2 A5：融合实现

**G17 — RegBase 中提前进入 score/direct seed 的 beta**

代码位置：[RegBase 多结果生成，387 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L387)、[预取两路 seed 所需数据，1332 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L1332)、[启用 SCALE_SCORE_W 的调用，1726 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L1726)、[另一 score/direct seed 调用，2081 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L2081)。

KDA 当前处理：部分 SAFE_GATE、64×128 特化分支在 RegBase 中广播 beta，提前缩放 score 左侧 W 操作数，并生成 directW/directV；其它分支仍走后置缩放。

GDN2 的具体修改描述：用 b_gate 的 K 维加载替换 score/directW 的 beta 广播，用 w_gate 的 V 维加载替换 directV 的 beta 广播。对每个 STORE_DIRECT/SCALE_SCORE_W 特化核对是否已含门，明确 score 左操作数和 X/Y seed 的各自舍入。不得一边预乘 b_gate、一边保留 solve 后置缩放。重新安排 GateBetaTyped/GateBetaFloat 的标量空间、双缓冲和事件；不能直接放大旧数组后沿用原偏移。

**G18 — A5 所有 solve/seed 分支保持一致**

代码位置：[完整块 solve，3178 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L3178)、[尾块 solve，3227 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L3227)、[提前缩放判据，3389 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L3389)、[通用 seed 缩放，4070 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L4070)、[两路 seed 的调用，4166 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L4166)、[Post-WU 消费，1627 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_post_wu.h#L1627)。

KDA 当前处理：通过 scoreIncludesBeta 等条件在提前缩放与后置缩放之间选择；seed 同时有 direct 和通用行缩放路径。

GDN2 的具体修改描述：GDN2 统一要求 Akk 在归约前含擦除门。逐个更新 full/tail/rows、head-pair/单 head、direct 与通用路径，重新定义或清除原 scoreIncludesBeta 判据；所有路径都只应用一次 b_gate。W/U seed 分别由对应门生成，供现有 Post-WU/FwdH 融合分支消费。更新 Host 中相关 fast-path 条件时，以这些分支实际完成适配为准。

### 6.3 两条路径共同的资源与同步改动

**G19 — 将标量 beta 缓冲改为分块门向量缓冲**

代码位置：[独立 Prepare 资源/模式，46 行](../fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h#L46)、[融合 tiling/workspace，8 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.h#L8)、[A5 融合选择，7 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/arch35/chunk_kda_fwd_tiling_impl.h#L7)。

KDA 当前处理：现有空间按标量 beta、既有 score/seed 生命周期和平台融合模板配置；arch22 的 relay 含专门的可见性加固。

GDN2 的具体修改描述：为每个实际 tile 统计 b[M,K]、w_gate[M,V] 的 typed/FP32 临时量与 score/seed 同时活跃集。C=64、K=V=128 时，一份完整 BF16 门为 16 KiB，FP32 为 32 KiB，两门 typed+FP32 合计 96 KiB，尚未包含 q/k/v/g、结果和双缓冲；这不是可直接追加到旧 UB 的预算。按每个 AIV 的切片及存活数计算峰值，可在两个消费点分块加载 b，或保留复用，最终选项在正式详设中定量确定。沿 CANNBot 的跨 pipe 事件约束核对 MTE2→V、V→MTE3、AIV→AIC ready/free 及循环尾事件；保留原有 relay cache clean/invalidate 和 C7 RHS lane 保护，除非有独立证据支持修改。

## 7. FwdH 与 Finalize 的复用边界

固定版本 FLA 的 GDN2 在得到 `W/U/kg/gk` 后，调用与 KDA 共用的状态递推，并用 `Aqk`、`v_new` 和状态生成输出，见 [FLA GDN2 前向调用](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_fwd.py#L79)。本仓 KDA [FwdH 数学](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/docs/design.md#L16)计算 `v_new=U-W@H` 和状态更新；[Finalize 数学](../fla/ops/ascendc/kda/chunk_kda_fwd_finalize/docs/design.md#L11)计算 `qg_scaled@H + Aqk@v_new`。

据此，门控分离可以集中在 Prepare：若它产出的 `W/U/kg/gk/Aqk/qg_scaled` 数学含义、shape、dtype、指数域及 cast 均满足现有后两阶段接口，FwdH 和 Finalize 不需要再直接接收两个门。这是源码和数学上的复用候选，仍需用真实 GDN2 中间量和设备精度验证；若其中某项契约不能满足，须回到相应阶段修改，不能仅凭 shape 一致就断定可复用。

## 8. 实现前的核对重点

- 用 `b_gate=1`、`w_gate=1`、全零和逐通道不同的输入，分别观察 Akk、W、U、最终输出和 final state；以 `b_gate=w_gate=beta` 按通道广播构造 KDA 退化场景，但仍需考虑两实现的舍入差异。
- 对比固定版本 FLA 与独立 CPU 标杆，分别检查 Aqk、Akk、W/U、v_new、输出和 final state；按项目要求记录混合容差和 L1 精度，不能用已有绝对误差实验代替。
- 验证 A2/A3、A5 的 BF16 主路径、尾 chunk、两个门各自 dtype 和非连续输入；实际支持的 dtype 组合以接口确认及设备结果为准。
- 当前仅形成前向源码修改地图。两个门的资源规划、精度值域、具体模板组合及设备结果仍待后续设计和实现验证，现有小规模 CPU 代数脚本不构成验收结论。

# 第三部分：双路径分派与工程接入

## 1. C++ Stable 的路径选择

**D01 — 两路均改成 GDN2，功能覆盖优先于性能阈值**

代码位置：[KDA 工作量阈值，55 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L55)、[开关与场景判断，173 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L173)、[当前工作量计算，179 行](../torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp#L179)、[L2 三算子合法性，577 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L577)。

KDA 当前处理：Stable 先要求 BF16、K=V=128、C=64、cu 严格递增；然后由非默认开关或 work_items≥4096 选择 V2。其余合法场景走融合入口。直接 V2 L2 不满足条件会报错。

GDN2 的具体修改描述：GDN2 保留按能力和工作量选择的结构：先判断每条 GDN2 路径实际支持的 dtype/shape/开关/变长组合，再选择可用路径。原 beta sigmoid/allow_neg_eigval 不是两门的默认变换，不能原封不动当作 GDN2 分派开关。两条路径都支持的场景才比较性能阈值；只一条支持时选该条，两条都不支持时明确报错。4096 是 KDA/A2 的经验值，只能作待测候选，不能作为 A2/A3/A5 的 GDN2 已验证最优阈值。

当前 KDA `work_items=heads*layout_math::chunks(...)`：无 cu 时 helper 返回每 batch 的 chunk 数，**没有乘 B**；有 cu 时返回变长总 chunk 数。实际 dense 任务总数与该分派估计不同。GDN2 若改成实际总工作量，属于阈值模型调整，需要重新测定，不能沿用数值同时声称口径完全相同。

## 2. 注册和构建层

**D02 — 新增 GDN2 Stable 入口及工程文件**

代码位置：[适配文件 include，36 行](../torch_custom/fla_npu/csrc/src/stable_ops.cpp#L36)、[schema 注册，104 行](../torch_custom/fla_npu/csrc/src/stable_ops.cpp#L104)、[run 注册，154 行](../torch_custom/fla_npu/csrc/src/stable_ops.cpp#L154)、[Python 公开导出，30 行](../torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py#L30)、[KDA 工程目录参考，8 行](../fla/ops/ascendc/kda/chunk_kda_fwd/CMakeLists.txt#L8)。

KDA 当前处理：KDA wrapper、schema/run 和 CANN op 工程已存在；Python 新算子的 launcher-only 机制由公开表与已有 adapter 集合推导。

GDN2 的具体修改描述：增加 GDN2 Stable wrapper、单算子 C++ adapter 文件、include/schema/run 注册和公开导出；在 gdn2 下建立所需融合/Prepare 工程并接入现有构建发现和 op_api 符号导出。L2、L0、OP_INPUT/OP_ATTR、tiling data 与 kernel 参数顺序逐项一致。只登记实际需要公开的入口；内部 Prepare 可通过 L0 编排使用，无须为写指南而额外公开。按既有 Stable 构建戳机制同步纳入文件。

## 3. KDA 两套前向接口的情况说明

`aclnnChunkKdaFwd` 是原有前向接口，调用融合实现 `KdaChunkForward`，完成门控、chunk 内计算、状态递推与输出。见 [原有融合调用，869 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L869)。

`aclnnChunkKdaFwdV2` 是第二套接口，编排 Prepare → ChunkFwdH → Finalize。见 [V2 入口，928 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L928)。V2 是 KDA 接口版本名，不要求 GDN2 新入口也叫 V2。

Stable 在两套接口之间选路。原有“融合路径”也不等于承诺一次物理 launch：A5 的 `splitStages` 会按阶段发射，连续化、转置、回写也可能产生辅助操作。见 [A5 分阶段条件，766 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L766)、[阶段 launch 循环，880 行](../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp#L880)。GDN2 按用户最新要求沿用双路径策略，不能继续用“只实现 V2”或“所有配置必须单 launch”描述本轮范围。

# 第四部分：CANNBot 依据、待确认差异与验证范围

## 1. 本次如何借助 CANNBot

本次直接读取 CANNBot Skills 固定版本 `9e668d756695598e022d0e82de1978672e4ac497` 的技术资料，作为内存、tiling、同步和跨代精度分析依据；没有调用 CANNBot 远程问答服务，也没有导入其开发流程、项目模板或安装脚本。本仓开发流程仍以根 AGENTS.md 和 docs/agents 为准。

- [ops/npu-arch/references/npu-hardware-params.md](https://gitcode.com/cann/cannbot-skills/blob/9e668d756695598e022d0e82de1978672e4ac497/ops/npu-arch/references/npu-hardware-params.md)：A2/A3 与 A5 的架构映射及每 AIV 内存预算；容量最终由实际平台查询确认。 快照 SHA-256：`63628b4a2463edb802d1f872954778d69697ac6f218a127b8f5d319c4bf65ea4`。

- [ops/ascendc-tiling-design/SKILL.md](https://gitcode.com/cann/cannbot-skills/blob/9e668d756695598e022d0e82de1978672e4ac497/ops/ascendc-tiling-design/SKILL.md)：仅取分支覆盖、活跃 buffer、生命周期、分块等技术检查项；不采用外部流程。 快照 SHA-256：`98de8ff5ebf29a470b99645e6011a4cb6d9245ea6a98c1d3c27f5321ed780277`。

- [ops/ascendc-api-best-practices/references/api-pipeline.md](https://gitcode.com/cann/cannbot-skills/blob/9e668d756695598e022d0e82de1978672e4ac497/ops/ascendc-api-best-practices/references/api-pipeline.md)：采用其中跨 pipe 使用事件、ready/free 配对与尾事件消费约束；不将文中单 pipe barrier 示例视为跨 pipe 可见性证明。 快照 SHA-256：`52537890e5b946ba65199402ed5b9f62f7db53ffaf764f811d5468b601393ad9`。

- [ops/ascendc-api-best-practices/references/api-cross-gen-migration.md](https://gitcode.com/cann/cannbot-skills/blob/9e668d756695598e022d0e82de1978672e4ac497/ops/ascendc-api-best-practices/references/api-cross-gen-migration.md)：A5 与 A2/A3 的指数函数、subnormal/FTZ 可能不同；结合实际 API/header 和输入值域验证，不擅自加 epsilon 改数学。 快照 SHA-256：`84ba4c6a43b269feae00b998a78c1a60a0ffbe08422b4342e3bcca04d8e573d6`。

上述约束落实到 G07/G19 的资源设计和事件检查、L07 的 DMA 校验，以及两平台的 exp/cast 精度核对。它们不构成 CANNBot 已验证 GDN2 算子的结论。FLA 数学参考固定为 `b0de6fc886300ef99b019591cd67abca3f77527b`，本次重新读取了该版本的 [chunk_fwd.py](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_fwd.py)、[chunk_intra.py](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/chunk_intra.py) 和 [wy_fast.py](https://github.com/fla-org/flash-linear-attention/blob/b0de6fc886300ef99b019591cd67abca3f77527b/fla/ops/gdn2/wy_fast.py)。

## 2. 还需要明确或落实的内容

- **空序列**：当前 KDA 共用 L2 允许 cu 非递减，V2 要求严格递增，因此含空序列会落入融合路径。当前 GDN2 Stable 沿严格递增范围拒绝空序列；CPU 数学参考支持重复边界不代表公开设备入口已支持。
- **支持矩阵**：已确认 K=V=64/128、qkv BF16/FP16 均为目标功能；128/BF16 是已有性能主配置。两门的 BF16/FP32 混合组合和 head 映射仍须按接口与实际模板核对，不能仅因增加模板就宣称设备支持。
- **raw-g 与两门的属性**：默认值按 KDA；g 的激活、safe_gate 与 b/w 输入值分开。已确认删除标量 beta 的 sigmoid/allow_neg_eigval、beta_eff 输出参数。当前 GDN2 沿 KDA 要求 raw-g 提供 A_log；不自动引入 FLA 的可省略扩展。
- **状态及返回语义**：公开返回按 KDA 策略衔接；原 wrapper 追加 initial_state。A3 两条路径已核对读取初始状态、单独输出 final_state，调用方 initial_state 保持逐位相同，第12槽仍是原对象；A5仍待验证。
- **详设完成度**：arch22 的 FP32 score、两门驻留、slot、事件与逐 Stage 生命周期已落到 GDN2 docs/design.md 和资源记录，并完成逐 Stage 设备闭环；A5 的对应改造尚待完成，修改地图不代替平台详设。

以上是具体边界或待落实设计，不扩大本次工作到 backward 或 recurrent/decode 独立算子。

## 3. 后续验证必须覆盖的变化

1. 四种 qkv layout × cu 有/无，对应同一逻辑数据；rank-3 qkv 无 cu 的 `[1,T,N,D]` 门、rank-4 B=1 有 cu 的 TND 门必须单独覆盖。
2. 多条不同长度序列、B>1 定长、S 非 64 整倍数、跨序列尾块、canonical chunk_indices、状态顺序与输出 rank，检查不串序列。
3. b/w 逐通道不同，验证 Akk、X/Y、W/U、v_new、attn_out 和 final_state。按通道广播 b=w=beta 构造 KDA 退化对照，并容许有依据的舍入差异。
4. 三算子与融合路径分别和固定 FLA、独立 CPU 标杆对齐；强制覆盖 full/tail、direct/通用和 A5 分阶段路径。选路边界两侧得到一致数学语义。
5. 按用户确认使用 CT0.6.1 L1 双标杆判定精度，混合容差只记录诊断；使用留存 case，已有绝对误差脚本不能替代验收。必要辅助操作计入完整前向成本。
6. A2/A3/A5 分别验证，性能目标继续按 A2/A3 ≥0.5×H200、A5 ≥1.0×H200。阈值调优与达标结论必须来自对应平台和同口径测量。

已有 [模型 case 资产](../tests/atk/chunk_gdn2_fwd/MODEL_CASES.md) 与 [ATK 说明](../tests/atk/chunk_gdn2_fwd/README.md) 留存，本次没有改写其数据或宣称它们已与新接口完全同步。旧的单 launch 深融合方案和旧范围文档中与本篇冲突的内容属于历史口径，后续实现应以正式确认后的 API/设计文档统一收敛。


2026-11-18 Prepare实现补记：A2/A3逐通道擦除门现在进入V1 Kplus与V6 W RHS，写入门仅进入V6 U RHS；
V3已删除点积后的标量beta装载、广播和行缩放。C4/C5数学不变，用真实GDN2 score检查过完整逆。
C7跨work复用前增加score/inverse L1 lane的释放事件，避免下一C2覆盖上一次C7仍读取的Akk；
具体地址与事件见[Stage7生命周期复核](../fla/ops/ascendc/gdn2/docs/design.md#L1)。
开发内部stop_stage=8保留采数，正常7关闭采数；都不扩展公开Python接口。


2026-11-18 精度修订：完整Prepare的固定FLA双标杆发现，KDA原有S1 BF16 score操作数的舍入会使
GDN2公开Aqk/Akk的L1不通过；W/U等其余输出已通过。修改起点返回V1/C2：内部Qplus/Kplus/Kminus及
C2点积改FP32，公开输出dtype保持不变。通过单份32KiB暂存分时搬出避免扩大UB；新GM/L1地址与
生命周期已更新到[设计](../fla/ops/ascendc/gdn2/docs/design.md#L1)，失败证据保留在validation。
以上为精度修订起点的历史失败记录；后续FP32修订已解决，当前范围的Prepare和完整前向证据见下。


FP32修订进度：S1五例已通过，局部检查从单独验证过的真实S0输出计算CPU双精度/单精度预期，
避免上游BF16归一化临界舍入差异误归因到S1；完整固定FLA验收规则不变。
实际修改：[S1及暂存搬出](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L329)、
[C2 FP32与CATLASS右矩阵装载](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_cube.h#L119)。
C2首轮最小用例曾发现装载方向错误，依据zN[n,128]=nZ[128,n]的物理offset等价关系修正后，五例已通过重测；首轮失败报告保留。

### FP32 score 修订的实际代码位置（2026-11-18）

**Prepare Vector 层。** [StageV1，329 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L329) 用同一份 32 KiB FP32 UB 暂存依次生成 Kminus 前缀、Qplus、带擦除门的 Kplus；[PutScore，413 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L413) 在搬出完成后才允许复用暂存。相对 KDA，去掉这三类 score 操作数的 BF16 cast；q_hat/k_hat 本身仍按原输入 dtype 保存。

**Prepare Cube 层。** [StageC2，119 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_cube.h#L119) 改为 FP32 L1/L0 操作数与 FP32 MMAD，并关闭 HF32。Kminus 的 zN[n,128] 存储按等价的 nZ[128,n] 交给 CATLASS 无转置搬入 L0B；不能仅把原 BF16 指针改成 float 后沿用分形大小。Qplus/Kplus 堆叠方式保留，但分形由 16×16 改为 FP32 的 16×8。

**资源布局层。** [Workspace 常量，150 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_policy.h#L150) 将 score payload 扩为 144 KiB，并相应移动 raw score relay、RHS、FP32 Akk。每 head 的 L1 score lane 同样扩为 144 KiB；UB 峰值不增加。Host tiling 的 slot 大小和采数区大小必须同步，不能仅修改设备端常量。

**开发验证层。** [Stage1 检查](../tests/atk/chunk_gdn2_fwd/dev/check_stage1.py#L1) 从单独验证的实际 Stage0 边界生成 CPU FP64/FP32 局部预期；[Stage2 检查](../tests/atk/chunk_gdn2_fwd/dev/check_stage2.py#L1) 从实际 FP32 score 操作数核对 Cube 点积。局部检查不能代替 [固定 FLA Prepare 双标杆](../tests/atk/chunk_gdn2_fwd/dev/check_prepare_fla.py#L1)，其输入、容差和 CT 默认 L1 规则保持不变。S1/S2 的五例证据已分别归档；后续S3–7亦已完成回归，完整Prepare验收见下。

2026-11-18 FP32修订验证完成：A3五例S0–S7回归通过；正常7/debug8的60个输出逐位相同。
同一固定FLA变长BF16/D128输入的gk/Aqk/Akk/W/U/Qg/Kg七项现已全部通过混合容差和CT0.6.1 L1，
[完整Prepare证据](../fla/ops/ascendc/gdn2/docs/evidence/prepare_fixed_fla_fp32_score_20261118.json)。
先前失败报告保留。这只完成当前Prepare能力的精度闭环，下面继续接完整前向与Stable。

### 完整前向与 Stable 已接入的代码位置（2026-11-18）

**Python wrapper。** [npu_chunk_gdn2_fwd，1276 行](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1276) 接收 q/k/v/g/b_gate/w_gate，保留单个四值 layout 和 KDA 的输出开关；不接收 beta 专属参数。返回 C++ 的 11 槽后追加调用方 initial_state。当前能力检查接受同 dtype 的 BF16/FP16、K=V=64/128、C64，按能力与工作量选择 GDN2 融合或三算子路径。

**C++ Stable 适配。** [schema/run，50 行](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L50) 与 [单次 ACLNN 提交，179 行](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L179) 对齐新签名和 11 个返回槽。使用现有 ND descriptor holder，逐 tensor 保留真实 stride；公开导出、include/schema/run 注册已加入对应原位置，无 ctypes 新适配。

**公开 L2 与选路编排。** [GetWorkspaceSize，65 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L65) 校验原始 qkv/layout 与 cu 推断的门布局，独立处理输入；[HeadMajor，42 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L42) 执行连续化、实际轴交换和门的 FP32 转换。[融合调用，212行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L212)
衔接新增 GDN2 融合 kernel；组合分支的内部 Prepare 在 [223 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L223) 接收规范 BNSD，后接 [ChunkFwdH，228 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L228) 与 [Finalize，233 行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L233)。这两个既有kernel的数学及ABI保持不变；本轮仅在其入口加入A5构建兼容头。

**当前设备证据。** C++ 入口四种 qkv layout 在同一变长固定 FLA 用例上，11 项导出输出均通过混合容差和 CT0.6.1 L1，初始状态未修改。Stable 首轮发现通用 holder 的 NCHW 格式和自动生成的扁平 chunk_indices 与新 tiling 校验不匹配，分别修正后已用同一输入通过复测。后续已补 GDN2 融合/工作量选路、D64/FP16；此前安装后31例/341项CT L1通过，A5代码和交叉构建已补齐，实机及完整目标矩阵仍未交付。


2026-11-18 最新验证汇总：[13例/143项全链路证据](../fla/ops/ascendc/gdn2/docs/evidence/forward_summary_20261118.json)。
其中 C++ 入口变长四布局4例、Stable变长四布局4例、Stable定长四布局4例、六输入分别非连续的NTD 1例；
每例11个实际导出输出均通过混合容差与固定FLA CT L1，并核对4个调用方归一化保存出口及初始状态未修改。
另有[12组接口/配置检查](../fla/ops/ascendc/gdn2/docs/evidence/stable_contract_20261118.json)通过独立CPU FP64混合容差，
覆盖B=2/GVA=1:3、g/b/w八种独立BF16/FP32组合、非连续初始状态、raw-g/safe-g/norm/exp域及默认返回空槽。
这12组额外检查不冒充固定FLA L1验收。本段为原组合阶段汇总；融合路径/阈值选路、D64/FP16后续证据已在本文开头补齐，A5、A2实机与正式ATK仍未完成。


复测入口、独立环境和构建命令已留存在[测试运行说明](../tests/atk/chunk_gdn2_fwd/RUNS.md)。
当前调用链的公开输入规范化集中在L2；KDA数学和ABI未改，A5兼容include见下文。


## 平台补齐进展（2026-11-18，当前工作）

按用户最新确认，A2/A3共用arch22，A2单独构建ascend910b包；A5实机验证由用户另行执行，本文只记录其交叉构建。
当前构建与A3复测切换到myenv，CANN默认9.0.0-beta.1。myenv旧fla_npu 1.0.0已备份至
`tests/atk/chunk_gdn2_fwd/runs/myenv_migration_20261118/fla_npu_1.0.0_backup.tar.gz`，
新wheel的opapi与已验证A3产物一致，myenv首例BF16/D128/BNSD完整11项CT L1通过。
A5采用FP32 score/solve/RHS与GM relay的正确性优先路径，详细资源和同步见
[平台增量设计](../fla/ops/ascendc/gdn2/docs/design.md)。A2/A5四工程构建均已通过；A5尚无实机精度结论。

### Host平台与workspace

[Prepare tiling，100行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_tiling.cpp#L100)、[融合tiling，100行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_host/chunk_gdn2_fwd_tiling.cpp#L100)：移除A5拒绝分支，两平台均按每核2个0x45400字节的FP32 relay slot分配，避免继续使用旧A5低精度slot。

### Prepare设备实现

[A5 Vector入口，8行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch35/chunk_gdn2_fwd_prepare_vec.h#L8)：复用GDN2前端数学、地址和同步，CANN在DAV_C310上把基础向量API下沉为MicroAPI VF；不再保留旧scalar-beta逻辑。

[A5 Cube的LoadA，532行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch35/chunk_gdn2_fwd_prepare_cube.h#L532)、[LoadB，545行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch35/chunk_gdn2_fwd_prepare_cube.h#L545)、[score转置右矩阵，557行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch35/chunk_gdn2_fwd_prepare_cube.h#L557)：用LoadData2Dv2适配A5的zN/nZ L0布局；C2、C4/5、C7全部保留FP32score/inverse/RHS和同一GM relay合同。

[S6输出生命周期，600行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L600)：MTE3_V在全部QGscaled/QG/KG输出后通知并等待，保护下一D64任务Vector清零前的私有Q/K；A2/A3/A5共用这一修正。此处是审查发现的潜在同步缺口，不宣称普通前向曾因此失败。

### 融合后端与复用组件兼容

[融合后端架构选择，6行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd_backend.h#L6)：A5选择现有arch35 CATLASS FwdH与Finalize；A2/A3保留arch22后端，不改变GDN2门的数学进入点。

[A5 Fixpipe兼容头，7行](../fla/ops/ascendc/common/kernel_utils/compat/ascend950_fixpipe.h#L7)由[ChunkFwdH入口，7行](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp#L7)和[KDA Finalize入口，8行](../fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize.cpp#L8)各引入一行：只补CANN9.0编译器3101宏下缺失的ROW_MAJOR+UB配置，不修改其计算、参数或ABI，也不编辑third_party/CANN文件。

### 构建与测试资产

[平台CT复测入口，53行](../tests/atk/chunk_gdn2_fwd/dev/run_platform_matrix.py#L53)支持6例smoke和31例/341项代表矩阵；采用独立CPU FP64与固定FLA双标杆，六个输入分别连续化/非连续场景均保留。
A2/A5构建SHA256、可复制参考包及命令见[平台测试说明](../tests/atk/chunk_gdn2_fwd/PLATFORM_TESTING.md)。

A5的另一处平台差异是[NZ Fixpipe的目标步长，328行](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch35/chunk_gdn2_fwd_prepare_cube.h#L328)：
C310以元素为单位，FP32 channel-split的32行T块设置32*8；arch22是32个32B块。
这一差异按现有KDA arch35与当前CANN实现核实，不能只改LoadData而继续照搬A3步长。

当前环境复测证据：[myenv的31例/341项CT L1全部通过](../fla/ops/ascendc/gdn2/docs/evidence/stable_myenv_a3_20261118.json#L1)。
原始输入、逐例NPU/CT日志和输出位于`tests/atk/chunk_gdn2_fwd/runs/platform_myenv_a3_20261118/`。
A2/A5编译通过只证明构建与模板接入，不代表这两款设备精度已通过。

D64同步变更回归：BF16/FP16的同核reuse输入分别在S6和完整S7采数截止通过，
正常/采数两组各12项输出逐位一致，见[回归报告](../fla/ops/ascendc/gdn2/docs/evidence/prepare_d64_myenv_sync_20261118.json)。
本轮没有改变门控值、CT版本或L1阈值。
# 27 个模型 case 的 A3 正确性进展（2026-11-19）

27 例逐项状态、FP32 `final_state` 复核及 A3 代表矩阵见 [GDN2 前向算子精度测试汇总](GDN2前向算子精度测试汇总.md)。

使用 `tests/atk/chunk_gdn2_fwd/model_cases.json` 固化的 27 个配置，在 A3 上完成本轮开发期
正确性执行：22 例的 `attn_out` 和 `final_state` 均通过 CT 0.6.1 L1 双标杆；4 例
（`sow_07/13/19/20`）的 DUT 与独立 CPU golden 均为有限值，但固定 FLA bench 含 NaN，故 CT
双标杆无法判定，不能据此认定 GDN2 精度不达标；1 例（`sow_08`）在申请 40.09 GiB workspace
时因设备只剩 39.08 GiB 而 OOM，未完成 DUT 计算。该结果是开发期正确性证据，不是正式 ATK
验收或性能结论。逐例报告见
[`测试汇总`](../tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119/summary.json)，
配置及完整测试资产见 [`GDN2 测试目录`](../tests/atk/chunk_gdn2_fwd/RUNS.md)。

对上述 4 例重新逐元素计算 DUT 与 CPU golden 的标准误差：attn_out 相对 L2 为
0.2857%～0.2885%，final_state 为 0.1669%～0.1833%，与已通过 CT 的参照例量级一致，
数值上接近；这不替代有效的 CT 双标杆结论。sow_08 同 shape、相同开关的 KDA 已实测可执行，
PyTorch 峰值分配约 32.16 GiB。ACLNN workspace 查询为 KDA 18.0974 GiB、GDN2 40.0913 GiB；
当前 GDN2 额外进行六张输入的全尺寸 head-major 转换，并固定 Save 模式分配前向不需要保存的
辅助量，加上 b/w 向量门更大的原始输入，使总需求约 62.12 GiB，超过该设备可用容量。
具体 case 配置、误差表、代码位置与复现证据见
[`五例独立分析`](../tests/atk/chunk_gdn2_fwd/MODEL_CASES_ANALYSIS_20261119.md)。本轮只定位资源问题，
没有修改算子实现；避免全量转置和按需裁剪保存量为后续修复项。

# 全功能清单的前向标杆（2026-12-09）

在 `gdn2-forward-a3-opt` 上沿用现有前向入口，按全功能清单划定前向验收范围。第 21–22 项全属反向。
第 20 项保留前向缓存导出，因果性验收保留前缀输出检查。规格及 KDA 的 CPU 镜像参考见
[前向接口确认稿](../fla/ops/ascendc/gdn2/docs/full_chunk_contract_proposal.md)。

[CPU 标杆](../tests/atk/chunk_gdn2_fwd/scripts/cpu_reference.py) 已补齐容量与有效 token 分离、CPU 边界镜像、
bounded gate 的可选 A_log。新增 60 例通过 FP64 两种公式与固定 FLA CPU naive 对照，历史 768 例回归通过。
A3 上另完成 K=48/V=32 的固定 FLA Triton Ascend 参考与 CPU 对齐。结果属于标杆阶段。
[验证记录](../fla/ops/ascendc/gdn2/docs/validation.md#2026-12-09-全功能清单的前向标杆)

## 前向清单扩展的代码落点

既有 BF16/FP16 D64/D128 路径继续按原能力分派。候选在现有 GDN2 融合 L0 中添加通用模板，
由一个核组处理一条序列的一个 head。扩展代码涉及 Python 元数据、C++ Stable 输出分配、aclnn 选路、
tiling、Prepare 取数以及融合状态递推和输出。链接、资源预算与每阶段 buffer 生命周期见
[源码级设计](../fla/ops/ascendc/gdn2/docs/design.md#3-验收清单前向扩展设计2026-12-09)。
用例覆盖和待评审项见[验证计划](../fla/ops/ascendc/gdn2/docs/validation.md#2026-12-09-前向扩展设计验证计划)。

2026-12-10 确认，raw safe gate 沿用 KDA 的默认下界，`lower_bound=None` 与显式 `-5.0` 等价，
有效下界仍需在 `[-5,0)`。[前向验收口径](../fla/ops/ascendc/gdn2/docs/full_chunk_contract_proposal.md#沿用现有前向接口)

### 2026-12-10 已实现的前向接口增量

- **Python wrapper**　现有 `npu_chunk_gdn2_fwd` 支持 `scale=None`，默认取 K⁻¹ᐟ²，
  保留显式 `scale=0`。新增可选关键字 `cu_seqlens_cpu`，有镜像时用 Host 边界生成
  chunk 索引，原设备张量只检查元数据。推理中间状态要求 `inference_mode` 且
  `disable_recompute=False`。 [入口和校验](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1276)
- **C++ Stable 与 aclnn**　wrapper 在 raw、关闭 safe 且显式给下界时传内部
  `use_bounded_gate`；Stable 为这组调用选择新增 V2 符号，两套 C 符号共用 Host 实现。
  Host 接受 FP16/BF16/FP32 的 g/b_gate/w_gate 并逐张量复用现有 FP32 转换。bounded 的
  A_log 可省略，按 exp(A_log)=1 处理。 [Stable 分派](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L204) ·
  [Host 激活参数校验](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L146) ·
  [Host 门控拷贝与转换](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L202)
- **L0 与 tiling**　融合和组合 Prepare 各自转发可选属性。tiling 以
  `safe_gate || use_bounded_gate` 选择现有 sigmoid 激活模板，Host 仍按原 safe 开关
  校验下界；raw safe gate 的 None 在 Python 层解析为 -5.0。 [融合 tiling](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_host/chunk_gdn2_fwd_tiling.cpp#L51) ·
  [组合 Prepare tiling](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_tiling.cpp#L55)

A3 wheel 构建成功，Python 参数校验和转发 17 项、A3 接口点检 20 项均通过。BF16 D64
变长样例验证了 CPU 镜像、缺省 scale 和 raw safe gate 缺省下界的行为。该例 CT L1 的
attn_out 小值及 final_state 相对误差子项失败，预激活对照复现相同失败项。`-1000` reset
在融合与三算子均观察到 Prepare score 偏差。独立 K/V、FP32 QKV、空序列、无效尾区和 reset
修复仍待实现。 [实测明细和证据](../fla/ops/ascendc/gdn2/docs/validation.md#2026-12-10-前向接口增量的-a3-实测)

### 2026-12-10 通用前向与 reset 修复

- **Python 与 C++ Stable**　放开独立 K/V 和 FP32 QKV，接受非降 cu 及小于存储容量的有效末值。
  Stable 分别按 K、V 分配门控相关输出与状态，h 的 chunk 维使用有效 chunk 数。
  [Python 参数检查](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1276) ·
  [Stable 形状与边界](../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L88)
- **L2 与 tiling**　扩展规格进入现有融合 L0 的新增 TilingKey，定长和 packed 分别保留各自的输出
  rank。Host 为通用路径产生序列 chunk 前缀，空段不占 h 槽。FP32 工作区按 AIV 核分配，每核最大
  512 KiB。BF16 D64 带 cu 改用通用路径，原 27 例的 D128 仍按原条件选路。
  [L2 选路](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L182) ·
  [L2 通用模板调用](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L235) ·
  [通用 tiling](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_host/chunk_gdn2_fwd_tiling.cpp#L117)
- **通用设备模板**　一个 AIV 独占一个序列和 value head，在一次前向 kernel 中以 FP32 完成
  准备、状态递推和输出。直接积累有效区间的门增量，避免对两侧分别算巨大指数。空段输出原始
  状态或零，无效尾区跳过输入读取并置零 token 输出。
  [序列处理](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd_generic.h#L276) ·
  [Prepare 数学](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd_generic.h#L339)
- **旧模板风险块**　V0 检测大门增量。风险块在 V1 重算 score 与后缀，借用尚未交给
  V6/C7 的 RHS 中转区。V3 继续用原三角求逆，V6 按从后往前扫描所得后缀算 Kg。
  [风险检测](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L1222) ·
  [重算和中转](../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L416)

通用模板的 UB、workspace、Stage 和同步见[实际实现设计](../fla/ops/ascendc/gdn2/docs/design.md#35-通用模板实际落地与旧模板-reset-修正2026-12-10)。
扩展范围的设备检查、CT 和平台构建分别记录在[验证记录](../fla/ops/ascendc/gdn2/docs/validation.md#2026-12-10-通用前向与-reset-验证)。

| 平台 | 本版验证 |
| --- | --- |
| A3 | 30 组 K/V 与 dtype 矩阵、5 组边界与 GVA、3 组旧模板 reset 检查均通过。K48/V32 与 BF16 D64 变长的 attn_out、final_state 共 4 项 CT 0.6.1 L1 全部通过。 |
| A2 | 当前源码的 OPP 构建通过，实机待测。 |
| A5 | 通用 AIV-only 模板的 key 6/7/22 已分离编译。完整 OPP 在本机 CANN beta.1 的混合核 Prepare 编译阶段受阻，原始 Prepare 源码对照复现同类报错。需在历史 A5 验证所用的 CANN 9.2.1 上复核。 |
