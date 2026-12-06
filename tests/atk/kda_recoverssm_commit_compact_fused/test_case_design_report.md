# RecoverSSM Commit + Compact 的 ATK 用例设计覆盖评估

## 1. 基本信息

| 项目 | 本次评估 |
| --- | --- |
| 算子和入口 | `kda_recoverssm_commit_compact_fused`，10 个输入和 1 个必传关键字属性，原位更新状态池和卷积池，返回 `None`。[接口](../../../fla/ops/ascendc/kda/recoverssm/docs/api.md) |
| 生成依据 | [ACLNN L2](../../../fla/ops/ascendc/kda/recoverssm/op_host/op_api/aclnn_kda_recoverssm_commit_compact_fused.cpp)、[host tiling](../../../fla/ops/ascendc/kda/recoverssm/op_host/kda_recoverssm_commit_compact_fused_tiling.cpp)、[kernel](../../../fla/ops/ascendc/kda/recoverssm/op_kernel/kda_recoverssm_commit_compact_fused.h) |
| 生成环境 | 2026-12-05，ATK 26.9.8，`atk case -dt 100 -en 0 -s 20260813`。从 `result/kda_recoverssm_commit_compact_fused/json/all_kda_recoverssm_commit_compact_fused.json` 生成三份正式用例。 |
| 验收口径 | ATK 精度项为 `mixed_tolerance_bm`，使用[独立 CPU 标杆](reference.py)。原位输出取完整底层存储，含未写块和填充。项目逐元素分段容差另见[接口精度约定](../../../fla/ops/ascendc/kda/recoverssm/docs/api.md#7-标杆与精度)。 |
| 模板 | 按 ATK `atk-quality-guard` 的八项评估维度填写。统计来自三份固化 JSON。设备运行结果另列在[算子 ATK README](README.md)。 |

## 2. 约束覆盖分析

| 约束及来源 | 生成或执行时如何落实 | 覆盖证据 |
| --- | --- | --- |
| 三份逐层列表长度为 D，state 为 `[P,H,128,128]`、correction 为 `[P,H,S,128]`。见 tiling 的 shape 检查。 | YAML 声明三组 `tensors`。生成器以状态列表的层数、块数和头数对齐各层 descriptor。 | 精度 D=1、2，模型 D=128。 |
| K/G 均为 `[D,P,H,S,128]`，同 dtype。S>0 时两视图同一块存储，g 起点距 k 为 128 个元素。见 ACLNN 的 K/G 检查。 | 生成器对齐 shape、dtype。执行器把两份实际数值放入共享 backing，构造紧密或带空洞、独立轴步长的视图。 | 精度 ID 3、12 单独覆盖 K/G 非连续，其余组合还覆盖全部输入同时非连续。 |
| 卷积形状由 PCW/PWC 决定，`0 ≤ S ≤ W`。见 tiling 的布局和尺寸检查。 | 属性控制物理轴序，W 取 YAML 允许且不小于 S 的值。 | 两布局各 26 个精度用例。11 个用例达到 W=S。 |
| 五个请求输入均为同长度的 INT32 向量。有效目标块互斥，存在边界时 `1 ≤ cut ≤ T ≤ S`。见 kernel 的 `ValidRequest`。 | 原生 ATK 对同一向量按标量或区间造数。功能用例为请求 b 保留块 `2b`、`2b+1`，把三个块号向量的非负值加上该基址，保留 -1 哨兵。长度向量直接使用 JSON 的数值。模型用例逐项载入冻结计划。 | B=1 有 25 个精度用例，B=2 有 27 个。覆盖写回源块、另写目标、无边界、末步及中间快照。 |
| 可写视图没有内部重叠。每层独立步长和偏移。 | 用例名的 `_stride_` 后缀选择物理视图，数值、dtype、shape 和布局来自公开入参。各层底层存储填入哨兵 71，CPU 和 NPU 比较整个 backing。 | 精度 ID 0–17 分别考察 9 组输入，18–51 联合考察。零步提交保留原值。 |
| 非法布局、K/G 不共享、S>W 须报错。 | 这些负向用例由独立的[接口回归](scripts/run_strides.py)覆盖；三份正式 JSON 收录可执行的合法输入。 | [接口复检记录](../../../fla/ops/ascendc/kda/recoverssm/docs/operator-review.md) |

## 3. Shape 覆盖分析

| 维度 | 精度 JSON 的实际取值 | 性能模型 PCW / PWC |
| --- | --- | --- |
| D / B | D∈{1,2}，B∈{1,2} | D=128，B=16 |
| P / H | P=4，H∈{1,2} | P=16 / 32，H=6 |
| K / V | 128 / 128 | 128 / 128 |
| S | 0、1、3、7、8、9、16、17 | 8 |
| C / W | C、W 均取到 3、4、8、17，实际组合满足 S≤W | C=4，W=80 |

S 覆盖 7/8/9、16/17 两个 token 分片边界，其中有效提交长度 T>8 有 12 例，T>16 有 4 例。S=0 的两例同时验证零元素缓存和原位保持。长度为 1 或 2 的请求向量覆盖极小张量。标量输入和无轴 shape 不在公开张量签名中。固定 K/V=128 只检查该合法值。单轴达到 `2^20` 的超大张量、有限浮点极值及 NaN/Inf 未列入该矩阵。算子要求有限输入。

## 4. dtype 覆盖分析

状态、correction、K/G、卷积各有 FP32 和 BF16 两种合法存储类型。Host 按四个独立位选择模板，K/G 同 dtype，无法共享一个模式代表全部组合。两种布局各保留 16 个模式；低四位依次为 state、correction、K/G、conv 的 BF16 标志。

| 参数 | FP32 精度用例 | BF16 精度用例 | 其他 |
| --- | ---: | ---: | --- |
| initial_state、conv_state、correction、k、g（每项分别计数） | 36 | 16 | 每项共 52 |
| 五个请求向量 | 0 | 0 | 每项均有 52 个 INT32 用例 |

每种浮点输入的 FP32、BF16 占比分别为 69.2% 和 30.8%。额外的 FP32 用例用于单独定位步长和空缓存问题。精度 ID 18+m、34+m 分别覆盖 PCW、PWC 的模式 m；确定性和内存检测 ID m、16+m 使用对应描述符。全 BF16 模式为 15。

## 5. Attr 覆盖分析

唯一公开属性 `conv_state_layout` 的两个枚举均保留。精度 PCW/PWC 各 26 例，内存检测各 16 例，性能各 1 例。没有多属性 pairwise 裁剪。布局 × 模式的 32 项均有独立用例。

## 6. INT32 溢出看护状态

请求中的源块、目标块和 token 数是 INT32。Host 用 64 位算术并在相乘前检查 D×B，kernel 的 `StateAddress` 和 `CacheOffset` 使用 64 位步长计算地址。卷积窗口、分片和局部计数仍有 32 位变量。当前矩阵覆盖跨分片和非单位步长，未构造元素偏移超过 `2^31` 的物理视图，也未触发 host 的 64 位乘积上限。该项保留为覆盖缺口；生成器没有对超界样例进行静默裁剪。

## 7. 用例规模统计

YAML 的 `dtype_numbers=26`，两类浮点类型对应 52 个定向场景。仓库生成脚本显式传入 `-dt 100`，故实际产生 200 个候选；`extra_numbers=0`，空缓存和分片边界作为定向用例保留。固化时按生成器写入用例名的序号选取，ATK 自身按大小重排的行号不参与选择。

| 正式文件 | 条数 | 文件大小（字节，UTF-8/LF） | 来源 |
| --- | ---: | ---: | --- |
| [精度](atk_kda_recoverssm_commit_compact_fused.json) | 52 | 220840 | 18 个单类步长、32 个布局与模式组合、2 个零缓存 |
| [确定性与内存检测](atk_kda_recoverssm_commit_compact_fused_mss.json) | 32 | 135790 | 从精度矩阵提取全部布局与模式组合，重新编号 |
| [性能](atk_kda_recoverssm_commit_compact_fused_perf.json) | 2 | 251988 | 两份 A2 模型冻结输入，展开为 128 层的真实参数描述符 |

## 8. 汇总与建议

精度和 memcheck 矩阵中的 018、033、034、049 号生成用例覆盖 `HK=1, HV=2`，包括 PCW 和 PWC 的全 FP32、全 BF16 组合。定向脚本另覆盖 `HK/HV=2/4` 和 `2/6`，区分相邻 head 分组、跨组寻址及 17-token 分批重放。

三份用例覆盖 11 个公开参数、两种布局、全部 16 个 dtype 模式及两种典型模型。状态递推、最终提交、边界快照和卷积原位搬运都通过同一公开入口执行。精度用例的输入是 ATK 生成的数据；性能用例对完整设备输入校验冻结 SHA256。ATK 运行结果及复现命令见 [README](README.md)。

覆盖边界包括超大物理偏移、非有限值、无资源平台及非法属性。非法布局已有独立接口回归。950PR 与 A2 910B3 使用同一套文件执行。两台设备的内存诊断、修复前后结果和复现命令见[算子 ATK README](README.md)。A3 和 950DT 可复用这套文件。
