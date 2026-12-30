# FlashGdnFwd ATK 用例设计覆盖评估报告

## 1. 基本信息

统计对象是仓内三份固化 JSON，按行计数。精度集每组有 3 个种子；除特别说明外，以下覆盖数均以 66 行精度用例为分母，不能作为设备通过数。

| 项 | 值 |
| --- | --- |
| 算子与平台 | `flashgdn_fwd`，A2 / A3（arch22） |
| 源码与入口 | [算子目录](../../../fla/ops/ascendc/gdn/flashgdn_fwd/)、[ACLNN 头文件](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_host/op_api/aclnn_flash_gdn_fwd.h)、`fla_npu.ops.ascendc.npu_flashgdn_fwd` |
| 工程 | `tests/atk/flashgdn_fwd/`：[YAML](flashgdn_fwd.yaml)、[生成器](gen_flashgdn_fwd.py)、[执行器](executor_flashgdn_fwd.py) |
| 候选生成 | ATK 26.9.8，`atk case -f flashgdn_fwd.yaml -p gen_flashgdn_fwd.py -dt 22 -en 0 -s 20260813` |
| 候选路径与时间 | `result/flashgdn_fwd/json/all_flashgdn_fwd.json`；本报告依据固化配置，不引用原生生成时间或执行回执 |
| 固化规模 | [精度](atk_flashgdn_fwd.json) 66、[性能](atk_flashgdn_fwd_perf.json) 6、[MSS / 确定性](atk_flashgdn_fwd_mss.json) 15 |
| 比较标准 | `mixed_tolerance_bm`，按真实输出槽位对照[独立 CPU 标杆](scripts/flashgdn_reference.py) |

## 2. 约束覆盖分析

以下约束均有正向配置或修正路径。配置不构造错误指针、错误缓冲区或不支持的平台；CPU 负例不替代 ACLNN 错误码及结构化报错验证。

表中的 L2 指 [aclnn_flash_gdn_fwd.cpp](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_host/op_api/aclnn_flash_gdn_fwd.cpp)，
tiling 指 [flash_gdn_fwd_tiling.cpp](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_host/flash_gdn_fwd_tiling.cpp)。

| 约束及来源 | 声明与修正 | 精度 ID 示例 |
| --- | --- | --- |
| 布局、rank、B 与变长关系，L2 `CheckAttributes`、`CheckShapes`；tiling `Tile` | 三维为 packed，变长 B=1；BSND/BNSD 保留 B。Q/K/V 按布局排轴，g/beta 始终按 token、Hv 排轴 | 0、3、9、12、18、54 |
| 正维度，K=V=128，Hv 可整除 Hk，L2 `CheckShapes` | YAML 离散正数；K 跟随 Q，V 共享 B、T，头数不整除时修为 Hk | 3、6 |
| 变长边界、块对、初态，L2 `CheckMetadata`、`CheckShapes` | 内部边界截到 T 后排序，首末为 0 和 T，保留重复值。四维 packed 逐段计算显式块对，三维省略。初态首轴取 N，空段计入 N | 9、18、24、39 |
| 输入类型，L2 `CheckDtypes` | YAML 区分主输入、g/beta、初态、gate 向量；CPU 若被升精度，按各张量的声明恢复，DUT 不改 dtype | 24、27、36、39 |
| scale、块长与指数模式，L2 `CheckAttributes` | YAML 只取 `scale=None` 或 `0.125`、`chunk_size=32`、`use_exp2=False` | 0、3 |
| gate 及负特征值，L2 `CheckAttributes` | 开 gate 时 `a_log`、可选 `dt_bias` 按 Hv 定长，关闭时省略二者。不开 sigmoid 时关闭负特征值；Q/K、g、beta 值域随开关选择 | 30、33、48、51 |
| 十槽返回，L2 `CheckOutputs` 及 [Python 接口](../../../fla/ops/ascendc/gdn/flashgdn_fwd/docs/api.md) | `outputs: null`。执行器检查各槽是否应返回，再按原顺序取非空结果；未归一化的 Q/K 由公开接口返回别名 | 0、36、54、57 |
| 存储，L2 `ViewInBounds`、`CheckStorage` | 普通张量和尾轴步长 2 的真实 view。后者在设备存储中隔元素拷入相同的 Q/K/V，不改变样本 | 60–65 |

## 3. Shape 覆盖分析

已覆盖块长 32 的前一位、整块、后一位，空段、单 token、跨块和两种物理 rank。大模型另列性能集，未把大模型计入精度覆盖。

| 维度或边界 | 精度集实际取值或行数 |
| --- | --- |
| Q/K/V rank | 三维 24、四维 42；其中四维变长 3 |
| B、Hk、Hv | B ∈ {1,2}，Hk ∈ {1,2}，Hv ∈ {1,2,4}；头比 1 有 21 条、2 有 45 条 |
| T | 1、31、32、33、34、35、37、64、65、66、67、68、97、129、132、162 |
| 分段 | 定长 39、变长 27；变长中 18 条含空段、3 条显式传块对。空段不是空张量 |
| 小形状与上下界 | T=1 有 3 条，T=31/32/33 各 3/3/6 条。D 固定 128；标量、零维、空张量及 T 的整数上限不在正常精度集 |
| 性能专用 | T=8192、16384、32768；头比另含 3 和 8，packed 含 16 段 |

## 4. dtype 覆盖分析

g 与 beta 的四种组合均有固化用例，不合并计算路径。`a_log`、`dt_bias` 的 BF16、FP16 仅在候选空间，固化精度集没有这两档。

| 输入 | FP32 | BF16 | FP16 | 未传 |
| --- | ---: | ---: | ---: | ---: |
| Q、K、V（各自） | 0 | 66 | 0 | 0 |
| g | 57 | 9 | 0 | 0 |
| beta | 54 | 12 | 0 | 0 |
| initial_state | 12 | 9 | 0 | 45 |
| a_log | 24 | 0 | 0 | 42 |
| dt_bias | 18 | 0 | 0 | 48 |

按 `(g,beta)` 计，FP32/FP32、FP32/BF16、BF16/FP32、BF16/BF16 分别为 48、9、6、3 条。序列边界及块对是公开整数列表，使用 `attrs` / `int`，不作为浮点张量采样。

## 5. Attr 覆盖分析

8 个可变布尔开关均取过两值；固化集有 15 种布尔组合。未启用 pairwise 裁剪，也不声称全组合覆盖。

| 属性 | 固化精度集分布 |
| --- | --- |
| `layout` | BNSD 21、BSND 18、TND 12、NTD 12、显式 None 3 |
| `scale` | None 63、0.125 有 3 条 |
| `chunk_size`、`use_exp2` | 66 条均为 32、False |
| `use_qk_l2norm_in_kernel`、`use_gate_in_kernel`、`use_beta_sigmoid_in_kernel` | 开启 18、24、18 条 |
| `allow_neg_eigval`、`disable_recompute`、`return_intermediate_states` | 开启 9、36、24 条 |
| `state_v_first`、`output_final_state` | 开启 12、51 条 |

按 8 个布尔开关两两统计，28 对各有 4 种取值，剔除关闭 sigmoid 却允许负特征值的非法组合，实际覆盖 109/111。
尚缺 `allow_neg_eigval=True` 且 `output_final_state=False`、`state_v_first=True` 且 `return_intermediate_states=False`。

## 6. INT32 溢出看护状态

没有构造溢出用例。[BuildPlan](../../../fla/ops/ascendc/gdn/flashgdn_fwd/op_host/flash_gdn_fwd_plan.h) 对 T 加 31、
链数 `N*Hv`、任务数 `B*NT*Hv` 和步长设无符号 32 位上限，并为核间轮转预留余量。这里 NT 为定长每批块数或变长各段块数之和。

| 用例集 | 最大链数 | 最大任务数 | 最大单输入元素数 |
| --- | ---: | ---: | ---: |
| 精度 / MSS | 16 | 24 | 262144 |
| 性能 | 2048 | 66560 | 268435456 |

当前离散范围不需要截短超大维度。性能用例最大单输入为 `perf6` 的 V（`16384×128×128`），不能据此推断超大张量或异常 stride 的地址安全性。

## 7. 用例规模统计

候选和精度集虽都为 66 行，来源和顺序不同。YAML 中 `dtype_numbers: 1` 为占位，生成命令覆盖为 22，最大 dtype 档数为 3，`extra_numbers=0`。ATK 会按输入元素数排序并重新编号。

| 固化集 | 来源与用途 | 预期 key 0 / 1 | JSON 大小（字节） |
| --- | --- | ---: | ---: |
| 精度 | 保留 22 组逻辑分支，逐组固定三行 | 30 / 36 | 256970 |
| 性能 | 六个模型规格，仅测 DUT | 6 / 0 | 29928 |
| MSS / 确定性 | 按选键和内存访问路径选取的 15 个代表 | 6 / 9 | 57712 |

这里按仓内分支矩阵评估。ATK 26.9.8 通用 `StaticMetrics` 要求每档 200 条及特殊张量等计数，本轮小规模正向集合不满足该指标。

## 8. 汇总与建议

固化集可用于回归既有分支，不足以证明设备精度、性能、路由或内存安全。按 [README](README.md) 分别核对两种种子口径、两档实际 TilingKey 和各模型计时。
后续扩充优先补齐 gate 低精度输入及上述两组开关缺口，独立验证异常输入；不要直接用随机候选替换已固定的 22 组精度基线。
