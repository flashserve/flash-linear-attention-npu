# A5 冒烟用例移植（2026-12-09）

本轮以 main `79a52793f4eb5f70fb68e87eeedfadd221f4bc29` 为基线。
GDN A2 不在本轮守护范围内；新增的三个 GDN 入口只登记 arch35。
已有共享算子的 A2 登记不变。A5 `chunk_kda_bwd_recompute` 711 条继续遗留并保持禁用。

## 来源与覆盖

前三项取自 [work_tool atk-test 固定提交](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)。
KDA fused 取自 [PR53](https://gitcode.com/chen-linxin4/work_tool/pull/53/diffs)，固定 head `e0f832a412cf472aa3934d1a1e332590777112bc`。

| 入口 | 上游文件 | 条数 | 本次标杆变化 |
|---|---|---:|---|
| `chunk_gated_delta_rule_fwd` | 根目录 `smoke.json` | 3 | 原六个 ACLNN NPU 算子对照改为 CPU FP32 递推；FP64 golden 不再降精度返回 |
| `chunk_gated_delta_rule_fwd_prepare` | `atk_chunk_gated_delta_rule_fwd_prepare.json` | 2608 | 原 `mixed_tolerance_bm` 改用 CPU 原精度对照 / FP64 golden 的 `cv_fused_double_benchmark` |
| `solve_tri` | `atk_solve_tri.json` | 200 | 原 GPU Triton 对照改为 CPU FP32 逆矩阵；保留输出原 dtype，FP64 golden 保留 FP64 |
| `chunk_kda_fwd_fused` | `chunk32_gate200.json`、`executor_chunk_kda_fwd_chunk32.py` | 200 | executor 原文保留、JSON 仅紧凑排版；薄适配层跳过 golden 返回时的 FP32 转型 |

GDN fwd 的三条输入仅覆盖定长、短序列（T=1/2/3）、FP16/BF16、chunk64/128、GVA。
这不是整链全分支覆盖；上游独立 `chunk32/` 的仿真混合容差组未作为这三条的一部分。
Prepare 使用完整 2608 条精度集，未以 354 条 slim 集替换。
KDA gate200 四种 layout 各 50 条，保留 PR53 的 state 语义和 `attn_out` / `final_state` 可见输出。
替换之前禁用的 3316 条 fused 资产，可从基线提交恢复复现；旧通用 executor 仍为 KDA Forward V2 的依赖，继续保留。

## 输入、种子和阈值

逐条保留上游 ID、名称、输入字段、shape、dtype、值域、属性和已有 `default_seed`。
`default_seed` 为空时显式写入 case ID，以复现上游 ID seed；executor 自建输入使用原 `case_spec.seed`。
只将注册名改为 `fla_smoke`；Prepare 的精度标准按此次授权适配为公共双标杆规则。
四组使用阈值 `max_re_ratio=5`、`avg_re_ratio=1.5`、`root_mean_squared_ratio=1.5`，不按测试结果放宽。

Prepare 先构造并量化原输入，再统一升到 FP64；归一化关闭时，也只归一化一次，避免两路在量化边界得到不同输入。
CPU helper 的 FP32 强制转换按计算路径改为保留 FP64；数学公式沿用上游。
低精度对照按[源码设计的 S5–S7 边界](../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/docs/design.md)将 A、K×β×exp(g)、V×β 量化为 BF16，再以 FP32 累加矩阵乘法；公开输出 hats/W/U/A 为 BF16，rstd/beta/cumsum 为 FP32。
CPU `torch.cumsum(float32)` 使用更宽的累加器，低精度对照改为显式 FP32 顺序累加；其舍入顺序可能与 NPU 扫描不同。FP64 路径保留完整计算精度。
这两项是低精度对照与上游 mixed-tolerance CPU helper 的差异，不改变数学 golden、输入、种子或阈值；独立小例检查验证 FP32 累加和 BF16 阶段量化。
GDN FP32 对照用于衡量 CPU 数值误差，不等价于原六个 NPU 小算子的舍入误差；SolveTri 亦不再声称与 GPU Triton 对照等价。
输入不变不代表新旧比较结论必然相同，实跑结果必须重新确认。
所有新增组使用 `output=native` 和 `require_fp64_golden=true`；仅无定义的尾块 padding 沿用上游 mask。

ATK26.11.11 不将 `dtype=non_param` 的 `case_spec` 放入运行时 kwargs。
Prepare 和 SolveTri 从 `TaskResult.case_config` 恢复原始 JSON，避免 norm、gate、sigmoid、负特征值、exp2、输出 A、gate dtype 和变长配置落到默认值。
配置恢复检查覆盖这两个套件的全部 2808 条，逐字段与原始 `case_spec` 对照。

PR53 的数学实现和输入构造保留在原文件，来源文件摘要见 `migration_sources.json`，`executor_smoke_chunk32.py` 只在高精度路径返回上游计算产生的 FP64 张量。
旧执行器 direct-input 分支实际上将 chunk32 的 norm/beta sigmoid 默认置为 true；此前“全部缺失导致默认 false”的分析已撤回。

## 验证命令

```bash
python tests/atk/smoke/run.py validate
python tests/atk/smoke/test_cpu_migration.py
python tests/atk/smoke/verify_migration_ranges.py
python tests/atk/smoke/run.py run --op chunk_gated_delta_rule_fwd --platform arch35 --device 0
python tests/atk/smoke/run.py run --op chunk_gated_delta_rule_fwd_prepare --platform arch35 --device 0
python tests/atk/smoke/run.py run --op solve_tri --platform arch35 --device 0
python tests/atk/smoke/run.py run --op chunk_kda_fwd_fused --platform arch35 --device 0
```

## 验证记录

- 3011 条输入逐项核对通过，PR53 executor 与固定 head 逐字节一致。
- 清单校验通过：11990 条、87 组、41 个平台套件（含禁用套件）。
- CPU 检查 7 项通过：全部 2808 条 `case_spec` 恢复、四 layout 三角逆残差、Prepare 量化输入一致性、Prepare 单 token 公式、Prepare FP32 累加和 BF16 阶段边界、GDN 单 token 状态与输出、KDA PR53 FP64 输出与单 token 公式。
- 仓库现有清单、变更选择及路径检查 11 项通过。
- ATK26.11.11 值域辨识：使用官方比较器的实际判定路径（包含小值域处理），GDN ID199、Prepare ID888、SolveTri ID193、KDA fused ID73 的 15 个可见输出，均能拒绝全零和错误 1.5 倍缩放（共 30 项）。这项检查不替代 NPU 验收。
- A5 / CANN9.2.0：基线源码对应的 OPP 和 wheel 构建通过，11 个 ACLNN 调用点的 ABI 检查通过。

### 真卡完整执行结果

测试代码提交为 `a010bc87316d40feb1bd22aa91036121d8977eb7`。后续提交只补充本记录。
Python 3.12.15、torch 2.13.0+cpu、torch-npu 2.13.0、官方 ATK 26.11.11，运行于 Ascend 950 / arch35。
每条均核对三路执行记录、输出 shape、FP64 golden 及 ATK 实际精度判定，没有缺失执行。
Prepare 的四个分片各 652 条，ID 不重叠且并集等于原始 2608 条。

| 入口 | 执行 | 通过 | 精度失败 |
|---|---:|---:|---:|
| `chunk_gated_delta_rule_fwd` | 3 | 3 | 0 |
| `solve_tri` | 200 | 61 | 139 |
| `chunk_kda_fwd_fused` | 200 | 200 | 0 |
| `chunk_gated_delta_rule_fwd_prepare` | 2608 | 2300 | 308 |

Prepare 的 308 条失败中，302 条涉及 A、7 条涉及 g_cumsum，1 条同时涉及两者。
全部失败 ID、输出类别、示例指标和原始 ATK 报告 SHA256 见 [机器可读记录](validation-20261209.json)。
同精度对照替换后，结果不能直接沿用上游 mixed-tolerance / Triton 的通过结论。

SolveTri 初次完整执行曾为 200/200；最终代码完整复跑为 61/200，随后 ID 8、16 再次失败、ID 193 通过。
前后使用同一设备，200 条输入构造参数核对一致，示例 ID 8 的 CPU 误差指标相同，DUT 指标不同。
初次全通过结果不作为本次验收结论；DUT 复跑差异的原因尚未确定，不能据此直接归因为 kernel 缺陷或硬件问题。
GDN fwd 和 KDA gate200 在这次差异出现后均重新执行完整集合，表中采用最后一次结果。

Prepare ID 891 另行保存输出并以 CT Tool 0.9.1 诊断：重算的 CPU 对照与 ATK 保存值逐元素一致，7 个可见输出均为有限值。
完整分片中 g_cumsum 最大相对误差比例为 5.0318147（阈值 5），A 为 6.8100459，A 小值域数错误差比例为 30（阈值 2）。
随后同种子诊断复跑中，g_cumsum 指标不变，A 的上述两个比例变为 43.437786 和 2500；仍判失败。
CT 的采样误差分布图仅辅助定位，不替代全量 ATK 判定。诊断复跑不与完整集合重复计数。

构建 wheel SHA256 为 `40724453fc0e3a703bea7b9130d44c7069078a704855307c704ee33aaef4b2c1`。
源代码归档不含 `.git`，wheel 文件名中的 `26.10.0+unknown` 是构建版本回退值，不能视为镜像站发布版本；实际源码基线为本文开头的 main 提交。

移植、输入核对和执行验证已完成，精度验收尚未通过，PR 保持草稿。
所有失败用例、原有阈值和登记均保留，没有通过过滤失败 ID 或放宽阈值使报告通过。
本轮不修改 kernel；GDN A2 和 A5 recompute 的 711 条仍按前述范围处理。
