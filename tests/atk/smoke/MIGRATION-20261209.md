# A5 GDN fwd / KDA fused 冒烟接入（2026-12-09）

本次只接入 `chunk_gated_delta_rule_fwd` 3 条和 `chunk_kda_fwd_fused` 200 条。
12 月 9 日单独归档的 Prepare 和 SolveTri 在 12 月 13 日完成复测。默认 A5 冒烟分别选取 82 条和 200 条，见[历史超差、输入变化和复测结果](README.md#gdn-prepare-和-solvetri-手动复测)。
GDN A2 不在本轮守护范围内；既有共享 A2 登记保留。A5 `chunk_kda_bwd_recompute` 的 711 条继续遗留、保持禁用。

## 来源与覆盖

| 入口 | 固定来源 | 条数 | CPU 双标杆适配 |
|---|---|---:|---|
| `chunk_gated_delta_rule_fwd` | [work_tool 72d3720](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_gated_delta_rule_fwd) 根目录 `smoke.json` | 3 | 原六个 ACLNN NPU 算子对照改为 CPU FP32 递推；FP64 golden 不降精度返回 |
| `chunk_kda_fwd_fused` | [PR53](https://gitcode.com/chen-linxin4/work_tool/pull/53/diffs)，head `e0f832a412cf472aa3934d1a1e332590777112bc` 的 `chunk32_gate200.json` 和 `executor_chunk_kda_fwd_chunk32.py` | 200 | executor 原文保留，薄适配层保留上游计算产生的 FP64 golden |

GDN 三条覆盖定长、T=1/2/3、FP16/BF16、chunk64/128、GVA；不代表整链全分支覆盖，上游独立 `chunk32/` 仿真组不在这三条内。
KDA gate200 四种 layout 各 50 条，保留 PR53 的 state 语义和 `attn_out` / `final_state` 可见输出。
gate200 替换原禁用的 3316 条 fused 资产；旧通用 executor 仍是 KDA Forward V2 的依赖，继续保留。

## 输入、种子与比较规则

203 条均保留上游 ID、名称、输入字段、shape、dtype、值域、属性及已有 seed。
缺失的 `default_seed` 显式写入 case ID，复现上游 ID seed；注册名适配为 `fla_smoke`。
两组使用 `output=native`、`require_fp64_golden=true`，阈值固定为 `max_re_ratio=5`、`avg_re_ratio=1.5`、`root_mean_squared_ratio=1.5`。
仅无定义尾块 padding 沿用上游 mask，没有按结果过滤 case 或调整阈值。

GDN 的 CPU FP32 对照不等价于原六个 NPU 小算子的舍入误差，已重新实跑验证。
KDA 的输入构造和数学实现均保留在原文件，`executor_smoke_chunk32.py` 只绕过高精度结果返回时的 FP32 转型。
PR53 executor 与固定 head 逐字节一致，摘要分别见 [GDN 来源](cases/chunk_gated_delta_rule_fwd/source-20261209.json)和 [KDA 来源](cases/chunk_kda_fwd_fused/source-20261209.json)。

## 验证

```bash
python tests/atk/smoke/run.py validate
python tests/atk/smoke/cases/chunk_gated_delta_rule_fwd/test_cpu_reference.py
python tests/atk/smoke/cases/chunk_kda_fwd_fused/test_cpu_reference.py
python tests/atk/smoke/cases/chunk_gated_delta_rule_fwd/verify_ranges.py
python tests/atk/smoke/cases/chunk_kda_fwd_fused/verify_ranges.py
python tests/atk/smoke/run.py run --op chunk_gated_delta_rule_fwd --platform arch35 --device 0
python tests/atk/smoke/run.py run --op chunk_kda_fwd_fused --platform arch35 --device 0
```

两组 case、executor 和数学标杆与实跑提交 `a010bc87316d40feb1bd22aa91036121d8977eb7` 完全一致；本次只收敛登记范围及配套检查、文档。
实跑算子源码为 main `79a52793f4eb5f70fb68e87eeedfadd221f4bc29`，Ascend 950 / CANN 9.2.0 / 官方 ATK 26.11.11。
Python 3.12.15、torch 2.13.0+cpu、torch-npu 2.13.0。

| 入口 | 最终完整执行 | 通过 | 失败 |
|---|---:|---:|---:|
| GDN fwd | 3 | 3 | 0 |
| KDA fused gate200 | 200 | 200 | 0 |

全部三路执行记录齐全，输出 shape 一致，golden 确认为 FP64。原始报告摘要分别见 [GDN 验证记录](cases/chunk_gated_delta_rule_fwd/validation-20261209.json)和 [KDA 验证记录](cases/chunk_kda_fwd_fused/validation-20261209.json)。
源码对应的 OPP / wheel 构建及 11 个 ACLNN 调用点 ABI 检查通过。
wheel SHA256 为 `40724453fc0e3a703bea7b9130d44c7069078a704855307c704ee33aaef4b2c1`；文件名中的 `26.10.0+unknown` 为无 `.git` 归档构建的版本回退值，不是镜像站发布版本。

收敛后清单为 9182 条、85 组、39 个平台套件（含禁用）。CPU 检查只保留 GDN 单 token 递推和 KDA FP64 公式两项。
值域辨识只保留 GDN ID199、KDA ID73 的 5 个可见输出，检查全零及错误 1.5 倍缩放，共 10 项。
收敛后的两项 CPU 检查、10 项值域辨识和仓库既有清单/选择/路径检查 11 项均通过。
这两种 CPU 检查不替代 NPU 验收；本轮为 A5 冒烟接入，没有执行 A2/A3 或整体 Example/ST。
