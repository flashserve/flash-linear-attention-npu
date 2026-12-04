# 第二批 GDN 和 CP 冒烟用例

算子目录内的 `gen_<算子>.py` 支持按架构重建 CI 执行的完整清单。生成器源自 [FLA_ATK 的固定提交 72d37203](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)，并保留了这批用例的历史参数组合、筛选规则、分组、ID 和随机种子。CI 直接消费已提交的 `arch22/cases.json` 或 `arch35/cases.json`。

在仓库根目录用 Python 运行以下命令，可以重建 `recurrent_gated_delta_rule` 的 arch35 清单，并逐字节与仓库版本核对。

```bash
op=recurrent_gated_delta_rule
arch=arch35
dir="tests/atk/smoke/cases/$op"
dest=$(mktemp)
python "$dir/gen_$op.py" --smoke-arch "$arch" --output "$dest"
cmp "$dir/$arch/cases.json" "$dest"
```

| 算子 | arch22 | arch35 |
| --- | ---: | ---: |
| `chunk_gated_delta_rule_bwd` | — | 128 |
| `chunk_gated_delta_rule_bwd_finalize` | — | 64 |
| `chunk_gated_delta_rule_fwd_h` | — | 506 |
| `chunk_gdn_bwd_intra` | — | 128 |
| `merge_fwd_bwd_kernel` | 84 | 84 |
| `pre_process_bwd_kernel_merged` | 200 | 200 |
| `pre_process_fwd_kernel_merged` | 206 | 206 |
| `recurrent_gated_delta_rule` | 190 | 192 |
| **合计** | **680** | **1,508** |

每组设置 `require_fp64_golden: true`。ATK 比较 NPU 实测结果、CPU 普通精度对照及 CPU FP64 真值，冒烟执行器在输出转换前检查高精度分支所有浮点张量的 dtype。完整 GDN 反向标杆重用第一批的 `chunk_fwd_h/fwd_h_cpu.py` 和 `chunk_gated_delta_rule_bwd_dhu/scripts/cpu_reference.py`。

完整 GDN 反向按当前用例的 K、累计门控和 beta 分块构造前向保存矩阵 A。开启 L2Norm 时，完整反向和独立 finalize 都使用前向归一化后的 BF16 Q/K 及 FP32 rstd。开启 beta sigmoid 时，beta 从同一条用例的 beta_raw 计算。

`pre_process_fwd_kernel_merged` 的冒烟组用 `reference_chain: kernel` 固定 CPU 普通精度对照的舍入方式。该字段随组配置进入用例缓存键。独立运行 ATK 时可用 `PPFM_ATK_CHAIN=contract` 选择契约对照。

`--smoke-arch` 选择上述历史冒烟清单。各算子原有的候选用例生成入口和对应 YAML 仍可用于扩展设计空间。
