# 第二批 GDN 和 CP 冒烟用例生成器

8 个算子的 `gen_*.py` 和同名 YAML 取自 [FLA_ATK 固定版本 72d37203](https://gitcode.com/chen-linxin4/work_tool/tree/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK)。每个算子目录保存上游同名目录的生成器。`recurrent_gated_delta_rule/arch35/` 还保存了上游 `rgdn_A5/` 的专用版本。

生成器产出候选用例。CI 直接执行 `arch22/cases.json` 或 `arch35/cases.json` 中经过真机筛选的用例。更新冒烟清单时，需要单独核对候选用例的输入、seed 和精度结果。

| 算子 | 在算子目录副本中生成候选用例 |
| --- | --- |
| `chunk_gated_delta_rule_bwd`、`chunk_gated_delta_rule_bwd_finalize`、`chunk_gdn_bwd_intra` | 在安装 ATK 的环境中设置 `op` 为算子名，执行 `atk case -f "${op}.yaml" -p "gen_${op}.py"`。插件会读取同目录的上游输入 `atk_<算子>.json`。 |
| `merge_fwd_bwd_kernel` | `python gen_merge_fwd_bwd_kernel.py --summary`。需要 PyTorch 和目录内的 `scripts/merge_fwd_bwd_kernel_cpu.py`。 |
| `chunk_gated_delta_rule_fwd_h`、`pre_process_bwd_kernel_merged`、`pre_process_fwd_kernel_merged`、`recurrent_gated_delta_rule` | 执行 `python gen_<算子>.py --summary`。要使用 recurrent 的 arch35 专用版，在 `arch35/` 执行同名脚本。 |

`chunk_gated_delta_rule_fwd_h`、`pre_process_fwd_kernel_merged` 和 `recurrent_gated_delta_rule` 的现行冒烟清单含历史扩展或筛选。运行上游生成器后，输出条数和用例 ID 可以与这些清单不同。
