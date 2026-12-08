# KDA/GDN 模型回归

在 GitHub **Actions → NPU 模型回归 → Run workflow** 中，工作流版本选默认分支，在 `target_branch` 填写本仓库任一现存分支的完整名称，例如 `main`、`v26.11.0` 或 `feat/fla-compat`。也可以用 `gh workflow run model-regression.yml --ref main -f target_branch=v26.11.0`。任务使用现有 NPU CI 授权名单。

任务将目标分支解析为提交 SHA。arch22 和 arch35 分别在 GitHub Actions 的自托管 Ascend runner 上从这个 SHA 构建并安装 wheel，验证其中的算子和 OPP。两台机器使用来自同一工作流版本的 44 条模型用例与标杆，因此历史分支无需包含此工作流或模型清单。缺少对应打包入口、模型接口或算子的分支会报告构建或验证失败。普通 PR 的 quick/full 冒烟在第 05 项依次执行 Example/ST、命中的算子 ATK、命中的模型用例。独立 runner 每次执行完整模型清单。

| 每个平台的用例 | 验证内容 |
| --- | --- |
| KDA，7 条模型形状 + 32 条变长形状 | 每条验证前向输出、逐序列终态及反向的 dq、dk、dv、dbeta、dg。A2 和 A5 共用反向标杆，均关闭 beta sigmoid。 |
| GDN，3 条 Qwen Prefill | 验证分组头的输出。A5 还通过 profiler 核对 Prepare → H → O 三段调用。 |
| GDN，2 条 Qwen Decode | 验证输出和原地更新的状态。每个请求解码一个 token，使用独立状态槽。 |

KDA 的 `safe_gate=True`。三条用例沿用指定的 `lower_bound`，其余 36 条用固定种子 `20261118` 分层抽样。每条用例在 A2、A5 以及跨天复跑时使用相同的 `lower_bound` 和张量种子。报告记录两者的实际取值。

在对应架构的 `model-cases-<arch>-<目标 SHA>` 附件中查看逐条精度和 `summary.json`。任一模型用例失败都会使该架构的模型任务失败。

## PR 选例与 CPU 标杆缓存

A2、A5 使用算子 ATK 的同一个 Git 比较区间。KDA 跟踪前向与反向链，GDN 分别跟踪 prefill 和 decode。公共构建或适配层变更覆盖相关模型，平台专属 kernel 仅触发对应平台。只改模型清单时按 ID 比较展开后的有效参数，运行新增或变化的用例。仅改文档或无关算子时跳过模型。

命中的用例每次执行 NPU 和精度比较。CPU 输出复用算子 ATK 的只读共享目录和独立可写目录，按实际输入和标杆依赖匹配。KDA 反向额外校验本次 NPU 前向产生的中间张量。损坏或缺失的记录重新计算。逐例结果记录各标杆的命中情况，`summary.json` 汇总 `executed`、`cpu_cache_hits` 和 `cpu_computed`。PR 的模型报告附件为 `model-cases-<平台>-<run_id>-<attempt>`。

在已经安装该平台 wheel、配置好 OPP 和 ATK 的 CI 容器内，可以用报告中的平台和用例 ID 复现一条失败用例。`--date` 用于标记运行日期，设备号使用容器内的逻辑编号。

```bash
ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 KDA_BWD_ATK_CPU_THREADS=1 \
python3 ci/model_cases/run.py --date 2026-11-26 --platform a5 --device 0 \
  --case glm-flash --report-dir /tmp/fla-model-results
```

省略 `--case` 可运行全部 44 条。用例清单见 [KDA](kda_cases.json) 和 [GDN](gdn_cases.json)。

## 数值标杆

- KDA 前向使用仓内 ATK 冒烟目录的 `PublicForwardApi` 同精度与 FP64 参考；反向使用 `executor_chunk_kda_bwd_arch22.py`，将真实前向保存的中间张量传给两份 CPU 参考。七个输出均由 ATK 的 `cv_fused_double_benchmark` 判定，阈值为最大误差比 5、平均和均方根误差比各 1.5。[前向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_fwd/executor_chunk_kda_fwd_v2.py) · [反向原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py)
- GDN Prefill 复用仓内 executor 的 `run_cpu`。Decode 的 [recurrent_reference.py](recurrent_reference.py) 摘自同一 GitCode 提交的 recurrent executor，保留输入校验和 FP64 计算。逐元素使用 `atol=rtol=0.005`，余弦相似度至少 0.999。[Prefill 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/chunk_gated_delta_rule_fwd/executor_chunk_gated_delta_rule_fwd.py) · [Decode 原件](https://gitcode.com/chen-linxin4/work_tool/blob/72d372032214b8866cd6073431b0d478e7744ba5/FLA_ATK/recurrent_gated_delta_rule/executor_recurrent_gated_delta_rule.py)
