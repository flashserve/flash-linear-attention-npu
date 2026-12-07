# chunk_gated_delta_rule_fwd 的 ATK 测试资产

本目录是从 `work_tool/FLA_ATK/chunk_gated_delta_rule_fwd/` 同步过来的 chunk64 融合入口 ATK 资产，
随算子仓库一起提交，便于在算子目录内生成与执行泛化用例。

| 文件 | 作用 |
|---|---|
| `chunk_gated_delta_rule_fwd.yaml` | ATK 用例声明（`generate: generator_chunk_gated_delta_rule_fwd`） |
| `gen_chunk_gated_delta_rule_fwd.py` | 生成器，注册名 `generator_chunk_gated_delta_rule_fwd` |
| `executor_chunk_gated_delta_rule_fwd.py` | ATK 执行器（`executor_chunk_gated_delta_rule_fwd`） |
| `atk_role_contract.py` | 三路角色合同（CPU 双标杆） |
| `gdn_reference.py` | CPU 参考实现（FP64 / 同精度两种内部精度） |
| `smoke.json` | 三条最小烟测用例（旧 11 项输入契约） |
| `atk_chunk_gated_delta_rule_fwd_perf.json` | 性能、显存与模型 shape 用例 |

## 契约

- 输入只支持 **bf16**（`sparse_tiling.cpp` 与 ACLNN `UsePreparePath` 都强制 `DT_BF16`）；
  yaml 与生成器均只声明/生成 bf16。
- 三路角色：
  - `dut`：NPU 节点 `npu_dut`（或 `phase6`），运行融合算子；
  - `benchmark`：CPU，`is_benchmark_task=True`，FP64 参考；
  - `golden`：CPU，`is_benchmark_task=False`，NPU 同精度的 CPU 实现（FP32 内部）。

## 生成

```bash
python3 gen_chunk_gated_delta_rule_fwd.py --summary          # 255 条，打印分布
GEN_CASES_DTYPE_NUMBERS=255 \
  atk case -f ./chunk_gated_delta_rule_fwd.yaml \
    -p ./gen_chunk_gated_delta_rule_fwd.py -dt 255 -en 0 -s 20260813
```

生成器冻结 255 条 profile：4 layout × 5 scenario × chunk 64/128 × V 128/256 × 定长/变长 ×
状态与精度开关；其中 id 96–99 与 221–224 是 `state_initial_only` + `state_v_first=true` +
`use_exp2=true` + `use_qk_l2norm_in_kernel=false` + `T=3`（`cu_seqlens=[0,1,2,3]`）的复现形态。

`--inputs legacy` 只输出 yaml 声明的 11 项，供旧执行器使用；默认输出 21 项。

## 执行

```bash
# 生成后把 JSON 放到执行阶段读取的位置
cp result/chunk_gated_delta_rule_fwd/json/all_chunk_gated_delta_rule_fwd.json \
   ./atk_chunk_gated_delta_rule_fwd.json

atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/accuracy/ \
    node --name cpu_reference --backend cpu --output_path ./atk_output/accuracy/ \
    task -c ./atk_chunk_gated_delta_rule_fwd.json --task accuracy --bm_device cpu \
    -p ./executor_chunk_gated_delta_rule_fwd.py -s 0 -e 255
```

日志中应出现三行角色：

```
[gdn-double-atk] case=N role=benchmark target=cpu_fp64_reference
[gdn-double-atk] case=N role=golden    target=cpu_same_precision_reference
[gdn-double-atk] case=N role=dut       target=chunk_gated_delta_rule_fwd node=npu_dut
```

也可以继续使用 `work_tool/FLA_ATK/run_test_cpu.sh`，它按同样的 node 配置调用 ATK。

## 其他检测

下列命令与精度执行风格一致，`-s/-e` 按需截取 case 范围。确定性、内存安全、性能都只跑
NPU 节点，不接 CPU benchmark。

性能（`performance_device`，保存 profile）：

```bash
atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/perfermance/ \
    task -c ./atk_chunk_gated_delta_rule_fwd.json --task performance_device \
    -p ./executor_chunk_gated_delta_rule_fwd.py -s 0 -e 255 \
    --save_data profile -sp
```

确定性（`accuracy_dc`，循环比对输出一致性）：

```bash
atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/accuracy_dc/ \
    task -c ./atk_chunk_gated_delta_rule_fwd.json --task accuracy_dc \
    --dc_loop_nums 50 \
    -p ./executor_chunk_gated_delta_rule_fwd.py -s 0 -e 255
```

偶发 NaN/Inf 可在运行前设置 `GDN_ATK_FAILURE_DUMP="$PWD/atk_output/nonfinite"`。
仅当执行器检测到非有限输出时，才会在该目录保存包含实际输入、全部公开输出、
case 配置及首个错误索引的 `.pt` 现场文件，并在异常中打印文件路径；不设置该变量时
不保存额外文件。单次复跑通过不能排除时序问题，建议结合上述 `accuracy_dc` 循环捕获现场。

环境变量契约：

| 项目 | 行为 |
| --- | --- |
| 名称与默认值 | `GDN_ATK_FAILURE_DUMP`；未设置或为空字符串时不创建转储目录或文件 |
| 生效范围与消费方 | 仅当前 ATK worker 进程中的 `executor_chunk_gated_delta_rule_fwd.py`；不影响算子 kernel、CPU 标杆或其他算子 |
| 路径与优先级 | 仅接受环境变量指定的目录，展开 `~` 后转为绝对路径并递归创建；没有命令行参数或配置文件覆盖关系 |
| 文件与并发 | 仅检测到非有限输出时写入一个 `.pt`；文件名包含 case、角色、输出槽位、PID 和纳秒时间戳，避免 worker 间重名 |
| 异常值与生命周期 | 目录创建或保存失败不替换原始非有限异常，而是在其中追加 `failure_dump_error`；文件不会自动清理，由调用方管理磁盘空间 |
| 验证与回退 | 分别检查未设置、有效目录、不可写目录和 accuracy_dc 重复捕获；取消设置该变量即恢复不转储行为 |

内存安全（`mssanitizer` 包裹 ATK `run` 任务）：

perf/内存检测的随机输入使用非正 `g`、非负 `beta`，并保留长链 `g` 的幅度限制；
通用 accuracy 用例仍覆盖带符号输入。这样约束的原因是长链递推的数值稳定性，不是
chunk 内 `Exp(prefix)` 溢出：本地 FP64 逐 token 对照已复现带符号随机 `g` 会使数学
state 超过 FP32 表示范围。执行器报告的 NaN/Inf 应先与该数值发散区分，它不是
mssanitizer 已发现内存越界的证据。

```bash
MSS_LOG="$PWD/atk_output/mssanitizer.log"
mkdir -p ./atk_output && touch "$MSS_LOG"
mssanitizer --tool=memcheck -- \
    atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/mss \
    task -c ./atk_chunk_gated_delta_rule_fwd.json \
    -p ./executor_chunk_gated_delta_rule_fwd.py --task run --mssanitizer \
    -msl "$MSS_LOG" -s 0 -e 255
```

`-msl` 必须用**绝对路径**并在运行前 `touch` 预建：ATK celery worker 的工作目录与发起端
不同，相对路径会在 worker 侧解析成别的位置，归档端按发起端路径找不到日志文件
（`FileNotFoundError: ... mssanitizer.log`）。该失败属于日志归集问题，不代表被测 case
的内存检测结论。

显存（`memory_device` 任务，结果写入 db 并保存 profile）：

```bash
atk node --name npu_dut --backend npu --devices 0 --output_path ./atk_output/memory/ \
    task -c ./atk_chunk_gated_delta_rule_fwd_perf.json \
    -p ./executor_chunk_gated_delta_rule_fwd.py --task memory_device \
    -s 0 -e 255 --save_data db -sp
```

## 与 lightweight 测试的关系

- `tests/lightweight_gdn_fwd.py`：算子自带的自测脚本，包含 CPU golden、NPU 拼接对照与
  中间量 dump，不依赖 ATK；
- 本目录：ATK 泛化用例与双标杆执行器，用于交付方框架下的精度判定。
