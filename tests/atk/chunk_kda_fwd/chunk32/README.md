# chunk_kda_fwd / arch35 chunk32 ATK

本目录验证统一 `chunk_kda_fwd` 算子在 Ascend950 上的 chunk32 单 kernel 融合路径。
NPU 调用经过公开 Python 入口 `fla_npu.ops.ascendc.chunk_kda_fwd`，底层进入
`aclnnChunkKdaFwdV2`；正向精度用例不直接调用 fused 私有入口。CPU 侧使用同一 executor 中的
FP64 golden 和同精度 benchmark。

## 契约与 TilingKey

- `chunk_size=32` 仅用于 Ascend950 / A5；由独立 L0 算子 `ChunkKdaFwdFused` 承载（默认 TilingKey，自己的 `ChunkKdaFwdFusedTilingData`），经 `aclnnChunkKdaFwdV2` 路由；`ChunkKdaFwd`（V1）不再包含 chunk32 实现。
- q/k/v/o 为 BF16，`K=V=128`；公开 V2 的 g/beta 各自可为 BF16 或 FP32，任一为 FP32 时统一上转。
- 支持 dense batch、varlen、GVA、非 128 对齐尾块、initial/final state 和 NTD 原生布局。
- `safe_gate=true`、`use_gate_in_kernel=true`，必须提供 `A_log`；`dt_bias=None` 等价于零偏置。
- `use_qk_l2norm_in_kernel=true`、`use_beta_sigmoid_in_kernel=true`、
  `allow_neg_eigval=false`、`use_exp2=true`，epsilon 固定为 `1e-6`。
- 导出 `Aqk/Akk`，不导出其它 recompute 中间态或反向保存值；`chunk_indices`
  仅接受 canonical sequence-major 顺序。

| 算子路径 | TilingKey | 选择与源码证据 | 本子套件用例 |
| --- | --- | --- | --- |
| 既有 `ChunkKdaFwd` 非 fused 路径 | `1/2` | `fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp` 按模板条件执行 `SetTilingKey(... ? 2 : 1)` | 不由 chunk32 子套件新增；仍归父套件 |
| `ChunkKdaFwdFused` | 默认 | 公开 V2 host 在 `chunkSize == 32` 时选择 `RunChunkKdaFwd32Fused`，经 `l0op::KdaChunkForwardFused` 启动独立 L0 算子；`chunk_kda_fwd_fused_tiling.cpp` 不设 TilingKey | accuracy 0–39、performance 0–1、mss 0–4 |

公开运行选择证据位于
`fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp` 的
`aclnnChunkKdaFwdV2GetWorkspaceSize`：chunk32 分支进入独立 L0 算子 `ChunkKdaFwdFused`
（`fla/ops/ascendc/kda/chunk_kda_fwd_fused/`），不经过 `ChunkKdaFwd` 的 key 1/2。

## ATK 元数据与冻结用例

`chunk_kda_fwd_chunk32.yaml` 与三份冻结 JSON 均为真实签名输入：q/k/v/g/beta 真实
张量（dtype/range/shape），可选 initial_state/A_log/dt_bias、cu_seqlens/chunk_indices
与 scale/layout/各开关属性直接承载公开接口语义，不使用 marker/case_spec。
`gen_chunk_kda_fwd_chunk32.py` 只读加载并校验下列正式 JSON，accuracy 生成入口逐项复用
冻结内容，performance 和 mss 仅校验、不重新生成。三份 JSON 不由生成器重写。

| 文件 | 数量 | 覆盖 |
| --- | ---: | --- |
| `atk_chunk_kda_fwd_chunk32.json` | 135 | id 0–33：layout、长序列、尾块、initial/final state；id 34–35：FP32 g/beta + GVA + final_state；id 36–39：NTD/TND varlen、空序列、canonical indices、BF16/FP32 g/beta；id 40：T=128、H=HV=96 单 group 同步回归；id 41–134：94 条 fused compatible 回归 |
| `atk_chunk_kda_fwd_chunk32_perf.json` | 2 | B=1、H=HV=96、K=V=128、T=8192，BF16/FP32 g/beta |
| `atk_chunk_kda_fwd_chunk32_mss.json` | 5 | `ChunkKdaFwdFused`（经 V2 路由）的 dense、state、尾块和两种 varlen layout 代表用例 |

静态校验命令：

```bash
python3 tests/atk/chunk_kda_fwd/chunk32/gen_chunk_kda_fwd_chunk32.py --summary
# accuracy=135 performance=2 mss=5
```

精度使用官方 `cv_fused_double_benchmark`：`max<=5`、`avg<=1.5`、`rmse<=1.5`。
报告必须包含真实 NPU 输出及误差记录；`cpu_cpu_reference: []` 表示没有形成比较，
不能计为通过或直接当作数值失败。

### Aqk/Akk 输出验证（2026-11-30）

- 正式脚本固定比较 `attn_out,final_state,Aqk,Akk`。最终全量 135 条单轮精度通过 133 条；
  case 112/115 的 `final_state` 单轮失败与主线逐位一致，新增 `Aqk/Akk` 均通过。
- 失败子集按 `accuracy_lt` 做 100 轮 CT 复检：case 115 整体通过；case 89/112 的
  `Aqk` MARE/MERE 均通过。T=1 的点积后乘 scale 修正使 case 89 的全量单轮测试转为通过。
- `Aqk/Akk` 均为必选输出，空指针返回参数错误。10 个 guard、zero-head、lowerBound
  和 V1 拒绝测试全部通过。
- 性能（msprof warmup=3、iters=20）：dense BSND、H=HV=96、T=8192、K=V=128、BF16、
  无 state 时，主线 fused `Task Duration` 中位数 1465.363 µs，本功能 VF 生成 ND 并连续写出
  两次中位数 1499.356/1495.370 µs（+2.32%/+2.05%）；AIV MTE3 time 约 489 µs，
  低于软仿 NZ→ND 版本的 842.151 µs。BSND varlen、16 个逻辑序列、T_total=23948、
  H=HV=8、initial/final state、`state_v_first=true` 时，主线为 395.700 µs，本功能为
  406.675 µs（+2.78%）。

## 执行

```bash
# 可选：先指定 CANN 环境；当前 shell 还需准备好 ATK 和 fla_npu OPP。
export CANN_ENV=/path/to/cann/set_env.sh

bash tests/atk/chunk_kda_fwd/chunk32/run_chunk32_atk.sh accuracy 0
bash tests/atk/chunk_kda_fwd/chunk32/run_chunk32_atk.sh performance 0
bash tests/atk/chunk_kda_fwd/chunk32/run_chunk32_atk.sh mssanitizer 0

# 负向回归（raw ABI 探针，只跑 GetWorkspaceSize 阶段）：
# 公开 V2 的 H=HV=0 dense/NTD varlen、H/HV 上限与 lowerBound 范围、
# 十个 chunk32 守卫文案，以及 V1 对 chunk_size=32 的整体拒绝。
python3 tests/atk/chunk_kda_fwd/chunk32/negative_chunk32_zero_heads.py
python3 tests/atk/chunk_kda_fwd/chunk32/negative_chunk32_head_lowerbound.py
python3 tests/atk/chunk_kda_fwd/chunk32/negative_chunk32_v2_guards.py
python3 tests/atk/chunk_kda_fwd/chunk32/negative_chunk32_v1_rejects_chunk32.py
```

设备号由执行环境选择。输出默认写入本目录的 `atk_output/`，可用 `ATK_OUTPUT_ROOT` 改到其他位置；
生成结果不得提交。性能结论以 device `Task Duration` 为准，不与 wall time 混用。

### 测试环境变量契约

这些变量只作用于当前 ATK 测试进程，不被 Torch 公开接口、host 或 kernel 读取。正式 accuracy
矩阵覆盖 135 条用例，固定使用下表配置；performance 和 mssanitizer 使用同一执行器。它们是
chunk64 executor 的既有测试约定，chunk32 不改变其优先级或回滚方式。

| 变量 | 默认值及消费者 | 非法值行为 | 生命周期与回滚 |
| --- | --- | --- | --- |
| `KDA_ATK_REFERENCE_WORKERS` | 默认 `48`，控制 CPU 同精度 reference 的线程数；正式脚本固定为 `1` | 非整数在 import 时由 `int()` 报错；小于 1 在线程池创建时报错 | import 时读取；unset 恢复默认，正式脚本始终覆盖为 1 |
| `KDA_ATK_REFERENCE_CACHE_ENTRIES` | 默认 `1`，限制进程内 legacy reference LRU 缓存条数；`0` 或负数禁用缓存 | 非整数在 import 时报错；非正数不报错，按禁用缓存处理 | import 时读取，进程退出即清空；unset 恢复默认 |
| `KDA_ATK_VISIBLE_OUTPUTS` | 默认空，比较全部输出；正式脚本固定为 `attn_out,final_state,Aqk,Akk` | 未知输出名抛出 `ValueError` | 每次执行读取；unset 恢复比较全部输出 |
| `KDA_ATK_TRACE_SEED` | 默认关闭；仅 `1` 打印 device、输入 schema、case ID 和 seed | 其他值均视为关闭，不改变输入或精度结果 | 每次初始化读取；unset 关闭，仅用于定向调试 |
| `KDA_ATK_ALLOW_NONFINITE_OUTPUT` | 默认关闭；仅 `1` 允许 NaN/Inf 落盘并打印数量，否则立即报错 | 其他值均视为关闭；开启只用于诊断，不属于验收配置 | 每次输出检查读取；unset 恢复失败即报错 |

环境变量优先于内置默认值；`run_chunk32_atk.sh` 对 workers 和 visible outputs 的显式设置优先于
外部环境。Triton 对照入口固定为 `fla.ops.kda.chunk_fwd:chunk_kda_fwd`，不再提供环境开关。
