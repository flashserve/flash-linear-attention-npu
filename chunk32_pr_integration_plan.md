# Chunk32 双 Tiling Key 接入与收尾计划

日期：2026-12-23

## 1. 唯一目标架构

最终只保留一个 `ChunkKdaFwdFused`，并且只有两条执行路径：

```text
ChunkKdaFwdFused
├── tiling key 0：原始 base，不执行 full export
└── tiling key 1：scheduled，执行 full export
```

这里的 **base 只指原始、不 export 的实现**。

以下路径不属于最终架构，必须删除：

- direct base full-export；
- key 1 到 direct full-export 的 fallback；
- 独立 `ChunkKdaFwdFusedExport`；
- 第三个 tiling key 或其他并行实现。

不得修改 chunk64 的代码、测试或 dispatch。

## 2. 两个 tiling key 的边界

### 2.1 tiling key 0：原始 base

key 0 只保留原始前向能力和原有输出，不承担本 PR 新增的 recompute/h/保存值导出。

**key 0 的算子执行相关代码不得更改，必须保持 PR 前的执行逻辑。** 不要求整个文件机械地零 diff，但不允许以“输出逐位相等”为理由修改执行路径：

- 不修改 PR 前 base 的 Run/Process、AIC/AIV、Prepare、tail、state、copyout、同步、寻址和数值计算；
- 不修改这些执行路径调用的共享 helper；
- 不把 direct full-export、scheduled 同步或新增执行期 output flags 留在 key 0；
- scheduled 需要的执行 helper/常量在自己的 namespace 和文件中独立保存；
- 允许统一入口的 key 分发、必要的注册/参数传递、声明和不改变执行语义的文档调整。

```cpp
// key 0：调用 PR 前原有实现，执行逻辑不变
KdaForward::Chunk32::Run(...);
```

key 0 不得因为收到 full-export 输出指针就变成 direct full-export，也不得包含 scheduled 的导出实现。验收时对照 PR 基线审查 key 0 的执行相关代码，而不是要求非执行代码完全没有 diff。

### 2.2 tiling key 1：scheduled full export

key 1 的所有请求都必须进入 scheduled task binding 和 scheduled AIC/AIV Process：

```cpp
if (TILING_KEY_IS(1)) {
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
    RunScheduled(...);
} else if (TILING_KEY_IS(0)) {
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
    RunOriginalBase(...);
}
```

`KERNEL_TASK_TYPE` 必须放在对应的 `TILING_KEY_IS` 分支内。只在函数顶部写 `KERNEL_TASK_TYPE_DEFAULT + KERNEL_TASK_TYPE(1)` 可能只生成 key 1，导致 key 0 没有执行体。构建后必须检查 kernel JSON 的 `kernelList` 同时包含 key 0 和 key 1。

入口中不得再出现：

```cpp
key 1 条件不满足 -> direct full-export
key 1 条件不满足 -> 其他 base export 实现
```

场景差异由 scheduled 的任务绑定、有效行和输出 mask 处理，不能通过回退路径规避。

## 3. 输出契约

### 3.1 原有输出

- `attnOut/aqkOut` 必选；
- `akkOut` 可选；`akkOut=nullptr` 时分配完整内部 GM scratch，不能使用一元素 dummy；
- final state 按原有公开语义输出。

### 3.2 recompute 输出

`gk/qg_scaled/kg/v_new/h` 按一个 recompute 组处理：

- 组内输出不能只请求一部分；
- qg 使用完成后的 qd，不重新构造未乘 scale 的 qg；
- kg 复用 kRes 和原有最终 BF16 cast；
- gk 是 chunk-local natural-log cumulative gate 乘 `log2e`，不包含跨 chunk 的 `G_0`；
- h 是每个 chunk 更新前的 previous state；
- h 使用独立 ND staging，连续写 GM。

### 3.3 保存值输出

```text
q_hat/k_hat：BF16，query-head 输出
q_rstd/k_rstd：FP32，query-head 输出
beta_eff：FP32，value-head 输出
```

支持任意子集：

- 任意一项被请求时，五项 compute tensor 都准备好；缺失公开输出使用完整内部 GM scratch；
- 全不请求时关闭 saved-value export，只使用小占位，不分配 q_hat/k_hat 的大块 GM；
- GVA 中只有 `value_head % qkGroup == 0` 的 owner task 写 query-head 保存值；
- `q_rstd/k_rstd` 使用公开 V2/ATK 的 epsilon 语义；
- `beta_eff` 是 FP32 sigmoid beta。

## 4. Host 的 key 选择

Host 根据公开输出请求选择 key：

- 普通原始前向：key 0；
- 完整 recompute 组、单独 h 或保存值导出请求：key 1；
- recompute 组只请求一部分：launch 前明确报错；
- key 1 设置必要的 output mask、`exportSavedValues`、varlen/state/tail 元数据。

一旦选择 key 1，device 必须走 scheduled；不得因为 varlen、final_state、GVA、tail 或空序列而改走 base。

## 5. scheduled 的统一任务模型

### 5.1 任务绑定

```text
dense task  = batch * HV + value_head
varlen task = sequence * HV + value_head
qk_head     = value_head / qkGroup
owner       = (value_head % qkGroup == 0)
```

每个 task 绑定：

- q/k/v/g/beta/A_log/dt_bias 的 GM 基址与实际 token 行距；
- attn/Aqk/Akk；
- gk/qg_scaled/kg/v_new/h；
- q_hat/k_hat/q_rstd/k_rstd/beta_eff；
- initial/final state；
- `seq_len/group_count/task_chunk_base`；
- `validRows/exportSavedValues/owner`。

AIC/AIV Process、addrUB 和 SyncCV 仍使用选定 schedule。任务绑定只处理公开元数据和地址，不重写调度流水。

### 5.2 varlen 地址规则

varlen 的物理 task id 是 `sequence * HV + head`，不能把它直接当成 head-major GM 的 head 下标：

```text
value_head = task_id % HV
query_head = value_head / qkGroup
token_begin = cuData[sequence]
token_end   = cuData[sequence + 1]
```

head-major GM 使用 `value_head/query_head + total_tokens` 寻址，token-major attn 使用 `token_begin * HV + value_head` 寻址。

`dt_bias` 等输入必须在完成任务地址绑定后装载，不能在 scheduled `Init()` 中提前按物理 task id 读取。

### 5.3 tail

使用与 base 一致的有效行处理：

- q/k 无效行补零；
- raw g 无效行填 `-inf`；
- q/k 归一化使用 `sum(x^2) + epsilon`，避免零尾行产生 Inf；
- beta_eff 无效行清零；
- v 无效行清零，避免 `0 * NaN` 污染；
- attn/Aqk/Akk/gk/qg/kg/v_new/保存值只写 `validRows`；
- h 仍写有效 chunk 更新前的完整 previous state；
- T1 使用 base 的单行特化，避免通用公式中的 `-inf - (-inf)`；
- A_log 下溢时防止 `0 * -inf` 产生 NaN。

有效行处理位于普通 loader/writer wrapper，不往 VF 中增加运行时分支。

### 5.4 GVA

- q/k 和 query-head 保存值使用 `qk_head=value_head/qkGroup`；
- v/g/beta/v_new/h/beta_eff 使用 value head；
- query-head 保存值只由 owner task 写出；
- attn/Aqk/Akk 使用公开 value-head 布局；
- 去重判断只位于任务/地址层。

### 5.5 initial/final state 与空序列

- 无 initial state 时使用 zero-state 初始化；
- 有 initial state 时完成 FP32 ND 到内部 NZ state 的装载；
- final state 在最后一组 state 更新完成后写回；
- varlen state 按 `[sequence * HV + value_head]` 寻址；
- 空序列不进入 scheduled Process，final state 等于 initial state；无 initial state 时为零；
- `stateVFirst` 继续使用现有 Host 转换。

varlen + final_state、varlen + GVA + final_state 都必须在 scheduled 内实现，不能回退。

## 6. 当前实现状态

### 6.1 已验证的 scheduled 场景

| 场景 | ATK 结果 |
|---|---|
| dense 对齐与 FP32 gate/beta | `596 / 556` Pass |
| T1 | `1588` Pass |
| T96 | `1597` Pass |
| dense GVA | `1596` Pass |
| dense initial_state | `1591` Pass |
| h-only | 原始 `601` Pass；其余四个 recompute 输出使用完整内部 scratch |
| mixed-tail varlen | 原始 `552` Pass |
| varlen 多序列、空序列 | 临时定向验证 Pass |
| saved-value 任意子集 | 32 种 mask 全部 Pass |
| saved-only（无公开 recompute/h） | 32 种 mask 全部 Pass；recompute/h 使用完整内部 scratch |
| optional Akk | `akkOut=nullptr` 与非空输出逐位一致 |
| negative guards | 全部 7 个 V2 guard 及旧入口拒绝检查 Pass |
| key 0 普通 varlen | `508` Pass；kernel JSON 已确认同时包含 key 0/1 |
| varlen + GVA + final_state | `1599` 的 scheduled 与 direct 实验路径所有输出逐位一致 |

`1599` 相对 FP64 golden 仍有 final_state 小值域误差，该误差在 direct 实验路径中完全相同，不能归因于 scheduled 接入；后续按原始 base/golden 的 state 语义单独处理。

临时定向 case、A/B 脚本和输出只用于本地验证，不新增到 PR 测试文件。

### 6.2 尚未完成的架构收尾

当前双 key 结构已经落地，剩余收尾为：

1. 原始 chunk32 ATK 94 个用例已全部通过：前 74 个与 `582–601` 的 20 个均为 `accuracy=True`，剩余段汇总 `Total Task: 20, success 20, failed 0`。chunk64 smoke `250` 当前报 `attn_out contains NaN or Inf`，不修改 chunk64，需单独核对现有部署；
2. final_state 小值域 golden 差异需按原始 base/golden 语义单独定位。

key 0 已使用 `ee2ae63a` 的普通 base：`Run` 忽略 qg/kg/v_new/h，不包含 direct full-export；case 508 在双 key 正确生成后 Pass。direct 代码和 key 1 fallback 已移除。h-only、saved-only 和 saved-value 任意子集均已接入 scheduled，并为未公开的 recompute/h 输出分配完整内部 scratch。

## 7. 收尾实施顺序

### 第一步：统一 key 1 入口（已完成）

device 入口已改为：

```text
key 0 -> 原始 base
key 1 -> scheduled task binding + scheduled Process
```

已移除 key 1 对 dense/varlen/final_state 的 fallback 条件，后续缺口必须在 scheduled 内修复，不能恢复 fallback。`KERNEL_TASK_TYPE` 已放入各自 key 分支，kernel JSON 已确认 key 0/1 都生成。

### 第二步：补齐 varlen final_state（接入已完成，golden 差异另列）

- 按序列绑定 initial/final state；
- 处理 stateVFirst；
- 处理空序列 final=initial/zero；
- 验证 varlen + GVA + final_state；
- 验证 varlen + tail + final_state。

### 第三步：统一 key 1 输出请求矩阵（已完成）

- 完整 recompute 组；
- 单独 h；
- saved-value 任意子集和全不请求；
- saved-only 时为 recompute/h 分配完整内部 scratch；
- optional Akk；
- 所有组合都只走 scheduled。

### 第四步：删除 direct full-export，并恢复 PR 前 base（已完成）

已删除 direct recompute/full-export 执行路径，key 0 使用 `ee2ae63a` 的普通 base。该版本的 `Run` 忽略 qg/kg/v_new/h，只处理原有输出；key 1 不存在 fallback。

- direct recompute/full-export Process；
- direct 专用 copyout/staging；
- 只为 direct full-export 服务的 output flags 和地址逻辑；
- key 1 的所有 fallback 分支。

同时逐项对照 PR 基线检查 key 0 的执行相关代码，确保 base 的 Run/Process、执行 helper、数值路径和 state/tail 处理保持原有逻辑。不能只删除入口分支而保留对 base 执行路径的改写；非执行的入口分发、注册、参数传递和文档调整不受此限制。

删除后 key 0 必须仍是原始、不 export 的 base，且执行相关代码与 PR 前一致。

### 第五步：最终回归

- 原始 chunk32 ATK 全量用例；
- dense/tail/GVA/varlen/state/empty；
- saved-value 32 种 mask；
- optional Akk 非空与 nullptr；
- 部分 recompute 请求和非法组合的 negative guards；
- chunk64 smoke；
- 最终二进制确认不存在 direct full-export/fallback；
- 对 PR 基线检查 key 0 的执行相关代码未改变，并运行 key 0 原始回归。

## 8. 数值与性能验收

### 8.1 数值

- 所有 full-export 输出必须通过公开 ATK/FP64 golden；
- 不以 direct full-export 代替原始 base 作正确性证据；
- 如需 base 对照，attn/final_state 与原始 base 比较，新增 full-export 输出只接受 scheduled 与公开 golden 的比较；
- final_state 的小值域差异需按原始 base 和公开 golden 单独定位。

### 8.2 性能

真实 PR ACLNN 路径，H96/T8192，分别测量 saved-value 开启和关闭：

- warmup 3 次，统计 20 次；
- 记录 wall time 和 msprof device time；
- 区分 Host 布局转换与 device kernel 开销；
- 不使用 standalone 或 direct fallback 数字代替 PR 结果。

当前已测的 scheduled FP32 full-output device median 约为 `2657µs`，最终删除和全场景接入后重新测量。

## 9. 提交边界

只提交：

- fused host/kernel/op_api；
- scheduled 源码；
- L2/Stable/Python 的必要适配；
- 正式文档和已有测试的必要修改。

不提交：

- 独立 Export 算子；
- direct full-export/fallback；
- 临时定向 case、A/B 脚本、日志、profile；
- build、wheel、二进制、third_party、`__pycache__`；
- chunk64 修改。

全部数值通过前不提交、不推送。推送前 fetch，只允许普通 fast-forward；出现分叉即停止，不 merge、不 rebase、不 force push。
