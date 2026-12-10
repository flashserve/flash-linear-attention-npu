# OpNameFused 示例算子说明（形态 C：只有 L2）

<!--
示例文件：fla/ops/ascendc/ops_classify/op_name_fused/README.md

注意事项：
  1. 本算子没有 def、没有 op_kernel：它只把已有算子的 L0 拼成一个公开入口。
  2. 本文件必须写清三件事：组合了哪些算子、各自的输入输出如何衔接、什么条件下回落/报错。
  3. 输出布局规则以本文件为准；被组合算子的内部布局不在这里重复定义，只写"如何转换"。
  4. 支持范围要写死（dtype/layout/chunk_size/连续性），不支持时返回 ACLNN_ERR_PARAM_INVALID。
-->

> 本文为组合算子的工程示例；子算子实现和设备验收需在真实工程中补齐。

## 组合关系

```text
OpNameFused(x, g, ...) =
    OpName        （主实现，产出 y/state/x_norm）
      -> OpNameTail（尾部归一化，产出 tail）
```

两次调用在同一个 aclOpExecutor 内登记，一次 `GetWorkspaceSize` + 一次 launch 完成；
中间张量由 executor 内部持有，不对外暴露。一次 launch 指一次公开调用，内部可以调度多个 kernel。

## 输入输出

| 参数 | 必选/可选 | 说明 |
| --- | --- | --- |
| `x`、`g` | 必选 | 与 `OpName` 相同 |
| `a_log`、`initial_state`、`cu_seqlens`、`chunk_indices` | 可选 | 直接传给 `OpName` |
| `layout`、`scale`、`chunk_size`、`epsilon` | 属性 | 与 `OpName` 相同 |
| `y` | 必选输出 | 来自 `OpName` |
| `state`、`x_norm` | 可选输出 | 来自 `OpName`；同时给出或同时为空 |
| `tail` | 可选输出 | 来自 `OpNameTail`，需要尾部归一化时给出 |

## 已知限制

1. `x` 必须为 BF16、`D=128`、`chunk_size=64`、公开输出连续；其它组合返回
   `ACLNN_ERR_PARAM_INVALID` 并提示改用 `op_name` 单算子入口。
2. 本算子**不支持** `output_mode` 属性：档位由公开输出指针组合推导（`y` / `save` / `save+tail`）。
3. 依赖算子未编译时（只编本算子），组合入口会在 tiling/launch 阶段报错并指向缺失依赖；
   不要把这种情况静默降级成单算子路径。
4. 三个 SoC 共用同一入口；平台差异在被组合算子的 kernel 里，不在本层。
5. 依赖算子的配置与 kernel 产物必须随本算子一起构建与打包：过滤构建（只列本算子）时必须按
   `<算子>_depends` 展开依赖闭包，否则会在调用本入口时报 `aclnnStatus=561103` +
   `Config_Error(EZ1013): ... the JSON configuration file of operator ... cannot be found`。
   这是依赖配置缺失，不是数值问题；发布前要用一次"只列本算子"的过滤构建验证包自洽。

## 调用与返回值

```python
import torch
import torch_npu
from fla_npu.ops.ascendc import op_name_fused

x = torch.randn(1, 64, 2, 128, device="npu", dtype=torch.bfloat16)
g = torch.randn(1, 64, 2, device="npu", dtype=torch.bfloat16)
y, state, x_norm, tail = op_name_fused(
    x, g, layout="BSND", chunk_size=64,
    return_saved=True, with_tail=True,
)
```

固定返回 `(y, state, x_norm, tail)`；`return_saved=False` 时 state/x_norm 均为 None，
`with_tail=False` 时 tail 为 None。按本示例三档策略，with_tail=True 必须同时 return_saved=True。
不满足支持范围时由 L2 报错，调用方显式选择单算子入口，不静默禁用 tail。

## 配套文档

[API](docs/api.md) | [组合设计](docs/design.md) | [ATK 测试](../../../../../tests/atk/op_name_fused/README.md)
