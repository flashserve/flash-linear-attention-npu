# OpName API

<!--
示例文件：fla/ops/ascendc/ops_classify/op_name/docs/api.md

注意事项：
  1. 本文是全部公开接口的唯一定义来源：Python 入口、aclnn L2 签名、返回码、可选输出语义都在这里。
  2. 可选输出必须写清"传 nullptr 时的语义"，以及"传与不传是否影响计算结果"（本算子：不影响，逐位一致）。
  3. 返回码章节要与代码里的 `OP_LOGE_FOR_*`/`FLA_NPU_DFX_*` 分支逐条对应，写清触发条件、实际值、
     期望值和结构化报错内容。
  4. 布局规则要区分"输入由 layout 解释"和"输出固定布局"；不要把输出写成跟随 layout。
  5. 不新增独立的 aclnn*.md；本文件是唯一接口文档。
  6. 原地（in-place）语义必须在本文件写全：哪些参数会被写回、控制开关的默认值与含义、
     `requires_grad` 限制、返回值与被写回的是否同一张量、以及当前限制（无 FakeTensor/functionalization）。
-->

## Python 入口

```python
from fla_npu.ops.ascendc import op_name

y, state, x_norm = op_name(
    x, g, a_log=None, initial_state=None,
    cu_seqlens=None, chunk_indices=None,
    layout="BSND", scale=1.0, chunk_size=64, epsilon=1e-6,
    return_saved=False,        # True 时请求 state 与 x_norm
)
```

`return_saved=False` 时 `state`、`x_norm` 返回 `None`，且结果与 `True` 时逐位一致，只有是否落公开 GM 的区别。
返回 tuple 始终为 `(y, state, x_norm)`，不会因保存策略减少槽位；完整输入构造见
[算子 README](../README.md#调用示例)。

## aclnn L2

```cpp
aclnnStatus aclnnOpNameGetWorkspaceSize(
    const aclTensor *x, const aclTensor *g, const aclTensor *aLogOptional,
    const aclTensor *initialStateOptional, const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional, const char *layout, double scale,
    int64_t chunkSize, double epsilon,
    const aclTensor *yOut,          // 必选
    const aclTensor *stateOut,      // nullptr = 本次不导出
    const aclTensor *xNormOut,      // nullptr = 本次不导出
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnOpName(void *workspace, uint64_t workspaceSize,
                            aclOpExecutor *executor, aclrtStream stream);
```

先调用 GetWorkspaceSize 校验并登记任务，再分配返回大小的 workspace，使用同一 executor
和有效 stream 调用 Launch；输入、输出及 workspace 均须保持到 stream 执行完成后再释放。

输出指针组合只支持两档，其它组合返回 `ACLNN_ERR_PARAM_INVALID`：

| 组合 | 档位 | 行为 |
| --- | --- | --- |
| 只传 `yOut` | `none` | 只计算并写出 `y` |
| `yOut` + `stateOut` + `xNormOut` | `save` | 额外写出状态与归一化中间量 |

## 布局

1. `layout` 只解释 `x/g` 输入；`y` 固定为 BSND 或 TND。
2. `state` 固定 `[B,H,chunk_count,D]`，与 `layout` 无关。
3. `x_norm` 固定与 `x` 相同的逻辑布局，内部按 head-major 计算，L2 导出时按输入布局写出。

### 连续性契约

每个输入的连续性要求是公开契约的一部分，必须逐项写清（L2 只按本表处理，不做整批连续化）：

| 输入 | 连续性要求 | L2 的处理方式 |
| --- | --- | --- |
| `x`、`g`、`a_log` | **要求连续** | 非连续时对**该输入**做一次 `l0op::Contiguous`（算子内部按紧凑行主序寻址） |
| `initial_state` / `state` | 支持非连续（按 stride 寻址） | 用 `CreateView` 传递，**不做连续化**：保持调用方 stride；涉及原地写回时保持原对象语义 |

布局改写（layout 物化、`reshape`/`transpose`、打包 TND 视图）只在确实需要时做一次明确的 `Contiguous`
或 `ViewCopy`，并在这里注明这次拷贝的代价；其余情况按 view 传递。适配层（Stable-ABI）不做任何 dense 拷贝。

## 原地（in-place）语义

当前示例的 `initial_state` 是输入，`state` 是独立导出结果，没有原地更新开关。
真实算子若支持把 state 写回调用方张量，应保留本节并按以下层次补充：

| 层 | 落点 | 要求 |
| --- | --- | --- |
| `def` | `Input("<state>")` 与 `Output("<state>")` 成对声明 | 用属性（如 `inplace_final_state`）声明"写回调用方张量 / 写内部 scratch 并作为返回值"；不用 optional 输出表达原地 |
| aclnn L2 | 输入 `*Ref` 与输出 `*Out` 两个槽位 | 调用方把同一张张量传给两处；L2 对两槽做 `CreateView` 并校验 shape/dtype 一致 |
| Stable-ABI | schema `Tensor(a!)` + 适配层原样调用 | 不在调用前做连续化或拷贝；原地参数按 schema 传给 aclnn |
| Python | `MUTATED_ARGUMENTS`（必要时 `MUTATION_FLAGS`） | 拒绝被写回张量的 `requires_grad=True`；调用成功后 `increment_version()`；按上游语义把被改写张量原对象返回 |

限制与回归：当前没有 FakeTensor / functionalization，暂不能作为 compiler-visible op 入图；Stable schema 与
`MUTATED_ARGUMENTS` 的原地声明须一致；契约回归见 `tests/stable_abi/regression_mutation_contract.py`。

## 返回值

| 返回码 | 触发条件 |
| --- | --- |
| `ACLNN_ERR_PARAM_NULLPTR` | `x`、`g`、`yOut` 为空 |
| `ACLNN_ERR_PARAM_INVALID` | dtype 不在当前平台支持列表内（见下表）；输出 dtype 与输入跟随关系不符；`D != 128`；`chunk_size` 非 64/128；`epsilon <= 0`；`scale` 非正；`cu_seqlens` 首元素非 0 / 非单调 / 末元素与总 token 数不符；`chunk_indices` 未与 `cu_seqlens` 同时给出；输出指针组合不是 `none`/`save` |
| `ACLNN_ERR_INNER_NULLPTR` | 内部张量或 workspace 申请失败 |

校验归属：上表所有拦截都在 **host 侧**完成——参数与档位组合在 L2 `CheckParams`，平台差异、shape/dtype
二次确认与规模上限在 tiling 校验；kernel 只消费已判定合法的输入与 tiling 数据，不再重复校验、
不返回错误码、不用日志当拦截。Python/Stable 只整理参数、补齐默认值、分配输出并调用，
不提前拦截参数或支持范围错误。

## dtype 契约（按平台校验）

允许列表随平台变化，L2 用 `GetCurrentPlatformInfo().GetCurNpuArch()` 取当前平台的列表后再逐张量校验；
报错要说明"哪张张量、允许哪些 dtype、实际是什么"。

| 张量 | A2/A3 | A5 |
| --- | --- | --- |
| `x`、`y` | BF16 / FP16 | BF16 / FP16 |
| `g` | BF16 | BF16 / FP32 |
| `a_log` | FP32 | FP32 |
| `initial_state` / `state` | 与 `x` 同 dtype | 与 `x` 同 dtype |
| `x_norm` | FP32 | FP32 |

`CheckParams` 的校验顺序：① 必选指针非空 → ② attr 合法性 → ③ 可选输出指针组合 → ④ dtype → ⑤ shape。
