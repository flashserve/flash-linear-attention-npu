# OpNameFused API

输入、属性和支持范围见 [算子 README](../README.md)；本文件补充组合入口的接口与输出策略。

## Python 入口

```python
def op_name_fused(x, g, *, a_log=None, initial_state=None, cu_seqlens=None,
                  chunk_indices=None, layout="BSND", scale=1.0,
                  chunk_size=64, epsilon=1e-6, return_saved=False,
                  with_tail=False):
    """Return (y, state_or_none, x_norm_or_none, tail_or_none)."""
```

Python/Stable 负责整理参数、补齐默认值和分配输出；L2 校验支持范围与输出指针组合。

## aclnn L2

```cpp
aclnnStatus aclnnOpNameFusedGetWorkspaceSize(
    const aclTensor *x, const aclTensor *g, const aclTensor *aLogOptional,
    const aclTensor *initialStateOptional, const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional, const char *layout, double scale,
    int64_t chunkSize, double epsilon,
    const aclTensor *yOut, const aclTensor *stateOut, const aclTensor *xNormOut,
    const aclTensor *tailOut, uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnOpNameFused(void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

所有子 L0 在同一 executor 登记；查询 workspace 后，调用方申请足量空间并调用 Launch，
输入、输出和 workspace 在 stream 完成前保持有效。无需分别启动两个子算子的公开接口。

## 输出组合

`yOut` 必选，其余指针按下表组合；None/nullptr 表示本次不导出：

| Python 策略 | stateOut / xNormOut | tailOut | 档位 |
| --- | --- | --- | --- |
| return_saved=False，with_tail=False | 都为空 | 空 | none |
| return_saved=True，with_tail=False | 都非空 | 空 | save |
| return_saved=True，with_tail=True | 都非空 | 非空 | save_tail |

仅提供 stateOut/xNormOut 之一、或仅请求 tail，均返回 `ACLNN_ERR_PARAM_INVALID`。
输入和前三项输出沿用 [OpName 合同](../../../../../../../L2独立算子示例/fla/ops/ascendc/ops_classify/op_name/docs/api.md)，
不因组合而修改布局或数值语义；tail 的 shape/dtype 和公式须按实际 OpNameTail 接口填写。

## 返回码与兼容性

必选指针为空返回 `ACLNN_ERR_PARAM_NULLPTR`；非法输出组合或超出支持范围返回
`ACLNN_ERR_PARAM_INVALID`，由 L2/tiling 报告参数名、实际值和期望值。
依赖缺失应点名缺失算子，不静默回退；公开 C 签名交付后不改顺序，扩展能力使用新版本接口。
