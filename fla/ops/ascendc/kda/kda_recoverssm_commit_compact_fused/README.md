# kda_recoverssm_commit_compact_fused

## 功能

融合执行多层 KDA（Key-Delta Attention）状态提交重放与卷积历史窗口整理，单次调用原位更新全部层的 `state` 状态池与 `conv` 卷积池，支持普通提交模式和带边界快照的对齐提交模式。

## 输入

| 参数 | 类型与形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `conv` | `Sequence[Tensor]`，D 层 `[P, C, W]` | FP16 / BF16 | 逻辑 `[P, C, W]` 卷积历史池（支持 PCW `stride[-1]=1` 与 PWC `stride[1]=1`），原位更新 |
| `state` | `Sequence[Tensor]`，D 层 `[P, HV, V, K]` | FP32 / BF16 | KDA 状态池（`K` 轴 `stride=1`），原位更新 |
| `correction` | `Sequence[Tensor]`，D 层 `[R, HV, S, V]` | FP32 | Verify 阶段保存的校正量缓存 |
| `normalized_key` | `Sequence[Tensor]`，D 层 `[R, HK, S, K]` | BF16 | Verify 阶段保存的归一化 key 缓存 |
| `decay` | `Sequence[Tensor]`，D 层 `[R, HK, S, K]` | BF16 | Verify 阶段保存的逐列衰减系数缓存 |
| `state_indices` | `Tensor[B]` | INT32 | 每条请求的源物理块号 `src` |
| `state_commit_lens` | `Tensor[B]` | INT32 | 每条请求的完整提交长度 `T` |
| `final_state_indices` | `Tensor[B]` | INT32 | 每条请求的最终写回目标物理块号 `dst` |
| `boundary_commit_lens` | 可选 `Tensor[B]` | INT32 | 对齐模式下边界分支有效行取 `T`，普通行取 `0` |
| `boundary_state_indices` | 可选 `Tensor[B]` | INT32 | 对齐模式下边界快照写回目标物理块号 |
| `boundary_recovery_lens` | 可选 `Tensor[B]` | INT32 | 对齐模式下边界快照前缀长度 `L` |

## 输出

无独立返回张量（Python 返回 `None`）；所有结果原位写回 `state` 和 `conv` 各层张量。

## 属性

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `align_mode` | `bool` | `False` | `False` 为普通模式；`True` 为对齐模式（须提供三个边界向量） |
| `null_block_id` | `int` | `-1` | 物理块号 `<= null_block_id` 视为无效块并跳过 |

## 支持范围

- 支持平台：A2/A3（`DAV_2201`）与 A5（`DAV_3510`）。
- 布局与格式：全部输入要求 ND 存储且各轴步长非负、不溢出；`state`、`correction`、`normalized_key`、`decay` 与请求向量要求尾轴连续（`stride[-1] == 1`）；`conv`（逻辑 `[P, C, W]`）支持 PCW（`stride[-1] == 1`）与 PWC（`stride[1] == 1`，如物理 `[P, W, C]` 经 `page.transpose(1, 2)` 零拷贝传入），允许非连续轴非紧凑 stride；同一 TensorList 内各层的 shape 与每维 stride 必须完全一致。
- 维度约束：`1 <= D <= UINT32_MAX`，`R >= B > 0`，`P, HK, HV > 0`，`HV % HK == 0`，`1 <= C, W <= INT32_MAX`，`0 <= S <= W`，固定 `K = V = 128`。

## 已知限制

- 不支持非法步长（`conv` 既不满足 `stride[-1] == 1` 也不满足 `stride[1] == 1`，其余输入尾轴 `stride != 1`，或负步长）以及跨层 shape/stride 不一致的输入，Host tiling 会以 `561002` 及结构化错误信息拒绝。
- 跨请求的写回目标块须互不重叠并避开其他请求的源块；同一请求内仅当 `L == T` 时允许边界与最终目标同址。
- 内部 Inner ACLNN 入口不导出至公开 SDK 头文件，推荐通过 Python 公开入口 `fla_npu.ops.ascendc.kda_recoverssm_commit_compact_fused` 调用。

## 示例

```python
from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused

kda_recoverssm_commit_compact_fused(
    conv, state, correction, normalized_key, decay,
    state_indices, state_commit_lens, final_state_indices,
)
```

## 文档与测试

- [Python 与 ACLNN 接口、返回码与边界约定](docs/api.md)
- [A2/A3/A5 分核、UB 布局、同步流水与验证设计](docs/design.md)
- [ATK 用例与 CPU 标杆说明](../../../../../tests/atk/kda_recoverssm_commit_compact_fused/README.md)
- [CPU 标杆与状态快照 L1 判定脚本](../../../../../tests/atk/kda_recoverssm_commit_compact_fused/executor_kda_recoverssm_commit_compact_fused.py)
