# FlashGdnGrad

[API 文档](docs/api.md) | [方案设计](docs/design.md)

## 功能

`FlashGdnGrad` 是面向 Atlas A2/A3（`ascend910b` / `ascend910_93`，`DAV_2201`）的 `chunk_size=32`、Head 维度切分单 kernel 大融合 Gated Delta Rule 反向算子，对应 [Issue #1471](https://github.com/flashserve/flash-linear-attention-npu/issues/1471)。

核心特点：
- **单 kernel 全流程融合**：在一个 AIC + 2×AIV MixKernel 内完成全部前向重计算（或缓存加载）、反向状态扫描与梯度合成，无外部 `Transpose` 开销。
- **ReWY + Gram-Free 反向**：基于 ReWY（arXiv:2611.01940v2）将 7 次局部 WY 矩阵乘缩减为 3 次，并通过 Gram 消除免去标量门控所需的 $KK^\top$ 矩阵乘。
- **Head 维度切分 + 2 级分段 Checkpoint**：按 `(seq, hk)` 分组并行，默认 100% 确定性（无 `dq/dk` 原子加），支持 `q/k/v` 任意非连续步长（含尾轴非连续），tiling workspace 严格控制在 `<= 200 MB`。
- **双模式支持**：同时支持全核内重计算（`disable_recompute=False`，`Akk/Aqk` 可选传入或核内重算）与缓存消费模式（`disable_recompute=True`）。

## 源码位置

- `op_host/flash_gdn_grad_def.cpp`：L0 OpDef（所有输出均为 `REQUIRED`，可选输出由 L2 表达）。
- `op_host/flash_gdn_grad_tiling_processor.h`、`flash_gdn_grad_tiling.{h,cpp}`：参数/形状/步长/workspace（`<= 200 MB`）校验与 tiling 计算。
- `op_host/op_api/flash_gdn_grad.{h,cpp}`：L0 执行发射（`l0op::FlashGdnGrad`）。
- `op_host/op_api/aclnn_flash_gdn_grad.{h,cpp}`：L2 公开 ACLNN 接口与结构化 `errmsg` 校验。
- `op_kernel/flash_gdn_grad.cpp`、`flash_gdn_grad_tiling_key.h`、`arch22/flash_gdn_grad_{struct,cube,vec}.h`：A2/A3 `chunk_size=32` 融合 kernel。
- 调用层：`torch_custom/fla_npu/csrc/src/stable_flash_gdn_grad.cpp` 与 `torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py`（公开名 `flash_gdn_grad` / `npu_flash_gdn_grad`）。
