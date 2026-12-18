# SolveTri 算子说明

`SolveTri` 是用于计算下三角矩阵求逆的自定义算子，主要应用于 Gated Delta Rule 线性注意力机制中的 chunk-wise 矩阵求逆操作。

---

## 1. 算子功能

计算 $(I + A)^{-1}$，其中 $A$ 是严格下三角矩阵（对角线为0）。

$$Y = (I + A)^{-1}$$

该算子支持四种数据布局：
- **BSND**: `[Batch, T, Head, chunkSize]`，单 chunk 内数据不连续（行步长 = H×BT）
- **BNSD**: `[Batch, Head, T, chunkSize]`，单 chunk 内数据连续（行步长 = BT，BSND 的转置）
- **TND**: `[total_T, Head, chunkSize]`，变长序列模式，单 chunk 内数据不连续
- **NTD**: `[Head, total_T, chunkSize]`，变长序列模式，单 chunk 内数据连续（TND 的转置）

`bhtd` 是 ACLNN 中 `bnsd` 的兼容别名。实际性能取决于设备和输入形状。

---

## 支持范围

| 项目 | 支持情况 |
| --- | --- |
| 设备 | Ascend A2、A3、A5 |
| 输入与输出 dtype | FP16、BF16，输出 dtype 与输入一致 |
| chunk 大小 | 16、32、64、128，由输入末维决定 |
| 定长布局 | BSND、BNSD。ACLNN 同时接受 BHTD 作为 BNSD 的别名 |
| 变长布局 | TND、NTD，须提供累计长度及 chunk 索引 |

## 属性

`layout` 默认为 `bsnd`。参数、返回码和调用示例见 [接口文档](docs/api.md)。

## 已知限制

- 每个 chunk 的输入需为严格下三角矩阵。算子不检查输入的矩阵元素。
- 定长布局要求两个变长数组均为空。变长布局允许元数据包含空序列，打包后的总 token 数必须为正。
- 尾块只保证实际行数对应的方阵结果，填充区域无数值约定。

分块公式、流水和同步见 [设计文档](docs/design.md)。精度、契约和内存检测的执行入口见 [ATK 测试](../../../../../../tests/atk/solve_tri/README.md)。
