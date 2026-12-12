# GDN2 反向实现

算子复用前向的 Akk、Aqk，按序列划分 chunk，每个 head 具有独立的状态链。b 对 K 通道执行擦除，w 对 V 通道执行写入。每条链从 dht 反向传递状态梯度。CPU 标杆使用逐 token 的 FP64 状态递推和 PyTorch autograd，独立于设备上的分块求导。

| 层级 | 职责 |
| --- | --- |
| Python Stable 入口 | 校验逻辑参数，裁出 packed 有效区，将前向的 head-major 缓存转换为按序列、head、chunk 排列的分块矩阵，处理两种状态布局，恢复梯度 dtype 和容量。宽 V 的各列块独立求导，共享输入的梯度在 FP32 中归约。 |
| Stable ABI 与 ACLNN | 为输出分配 ND 张量。ACLNN 根据主机长度计算每条序列的起点、长度、首个 work 编号和 chunk 数。可选参数缺省时保留底层 launch 所需的位置。 |
| Host tiling | 根据逻辑 K/V 选 64、128、256 通道的模板，分配状态与两组计算 workspace，检查长度和乘法溢出。A3 的注册算子使用 TilingKey 0 和 SEQ 调度。 |
| Ascend C | Cube 使用 CATLASS 进行 FP32 矩阵乘法，Vector 处理门、状态、局部因果归约与归一化反向。加载尾列时对齐区域显式补零。主输入梯度按逻辑宽度写回。 |

重算模式在核内重建 WY、残差和 chunk 初态。保存模式从训练缓存直接加载这三项。两种模式共享反向状态传播、六个主梯度以及 raw gate 的参数归约。独立的直调测试程序同时支持 PHASE 与 SEQ，以相同输入检查调度结果。

[数学推导与早期 128 通道资源设计](../../../../../../experimental/gdn2_bwd_prototype/operators/chunk_gdn2_bwd/docs/design.md) · [公开接口](api.md)
