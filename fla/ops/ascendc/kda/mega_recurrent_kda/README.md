# MegaRecurrentKda

Ascend 950（`arch35` / `dav-3510`）融合 KDA 推理算子（PR #1541 封版交付）。从 `hidden_states` 出发，在单次算子调用内完成 QKV/Gate/Decay/Beta 输入投影、四抽头因果卷积、KDA 递推（支持变长与跨 64 行 DCP 分块）、门控 RMSNorm 归一化及输出投影。

## 模型交付规格范围（双层硬校验白名单）

Host（`aclnn` / `op_host`）与 Python 绑定层对以下几何维度及前缀契约实施双层硬拦截（超界直接报错返回，**0 次非法 AICore launch**），并完整兼容 **BF16** 与 **MXFP8** 双数据类型：

| 维度 / 契约项 | 锁定支持范围 | 说明 |
| :--- | :--- | :--- |
| `hidden_size` (`H`) | `7168` | 固定隐藏维度 |
| `num_qk_heads` / `num_v_heads` (`N`) | `{6, 12, 96}` | 对齐 TP=16 (`N=6`)、TP=8 (`N=12`)、单卡 (`N=96`) |
| `head_k_dim` / `head_v_dim` (`D`) | `128` | 固定头维度 |
| `conv_kernel_width` | `4` | 支持 `[4, 3P]`、`[3, N, 4, 128]`、`[3, 4, 128]` 三种权重布局 |
| 总 Token 数 (`T`) | `1 <= T <= 384` | 覆盖 `S=1` Decode、`S=4` MTP（典型 `32/64/128`）及长窗 DCP |
| 批次与变长前缀 (`B`, `cu_seqlens`) | `B >= 1` | TH 模式下 `0 == cu[0] <= cu[1] <= ... <= cu[B] == T`，兼容含 `L_i = 0` 空序列与 `B > T` 输入 |

## 核心架构特性（`p8_seal`）

- **全 SIMD RegBase 向量量化与 HardEvent 双槽流水**：64-AIV 纯 SIMD 寄存器化 `BF16 -> MXFP8`（`E4M3FN + E8M0`）量化，配合配对 `HardEvent` 双缓冲消除 `PIPE_ALL` 串行泡沫。
- **32-AIC 无屏障空间异构共调度**：针对 `N = 6 / 12` 小头数场景将 `MX-QKV` 与 `BF16 Gate/DecayB` 同拍空间分核共调度，消除核内模式切换与核间屏障，并精确校准 2D `(M × N)` 分核交接点。
- **变长与长窗 DCP 零误差加速**：`RunValueShards` 按序列长度加权非均匀 `ValueRows ∈ {128, 64, 32, 16}` 1 轮分片；长窗 DCP 按序列各自中点全核并行推进并流式重叠 `Out` 矩阵乘，严守逐 token 递推 0-ULP 逐位一致。
- **全谱系单调性消峰与空槽免疫**：覆盖 `N = 6 / 12 / 96`、`S = 1 / 4` 及 DCP 的全部切换边界均消除软件阈值倒挂，`L_i = 0` 空槽状态保持 100% 零污染。

## 文档与验收入口

- [接口与输入约束](docs/api.md)
- [模型接入指南（A5 MXFP8 / BF16）](docs/model_integration.md)
- [模板划分、计算与 workspace](docs/design.md)
- [CPU 标杆](../../../../../tests/reference/mega_recurrent_kda_reference.py)
- [ATK 验收](../../../../../tests/atk/mega_recurrent_kda/README.md)
