# ChunkGdn2Bwd

在 Ascend A3 和 Ascend 950 上通过 `fla_npu.ops.ascendc.npu_chunk_gdn2_bwd` 计算 GDN2 的向量–雅可比积。输入为原始 token 张量、输出梯度和前向训练缓存。调用方可在 autograd 的 backward 中传入注意力输出与终态的梯度。

```python
dq, dk, dv, db, dw, dg, dh0, dA_log, ddt_bias = npu_chunk_gdn2_bwd(
    q, k, v, g, b_gate, w_gate, d_o, Akk, Aqk,
    scale=None, initial_state=h0, dht=dht,
    cu_seqlens=cu, cu_seqlens_cpu=cu_cpu, state_v_first=False,
    use_gate_in_kernel=False, safe_gate=False, lower_bound=None,
    A_log=None, dt_bias=None, use_qk_l2norm_in_kernel=False,
    q_hat=None, k_hat=None, q_rstd=None, k_rstd=None, epsilon=1e-6,
    disable_recompute=False, w_wy=None, v_new=None, h=None, chunk_size=32,
)
```

| 输入 | 布局与约束 |
| --- | --- |
| q、k、v、d_o | Dense 为 [B,T,H,K] 或 [B,T,H,V]。Q/K/V 使用同一 FP16、BF16 或 FP32 dtype。d_o 与 v 同形同类型，可为 None，此时仅传播终态梯度。 |
| g、b_gate、w_gate | Token-major。g 与 b_gate 按 K 通道，w_gate 按 V 通道。分别接受 FP16、BF16、FP32。返回的六个主梯度各自匹配原输入的形状与 dtype。 |
| scale | 逻辑 K 范围为 1 至 256。默认 scale 为逻辑 K 的负二分之一次幂，显式 0 为有效值。宽 V 按相互独立的状态列分块。 |
| cu_seqlens | Packed 可传 [T,H,D] 或 B=1 的 [1,T,H,D]，其中 D 为 K 或 V。偏移从 0 开始，单调不降，末项为有效 token 数。重复边界保留空序列。有效区外的梯度为零。 |
| cu_seqlens_cpu | 存在时传入与 cu_seqlens 对应的 CPU int64 一维镜像。调用者负责保持设备边界与镜像一致，反向从镜像读取长度。 |
| initial_state、dht | 可选 FP32 [N,H,K,V]。Dense 的 N=B，packed 的 N 为序列数。`state_v_first=True` 使用 [N,H,V,K]。空序列有初态时 dh0=dht，缺省 dht 的贡献为零。 |
| Akk、Aqk | 前向输出的逆三角矩阵和因果注意力矩阵，顺序为 Akk、Aqk。Dense 为 [B,H,T,C]，packed 可省略 B=1。两种重算配置都使用它们。 |
| w_wy、v_new、h | `disable_recompute=True` 时三项同时传入，分别为前向的 w、v_new 和 chunk 更新前状态。前两项为 head-major。h 的 dense 形状为 [B,ceil(T/C),H,K,V]，packed 的 chunk 轴按各序列独立上取整后拼接。VK 布局交换 h 的最后两轴。 |
| q_hat、k_hat、q_rstd、k_rstd | 启用 Q/K L2 归一化后可传入整套 head-major 的前向缓存，rstd 无通道轴。缺省时使用原始 q/k 和 forward epsilon（默认 1e-6）重建归一化值。反向将梯度传回原始 q/k。 |
| chunk_size | 最后一个可选关键字参数，整数，默认 32，也可显式传 64。C 表示该参数的值，必须与前向生成缓存时的分块大小一致。 |

每个长度为 L 的序列独立划分为 `ceil(L/C)` 个块。空序列不消耗缓存块。Akk、Aqk 的末维必须等于 C，保存模式的 h 必须包含对应数量的块。前向按 64 生成的缓存（包括 #1540 的缓存）应显式传入 `chunk_size=64`。不能通过裁剪矩阵末维来转换已有缓存。

底层 `aclnnChunkGdn2BwdGetWorkspaceSize` 在 lowerBound 后、输出参数前接收 int64_t chunkSize。Python 入口提供默认值，直接调用 ACLNN 时需显式传值。升级时需同时更新 wheel 和 OPP。

通用路径的 Akk、Aqk 使用 FP32 的 [总块数 × H, C, C] 紧凑布局。A3 的 BF16 专用路径保留前向缓存的排列，Akk、Aqk 为 [B × H, T, 64]，保存模式的 w_wy、v_new 为 [B, H, T, 128]，h 为 [B × ceil(T/64), H, 128, 128]。这两套布局由 Python 入口按设备、类型和配置选择。公开接口的输入形状和默认 `chunk_size=32` 保持不变。

预激活路径使用自然对数衰减 g。内部激活路径令 x=g+dt_bias，未提供 bias 时取 x=g。普通门为 `-exp(A_log) * softplus(x)`，要求 FP32 A_log[H]。有界门为 `lower_bound * sigmoid(exp(A_log) * x)`，缺省 A_log 时缩放系数为 1。`safe_gate=True` 且内部激活时要求显式 lower_bound 位于 [-5,0)。dt_bias 为可选 FP32 [H*K]。dh0、dA_log 和 ddt_bias 仅在对应输入存在时返回张量。

[实现设计](design.md) · [用例与执行方法](../../../../../../tests/atk/chunk_gdn2_bwd/README.md)
