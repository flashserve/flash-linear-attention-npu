# ChunkGdn2Fwd

公开入口为 `fla_npu.ops.ascendc.npu_chunk_gdn2_fwd`。C++ 调用先通过
[`aclnnChunkGdn2FwdGetWorkspaceSize`](op_host/op_api/aclnn_chunk_gdn2_fwd.h)
校验输入、获取 workspace 大小和 executor，再调用 `aclnnChunkGdn2Fwd`。

## 输入输出

六个必选输入均为 BSND。q、k、g、b_gate 的末维是 K，v、w_gate 的末维是 V。
主类型为 FP16、BF16 或 FP32，g 可与主类型一致或使用 FP32。K 取 1 到 256。
chunk_size 支持 32 和 64。metadata、seqused 只接受 None。

```python
import torch
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd

with torch.inference_mode():
    out, ht, h = npu_chunk_gdn2_fwd(
        q, k, v, g, b_gate, w_gate,
        chunk_size=64, use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, lower_bound=-5., safe_gate=True,
        use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True,
        state_v_first=True, output_final_state=True,
        return_intermediate_states=True,
    )
```

- 默认直接使用对数衰减 g。内部激活时令 x 为 g 加可选 dt_bias。给定下界时取
  `lower_bound * sigmoid(exp(A_log) * x)`，缺省 A_log 为零。无下界时必须提供
  A_log，计算 `-exp(A_log) * softplus(x)`。safe_gate 在内部激活时要求下界在 [-5, 0)。
- 核内双门激活分别计算 b 和 w 的 sigmoid。allow_neg_eigval 只把激活后的 b 乘 2。
  关闭激活时两个门都原样使用。scale 缺省为 K 的负二分之一次方，允许显式传 0。
- out 与 v 同形同类型。可选终态 ht 和初态使用 FP32，形状为 [N,H,K,V]。
  state_v_first 交换所有状态的末两维。h 是更新前的 chunk 入口状态，类型同 k，
  仅限推理模式并要求 disable_recompute=False。未请求的返回值为 None。
- Dense 下 N=B，h 的前两维为 [B,ceil(S/chunk_size)]。Packed 下 B=1，设备侧
  int64 cu_seqlens 从 0 开始且非递减。N 为边界数减一，空段保留初态，末项之后的
  容量不参与计算。h 的前两维为 [1,各段 chunk 数之和]。Host 核验设备边界与
  可选 CPU 镜像，会引入同步开销。

## 前向调度

[Host](op_host/chunk_gdn2_fwd_tiling.cpp) 根据类型、宽度、状态布局和门参数选择
[计算内核](op_kernel/chunk_gdn2_fwd.cpp)。A3 上 BF16 主输入、FP32 有界 raw gate 且状态为
VK 或无状态时，满足分块条件的九种宽度使用 Cube 和 Vector 协同处理 16 个 token。
其余配置使用 AIV 按 V 分片，FP32 状态驻留在 UB。两条路径都在同一个前向计算
kernel 中完成可选归一化、门激活、递推和输出。

A5 对满足分块条件的 128×128 有界门输入使用 Cube 和 Vector 协同计算。
其余场景按 V 分片。K 对齐到 16 且行步长可由 DMA 表示时，一次搬运至多 16 个
token。向量核把门激活和归一化按块计算，逐行更新 UB 内的状态，在更新时直接
累加输出投影。其他宽度走通用向量路径。16 个 token 是内核的处理粒度，
公开的入口状态仍按 chunk_size 的 32 或 64 个 token 保存。

## 前向缓存

本算子仅提供前向计算。启用梯度记录且至少一个输入需要梯度时，
`disable_recompute=True` 将每个 chunk 更新前的 FP32 状态保存在 PyTorch 上下文中，
`False`（默认）不保存这些状态。两种情况下公开返回的 `h` 均为 `None`。
该选项不改变公开 ACLNN 接口，也不改变推理模式下的缓存分配。

## 构建与验证

在仓库根目录加载 CANN 环境后构建 OPP。A5 构建时将下方的 `ascend910_93` 换为 `ascend950`。
根据[开发者指南](../../../../../docs/开发者指南.md)
安装包含当前算子和 Stable ABI 的 fla_npu 后运行测试。

```bash
bash build.sh --pkg --soc=ascend910_93 --vendor_name=fla_npu --ops=chunk_gdn2_fwd
python -m pytest -q tests/atk/chunk_gdn2_fwd/test_gdn2.py
```

[精度用例](../../../../../tests/atk/chunk_gdn2_fwd/test_gdn2.py) 使用独立的 CPU FP64
逐 token 递推，检查有效区、空段、尾块、终态和入口状态、双门激活及前向缓存开关。
