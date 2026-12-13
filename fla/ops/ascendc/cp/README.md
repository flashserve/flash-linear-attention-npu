# CP（Context Parallel）算子

本目录存放 Context Parallel（CP）相关的 Ascend C 算子。CP 的目标是把序列维切到多个 rank 上，并让跨 rank 的
状态与状态梯度在算子层可见、可合并。

当前包含：

| 算子 | 作用 | 状态 |
| --- | --- | --- |
| [`flash_kda_cp_fwd`](flash_kda_cp_fwd/README.md) | KDA 连续 CP 前向，核内交换仿射摘要并应用真实初态 | SHMEM 单 kernel |
| [`pre_process_bwd_kernel_merged`](pre_process_bwd_kernel_merged/README.md) | 反向状态预处理：把本 rank 边界序列的反向状态递推压缩成仿射摘要 `(E_r, P_r)` | 初版：host + kernel 六 Stage 已实现，aclnn 手写，`fla_npu.ops.ascendc` 稳定入口已接入，A2/A5 编译与精度均已打通；列 tile 展平分核待后续 |
| [`pre_process_fwd_kernel_merged`](pre_process_fwd_kernel_merged/README.md) | 正向状态预处理：把一个 token 窗口压成仿射链 `hm = [h | m]`（`h` 为 `K×V`、`m` 为 `K×K`，FP32） | 初版：host + kernel（Cube/Vector 双核流水）已实现，aclnn 与稳定入口已接入；A5 全量用例 41/41、L1 位级一致，A2/A3 编译与回归通过；GDN（`g`）与 KDA（`gk`）两条路径，DPLR（`bg`）不支持 |
| [`merge_fwd_bwd_kernel`](merge_fwd_bwd_kernel/README.md) | 把各 rank 的 `(M, He)` 摘要合并成一块状态 `h`（inplace） | 初版：host + Mix Cube/Vector、aclnn 与 `fla_npu.ops.ascendc` 稳定入口已接入；A2/A3/A5 均注册；接口与 Stage 见算子 `docs/` |

## CP 数据流中的位置

```text
每个 rank 的边界序列
   │
   ├─▶ PreProcessFwdKernelMerged（本目录）        → hm = [h | m]  (FP32)
   │                                                  │
   │                                        all-gather（框架侧，非算子）
   │                                                  ▼
   │                                        MergeFwdBwdKernel（本目录）→ 各段初始状态 h
   │                                                  │
   ├─▶ PreProcessBwdKernelMerged（本目录）        → dhm = [E_r | P_r]  (FP32)
   │                                                  │
   │                                        all-gather（框架侧，非算子）
   │                                                  ▼
   ├─▶ ChunkDeltaHBwdMerge（后续算子）           按逻辑时间逆序合并 → dht
   │                                                  │
   └─▶ 正式 chunk backward（已有算子，需消费 dht）  → dh0 / dq / dk / dv / dg
```

只实现 `pre_process_bwd_kernel_merged` 不足以完成 CP：正向还需要各 rank 的正向状态摘要与 prefix merge，
反向还需要本 rank 的正式 backward 消费非零 `dht`。本算子的接口、取值与限制见
[`pre_process_bwd_kernel_merged/README.md`](pre_process_bwd_kernel_merged/README.md)，六 Stage 划分、
分核规则、workspace 布局与同步合同见 [`pre_process_bwd_kernel_merged/docs/design.md`](pre_process_bwd_kernel_merged/docs/design.md)。

## 与 Triton 参考实现的关系

上游 fla 的 `pre_process_bwd_kernel_merged`（`fla/ops/cp/chunk_delta_h.py`）一次 launch 同时算 `E_r` 与 `P_r`。
本目录的算子沿用同一数学语义与同一份输入约定，但按 Ascend C 的 Cube/Vector 分工把一次 launch 拆成
`V0 → C1 → V2 → C3 → V4 → C5` 六个 Stage（原八 Stage 版本把 `C1/C5`、`V4/V6` 分开）。

## 新增 CP 算子时的约定

- 目录命名沿用仓库现有风格：`fla/ops/ascendc/cp/<op_name>/`，`<op_name>` 与 `op_host` 目录名、OP_TYPE
  小写形式一致。
- 小算子链由框架处理跨 rank 通信。`flash_kda_cp_fwd` 在设备 kernel 内执行 SHMEM 摘要交换。
- `dhm` 的 `[hv, K, V+K]` 逻辑布局与 `state_v_first` 无关，任何 CP 算子都不得因为状态布局而改写该布局。
- 公开文档、PR、评论中不得出现服务器、账号、绝对路径或调测环境信息。
