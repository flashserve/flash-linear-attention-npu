# A3 五个未通过模型 case 的独立分析

本记录承接 [27 例汇总](runs/model_cases_a3_correctness_full_20261119/summary.json)。所有用例
均为 BF16 Q/K/V、FP32 g/b_gate/w_gate、K=V=128、C=64、BSND 定长输入；打开 raw-g safe
激活（lower_bound=-5）、state_v_first 和 final_state 输出，关闭 norm 与中间量公开保存。

| case | B | S | HK=HV | 当前未通过的原因 |
| --- | ---: | ---: | ---: | --- |
| sow_07 | 32 | 8192 | 16 | 固定版 FLA bench 含 NaN，CT 双标杆无法判定 |
| sow_08 | 16 | 16384 | 32 | GDN2 workspace 分配 OOM，未产生 DUT 输出 |
| sow_13 | 1 | 1024 | 4 | 固定版 FLA bench 含 NaN，CT 双标杆无法判定 |
| sow_19 | 1 | 5000 | 8 | 固定版 FLA bench 含 NaN，CT 双标杆无法判定 |
| sow_20 | 21 | 195 | 32 | 固定版 FLA bench 含 NaN，CT 双标杆无法判定 |

## 四例 DUT 与 CPU golden 是否接近

直接加载留存的 DUT 与独立 CPU golden，对两个最终输出的**全部元素**重新做有界内存归约。
CPU 计算采用 FP64，文件为节约磁盘以 FP32 保存；这里不是逐 Stage trace 对比。
相对 L2 误差为 `||DUT-golden||₂ / ||golden||₂`，RMSE 为普通均方根误差；这两个指标与
CT 自己命名的误差指标不混用。没有增设新的验收阈值。

| case | attn_out 相对 L2 | attn_out RMSE | attn_out 最大绝对误差 | final_state 相对 L2 | final_state RMSE | final_state 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sow_07 | 0.2884% | 2.655e-6 | 1.659e-4 | 0.1692% | 1.772e-5 | 7.170e-4 |
| sow_13 | 0.2857% | 2.685e-6 | 7.567e-5 | 0.1669% | 1.785e-5 | 4.371e-4 |
| sow_19 | 0.2885% | 2.647e-6 | 9.395e-5 | 0.1833% | 1.952e-5 | 4.207e-4 |
| sow_20 | 0.2884% | 2.657e-6 | 9.922e-5 | 0.1733% | 1.801e-5 | 5.378e-4 |

四例 DUT 与 golden 均无 NaN/Inf。attn_out 余弦相似度最低约 0.99999584，final_state 最低约
0.99999832。作为参照，已通过 CT L1 的 sow_01/sow_25 的 attn_out 相对 L2 分别约
0.2883%/0.2886%，final_state 分别约 0.1694%/0.1678%。四例与这两个已通过用例的误差量级一致。

因此可以判断这四例的 DUT 与独立 CPU golden **数值接近，没有显示整算子计算明显偏离的证据**。
这不改变 CT 未通过的记录：仍需解决固定 FLA bench 的 NaN，才能得到有效双标杆结论。

全量指标见 [dut_vs_cpu_diagnostic.json](runs/model_cases_a3_correctness_full_20261119/dut_vs_cpu_diagnostic.json)，
参照例指标见 [dut_vs_cpu_passed_controls.json](runs/model_cases_a3_correctness_full_20261119/dut_vs_cpu_passed_controls.json)。
复算入口：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/dev/analyze_model_case_golden.py \
  tests/atk/chunk_gdn2_fwd/runs/model_cases_a3_correctness_full_20261119
```

## sow_08 为何 KDA 能运行、当前 GDN2 不能

对同一个 `(B,S,H,D)=(16,16384,32,128)`、BF16 QKV、FP32 gate、C=64、BSND 和相同
raw-g/输出开关，在空闲 A3 上分别做公开 Stable 入口的独立进程执行测试。使用有界常量输入，
只验证分配与可执行性，不作为精度用例。KDA 确实执行成功；GDN2 再次因 40.09 GiB workspace
申请失败。另以 C++ ACLNN descriptor-only 查询精确 workspace，不执行假 backing 的 descriptor。

| 分配项（GiB，2³⁰ 字节） | KDA | 当前 GDN2 |
| --- | ---: | ---: |
| 原始输入（实测） | 10.0313 | 18.0000 |
| 公开输出约占（含 attn/Aqk/Akk/final_state） | 4.0313 | 4.0313 |
| ACLNN GetWorkspaceSize（实测查询） | 18.0974 | 40.0913 |
| 输入 + 公开输出 + workspace | 32.1599 | 62.1226 |
| 实际执行 | 成功；PyTorch 峰值分配 32.1602 GiB | OOM；该设备可供进程使用总容量约 61.28 GiB |

差异由当前代码的数据准备和输出策略放大，不能简单归因为“GDN2 数学必然需要这么多显存”：

1. **两门输入本身更大。** 本例 `B*S*H*D=2³⁰` 个元素。KDA 的 FP32 beta 是每 token/head
   一个标量，约 0.03125 GiB；GDN2 的 b_gate 和 w_gate 都是 D 维 FP32，各 4 GiB。
   因而 GDN2 原始输入比 KDA 多约 7.969 GiB。这是当前门形状/dtype 的真实开销。
2. **GDN2 L2 强制整张输入转 head-major。** [HeadMajor](../../../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L42)
   在 BSND 下执行 Transpose 与 Contiguous；[调用处](../../../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L172)
   对 Q/K/V/g/b_gate/w_gate 全部执行。本例 QKV 转换结果共 6 GiB，三个 FP32 门转换结果共
   12 GiB。KDA 组合入口把原始 layout 交给 Prepare，通过设备地址公式读取，不要求这六张
   head-major 转换副本。仅把查询的 qkv layout 改成 BNSD，GDN2 workspace 就从 40.0913
   降到 34.0913 GiB，差额 6 GiB，与 QKV 三份转置结果吻合；门仍按 BSND 输入合同转换。
3. **GDN2 没按前向需求裁剪保存量。** [native 分配循环](../../../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L180)
   即使调用者没有请求保存，仍为 qg/q_hat/k_hat/q_rstd/k_rstd 建立全尺寸计算输出，
   [Prepare L0](../../../fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare/op_host/op_api/chunk_gdn2_fwd_prepare.cpp#L62)
   固定 `outputMode=2`（Save）。这些保存量的逻辑容量共 6.0625 GiB。KDA 则通过
   [KdaFwdV2OutputMode](../../../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L110)
   选择 Forward 档，[条件分配](../../../fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L187)
   不申请这些全尺寸保存量。上述张量逻辑容量不能直接相加当作峰值；最终 workspace 由 CANN
   根据生命周期与复用规划。本例两者最终 workspace 差额实测约 21.994 GiB。

两者在本例都走三算子组合，不能把差异解释为 KDA 走融合、GDN2 走组合。后续应优先在
GDN2 Prepare 直接解释原 layout，避免 L2 全张量转置，并按公开输出请求选择 Forward/Save
档、裁剪无需保存的全尺寸缓冲。保持 b/w 的向量门语义；资源优化不改变数学。
本轮只定位与采证，没有修改设备实现或宣称 OOM 已修复。

证据：[KDA 实际执行](runs/model_cases_a3_correctness_full_20261119/sow08_kda_memory.json)、
[GDN2 OOM 复现](runs/model_cases_a3_correctness_full_20261119/sow08_gdn2_memory.json)、
[四组 workspace 查询](runs/model_cases_a3_correctness_full_20261119/sow08_workspace_queries.json)。
脚本为 [公开入口分配探针](dev/probe_model08_memory.py) 和 [C++ workspace 查询探针](dev/probe_model08_workspace.cpp)。
