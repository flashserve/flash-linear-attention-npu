# Verify 与 Group Commit 对照用例

在压缩包解压目录执行以下命令。默认依次运行四组用例。GPU 环境需要支持 BF16 和 CUDA Graph 的 NVIDIA GPU、CUDA 版 PyTorch、NumPy，以及与随包 `recoverssm.py2` 兼容的 vLLM 和 Triton。

```bash
python verify_group_commit/run_cases.py --backend cuda --device 0
```

只测一个用例可加 `--case all-features`。默认每组预热 5 次、采样 30 次。GPU 脚本先用真实 Triton Verify 和 Group Commit 校验整条路径，再从冻结数据执行原始 `_commit_kda_state_kernel` 和 `_compact_conv_state_kernel`。CUDA 事件计时覆盖同一 CUDA Graph 中依次执行的这两个 kernel。Verify、计划生成、初态恢复、输入输出传输都在采样之外。每组的毫秒样本、P50、P95 写入 `verify_group_commit/outputs/cuda/*-timing.json`；两层完整输出写入同目录的 `.npz`。

在已安装 torch-npu 和本仓算子包的 Ascend 环境执行以下命令。脚本通过 `fla_npu.ops.ascendc.kda_recoverssm_commit_compact_fused` 执行，使用同一份输入，以 CUDA 的全量状态及卷积输出作标杆，写入 `verify_group_commit/outputs/npu/`。

```bash
python verify_group_commit/run_cases.py --backend npu --device 0 --gpu-dir verify_group_commit/outputs/cuda
```

将 GPU 生成的四个 NPZ 复制到上述 `--gpu-dir`。比较使用冻结输入 SHA256、写回状态的分段容差及卷积原始位模式。已有两端输出时，可在只安装 NumPy 的主机离线复算：

```bash
python verify_group_commit/gpu_reference.py group --gpu-dir cuda/cuda --npu-dir msprof_raw/950pr-four-cases/outputs
```

## 用例对应关系

与 `test_kda.py` 的 `test_kda_recoverssm_verify_and_group_commit` 对应。每组 2 层、2 条请求、每条 8 个候选 token、4 个 head、K=V=128，接受长度均为 `[2,8]`。卷积通道数 12，窗口宽度 10，保留历史长度 3。

| 用例 | 卷积布局 | 请求映射 | lower_bound | 源块 → 最终块 | 边界块 / 重放长度 |
| --- | --- | --- | --- | --- | --- |
| baseline | PWC | 顺序 | None | [1,2] → [1,2] | [-1,-1] / [0,0] |
| all-features | PCW | [1,3] | -5.0 | [5,6] → [1,6] | [-1,2] / [0,4] |
| request-indexed | PWC | [1,3] | -5.0 | [1,2] → [1,2] | [-1,-1] / [0,0] |
| aligned | PCW | 顺序 | None | [5,6] → [1,6] | [-1,2] / [0,4] |

## 输入格式

`inputs/manifest.json` 记录每组的文件 SHA256、布局和用例选项。四组 K/G 视图的 P 轴步长均为 8192 个元素，由算子从视图读取。两个后端都校验文件，并读回本次使用的算子输入比对字节。用例采用原 pytest 的种子 20260808、抽样顺序、数据类型和初始化公式，以 PyTorch CPU 生成一次。CUDA 上直接运行原 pytest 时，随机数流与这里的 CPU 随机数流不同。跨设备对比请复制同一份 `inputs/`。

| NPZ 字段 | Ascend C 使用方式 |
| --- | --- |
| `initial_state`、`correction` | FP32，按第一维拆成两个层张量。状态形状为 [D,P,H,V,K]，校正量形状为 [D,P,H,S,V]。 |
| `kg` | FP32，形状 [D,P,H,S,2,K]。用 `k, g = kg.unbind(-2)` 得到共享存储的归一化 key 与 log-decay 视图。 |
| `conv_state` | BF16，文件保存为 uint16 原始位模式。按位还原 BF16，保留表中物理布局，再按第一维拆层。 |
| `state_indices`、`commit_lens`、`final_state_indices`、`boundary_state_indices`、`boundary_recovery_lens` | 五个长度为 2 的 INT32 数组。缺省边界编码为块号 -1、长度 0。 |

文件还保存 Verify 原始输入、请求规划元数据和 CPU 期望值，供 GPU 脚本校验。BF16 的 q、key、v、raw_g、raw_beta、卷积和 Verify 输出均以 uint16 位模式保存。对齐用例中，未跨边界的请求在 Ascend C 输入中使用边界长度 0。GPU 上游 planner 在这种情况下可能保留到下一边界的距离，校验时按边界块是否有效归一化。

如需重新生成，运行 `python verify_group_commit/prepare_inputs.py --output-dir <目录>`，再用 `run_cases.py --input-dir <目录>` 指向同一副本。生成依赖 CPU PyTorch 和 NumPy。

## 已验证范围

四组输入通过了原测试在 CPU 上的独立递推参考断言。950DT 的 CANN 9.3.0.P257 直调 kernel 已读取这四个文件并通过精度检查，baseline 的状态最大绝对误差为 3.73e-8，其余三组为 2.98e-8。全部卷积池逐元素相等。

950PR 使用重新打包的 OPP 和对应 Stable ABI，通过 Python 公开入口 `kda_recoverssm_commit_compact_fused` 运行了上述四组用例。每组的 KDA 状态池和卷积历史池均通过 CPU 参考校验，并与更名前该设备保存的同输入直调输出逐字节一致。

以 RTX 4070 SUPER 的 CUDA 输出为标杆，按当前分段容差复验 950PR 公开入口，baseline 和 aligned 分别有 1、5 个 FP32 状态元素超差，all-features 和 request-indexed 通过。四组的 BF16 卷积池及未写状态块逐位一致。
