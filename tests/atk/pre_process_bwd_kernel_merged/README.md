# pre_process_bwd_kernel_merged 测试

## 目录结构（`tests/atk` 规范）

| 文件 / 目录 | 说明 |
| --- | --- |
| `gen_pre_process_bwd_kernel_merged.py` 内联用例表 | 用例设计来源：14 条正向（K = V = 128、chunk_size = 64）+ 13 条反向拦截，由生成器展开成三份 `atk_*.json` |
| `pre_process_bwd_kernel_merged.yaml` | ATK 用例 schema（`atk case -f` 用；标准 `mixed_tolerance_bm`） |
| `gen_pre_process_bwd_kernel_merged.py` | 由 `gen_<op>.py` 内联用例表 展开出精度 / 性能 / 内存三份 ATK 用例矩阵；同时注册 `-scope=gen_cases` 用的 generator |
| `executor_pre_process_bwd_kernel_merged.py` | ATK executor：按 `case_spec` 确定性构造输入，NPU 走 `fla_npu.ops.ascendc`，CPU 走 `scripts/reference.py` 标杆 |
| `atk_pre_process_bwd_kernel_merged.json` | 精度矩阵（14 条，`standard.acc` 用 ATK 原生 `output_dtype_overrides` 按模型 dtype 判 `dhm`） |
| `atk_pre_process_bwd_kernel_merged_perf.json` | 性能精简矩阵（4 条：dense / varlen / 32 chunk 长链 / Hv=96 多 head 分核） |
| `atk_pre_process_bwd_kernel_merged_mss.json` | 内存检测与确定性矩阵（7 条，含 varlen 和两种模型 dtype 下的 FP32 逐 K 门控） |
| `scripts/reference.py` | CPU 全精度参考：`preprocess_reference` 给出 `dhm = [E_r \| P_r]`；`dh_scan_direct` 用非零 `dht` 反扫得到真实 `dh0`；`check_affine` 校验 `dh0 == P_r @ dht + E_r` |
| `scripts/bench_cp_chunk_delta_h_v052.py` | GPU（H20）基线：fla-core 0.5.2 的 CP 三个 kernel device 耗时（60 个测量点），口径见下文「GPU（H20）基线脚本」 |
| `scripts/bench_cp_chunk_delta_h.py` | GPU（H20）基线：main/更新版本（含 zigzag 布局，120 个测量点） |
| `atk_pre_process_bwd_kernel_merged.json` 的 13 条反向用例 | 由 `gen_<op>.py` 生成、带 `expected_return_code`，走 `atk ... --task run` 核对返回码、EZ 编号和参数名 |

## ATK 一键执行（规范入口）

```bash
FLA_NPU_ENV=<custom opp>/bin/set_env.bash \
ATK_OUTPUT_ROOT=<output root> \
bash tests/atk/run_test_cpu.sh \
  -op=pre_process_bwd_kernel_merged -npu_device_id=0 -soc=ascend950 -scope=accuracy
```

`-scope` 可取 `all` / `accuracy` / `performance` / `determinism` / `mssanitizer` / `gen_cases`。
本算子目录的 `atk_*.json` 与生成器都取自 `gen_<op>.py` 内联用例表，改用例只需改 `gen_<op>.py` 内联用例表 后重跑
`python tests/atk/pre_process_bwd_kernel_merged/gen_pre_process_bwd_kernel_merged.py --summary`。

### A3 验证

在 Ascend 910_93 上使用 CANN 9.3.0.P009、PyTorch 2.10.0、torch_npu 2.10.0 和 ATK 26.9.8。
通过 wheel 的 `fla_npu.ops.ascendc.pre_process_bwd_kernel_merged` 调用，CPU 标杆保持不变。

| 项目 | 结果 | 覆盖内容 |
| --- | --- | --- |
| 精度 | 14/14 | 保留原 12 项，增加 BF16 和 FP16 主输入各一项。新增两项直接生成 FP32 `gk`，使用原 `mixed_tolerance_bm` 标准 |
| 异常 | 13/13 | `neg_08` 验证 BF16 主输入配 FP16 `gk` 时触发 EZ0021。每项均核对状态码、EZ 编号和触发参数 |
| 确定性 | 7/7 | `accuracy_dc` 每项重复 10 次 |
| 内存检测 | 7/7 | `mssanitizer --tool=memcheck` |
| 设备性能采集 | 4/4 | `performance_device` 完成 4 项采集，仅统计执行情况 |

### A5 和 A2 历史精度结果（原 12 项）

| 平台 | 命令 | 结果 |
| --- | --- | --- |
| A5 / `ascend950` | `atk node --backend npu --devices <id> -o <out> node --backend cpu task -c ./atk_pre_process_bwd_kernel_merged.json --task accuracy -p ./executor_pre_process_bwd_kernel_merged.py -s 0 -e 12 -to 2000` | **12/12 通过**，`Total Task: 12, success 12, failed 0`，`acc_pass_result: Pass` |
| A2 / `ascend910b` | 同上（该机自带 ATK 版本低于 runner 要求，改用本机已有 ATK 26.9.8 运行） | **12/12 通过**，`Total Task: 12, success 12, failed 0`，`acc_pass_result: Pass` |
| A5 / `ascend950` | `... -scope=performance`（3 条：dense / varlen / 32 chunk） | **3/3 执行成功**，device 中位耗时 270.7 / 274.1 / 1066.7 µs（见下） |

历史结果仅对应当时的 12 项精度矩阵。当前 wheel 使用 Stable ABI 入口。

`-scope=accuracy` 会走 `--bm_device cpu`，CPU 标杆的比较任务经 ATK 的 broker 队列派发；该 broker 默认占用
本机 `127.0.0.1:9090`。若 9090 已被其它服务占用（本机即是），runner 会在 compare 阶段报
`Unrecoverable error: JSONDecodeError('Expecting value: line 1 column 1 (char 0)')` 并卡住；runner 没有暴露端口参数。
可以指定同一个空闲端口并以单进程运行当前 14 项精度用例。

```bash
atk node --name npu_dut --backend npu --devices <device_id> -p <free_port> --output_path <out> \
  node --name cpu_golden --backend cpu -p <free_port> --output_path <out> \
  task -c ./atk_pre_process_bwd_kernel_merged.json --task accuracy --bm_device cpu \
  -p ./executor_pre_process_bwd_kernel_merged.py -s 0 -e 14 -sp -to 2000
```

判据是 ATK 原生 `mixed_tolerance_bm`；`dhm` 虽是 FP32，但链上状态按设计用模型 dtype 传递，
所以用例的 `standard.acc` 用 ATK 原生的 `output_dtype_overrides` 声明按 `bf16`/`fp16` 判，
不在 executor 里自定义指标。

### ATK 性能结果（已执行，A5 / A2）

```bash
atk node --name npu_dut --backend npu --devices <device_id> --output_path <out> \
  task -c ./atk_pre_process_bwd_kernel_merged_perf.json --task performance_device \
  -p ./executor_pre_process_bwd_kernel_merged.py --save_data profile -sp -to 2000
```

| 用例 | shape | A5 device 耗时 | A2 device 耗时 | A2/A5 |
| --- | --- | --- | --- | --- |
| `pos_01_none_gate_dense` | `B=1, Hk=Hv=4, T=512, K=V=128`（8 chunk） | 77.1 µs（σ 0.35） | 132.5 µs（σ 0.50） | 1.72× |
| `pos_05_gk_varlen_first_segment` | 同 shape，本 launch 只算 `[0,300)`（5 chunk） | 55.4 µs（σ 0.37） | 92.8 µs（σ 0.37） | 1.67× |
| `pos_13_long_nt_chain_accumulation` | 同 shape，`T=2048`（32 chunk） | 283.2 µs（σ 0.39） | 481.0 µs（σ 1.50） | 1.70× |
| `pos_15_head_contiguous_partition` | `B=1, Hk=Hv=96, T=256, K=V=128`（4 chunk，Hv > 核数 ⇒ 每核串多个 head） | 135.1 µs（σ 0.53） | 360.8 µs（σ 1.00） | **2.67×** |

两次都是 `Total Task: 4, success 4, failed 0`。数值口径是 ATK `performance_device` 的 device 耗时
（xlsx `npu_*_Device性能（us）`），不是 Python wall time。dense/32-chunk 两档单 chunk ≈ 9~10 µs
（随 chunk 数近似线性），A2/A5 ≈ 1.7×；**`Hv=96` 档 A2/A5 拉到 2.67×**，是 arch22 上"每核串多个 head
时逐 head 同步开销"的直接体现，也是 A2 侧后续要压的点（见 `docs/design.md` §31.2 的 `kda`（Hv=64）档）。
（此前记录过的 270.7 / 274.1 / 1066.7 µs 是更早的实现版本，且当时 `cu_seqlens` 没送到 executor、
varlen 那一条实际按 dense 跑的，已作废。）
`-scope=determinism` / `-scope=mssanitizer` 使用同一份 `atk_<op>_mss.json`。

### ATK 反向拦截结果（已执行，`--task run`）

命令（NPU 单节点，不带 CPU 标杆节点）：

```bash
atk node --backend npu --devices <device_id> task \
  -c ./atk_pre_process_bwd_kernel_merged.json --task run \
  -p ./executor_pre_process_bwd_kernel_merged.py -s 14 -e 27 -sp
```

本组非法输入触发 tiling 校验失败。[ACLNN 接口](../../../fla/ops/ascendc/cp/pre_process_bwd_kernel_merged/op_host/op_api/aclnn_pre_process_bwd_kernel_merged.cpp)
在 L0 未返回输出时上报 `ACLNN_ERR_INNER_NULLPTR`（561103）。executor 同时检查具体错误编号及参数名，
确保每个用例命中预期约束。未报错、返回码错误或根因不符均视为失败。

接入时踩到的两个 ATK 行为（记下来避免误判）：

- `BaseBackend.before_call` 会**丢掉所有 `dtype=non_param` 的输入**，`case_spec` 正是这一类；executor
  实际读到的是同一份元数据的**标量副本**。因此 `cu_seqlens` 按逗号分隔的 string 下发——用 `case_spec`
  或张量通道传都到不了 executor，会让 varlen 用例静默退化成 dense（dense 与 dense 互相比较仍会"通过"）。
- `compare_error_msg` 在字符串包含匹配未命中后会把 `expected_error_msg` 当**正则**编译；编译失败时会
  `raise` 一个非异常对象，报 `TypeError: exceptions must derive from BaseException`，掩盖真实比对结论。
  生成器因此保证下发的 `expected_error_msg` 本身是合法正则。

## GPU（H20）基线脚本

算子「×H20」对比的分母来自上游 [`fla/ops/cp/chunk_delta_h.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/cp/chunk_delta_h.py)
里的三个 kernel，脚本放在本目录 `scripts/` 下（**需要 NVIDIA GPU** + `torch`/`triton` + 对应版本的
`flash-linear-attention`）：

| 脚本 | 适用版本 | 场景矩阵 |
| --- | --- | --- |
| `scripts/bench_cp_chunk_delta_h_v052.py` | fla-core **0.5.2**（按该版本的真实签名逐字对齐） | cp ∈ {2,4,8,16,64} × contiguous × 4 个模型档 × 3 kernel = **60 个测量点** |
| `scripts/bench_cp_chunk_delta_h.py` | main / 更新版本（含 `AFFINE_CHAIN_PRECISION`、zigzag CP 布局） | 再加 zigzag = **120 个测量点** |

被测的三个 kernel：`pre_process_fwd_kernel_merged`（每 rank 本地前向摘要）、
`pre_process_bwd_kernel_merged`（本算子对应的反向摘要）、`merge_fwd_bwd_kernel`（rank 间仿射链合并）。

```bash
cd tests/atk/pre_process_bwd_kernel_merged
# 先空跑看场景矩阵（不需要 GPU）
python scripts/bench_cp_chunk_delta_h_v052.py --dry-run
# fla-core 0.5.2 全量：60 个测量点，每点 warmup 5 次 + 计时 20 次
python scripts/bench_cp_chunk_delta_h_v052.py --cp-sizes 2 4 8 16 64 --iters 20 --warmup 5 --save-dir ./out
# main / 更新版本：120 个测量点
python scripts/bench_cp_chunk_delta_h.py --cp-sizes 2 4 8 16 64 --iters 20 --warmup 5 --save-dir ./out
```

口径（脚本 docstring 是同一份）：

- **device 侧耗时**用 `torch.cuda.Event` 打在 kernel launch 前后（同一 stream），warmup 后循环
  `--iters` 次（默认 20），输出 mean / median / min / max，结果落 `--save-dir` 下的 CSV + JSON。
- 默认只占 1 张卡，仿真每个 rank 的本地负载（cp ∈ {2,4,8,16,64} 都能测）；`--dist` 才走上游真实的
  分布式路径（需要 `cp_size` 张卡，含 all-gather + merge）。
- `pre_process_*` 报的是**每 rank**本地耗时（rank 间并行 ⇒ 端到端里这一步 ≈ 该值）；
  `merge_fwd_bwd_kernel` 取**最坏 rank**（fwd 链与 bwd 链各合并 `cp-1` 个），一次计时含两次 launch。
- 脚本按"已安装版本的真实签名"过滤实参，启动时打印签名并提示"本版本不支持的参数已自动忽略"，
  版本差异不会退化成看不懂的 `KeyError`（0.5.2 上被过滤的如 `AFFINE_CHAIN_PRECISION`）。

A5/A2 的「×H20」比值用的 H20 分母就是这两个脚本产出的；逐档对照见算子
[`docs/design.md`](../../../fla/ops/ascendc/cp/pre_process_bwd_kernel_merged/docs/design.md)
§11.7 / §28 / §31.2 / §35。

> 这两个脚本是 GPU 侧基线工具：**本仓 NPU 侧 CI 不执行**，ATK 的 `-scope=*` 流程也不会调用它们，
> 放在 `scripts/` 只为让「×H20」的口径可复现。

## 本地自检（无需 NPU）

```bash
python tests/atk/pre_process_bwd_kernel_merged/scripts/reference.py
```

该自检对无门控 / `USE_G` / `USE_GK` 三种模式分别构造随机输入，用**非零** `dht` 验证仿射恒等式。
只测 `dht = 0` 无法验证 `P_r`，因此自检固定使用非零 `dht`。

## 稳定入口（`fla_npu.ops.ascendc`）验证

`from fla_npu.ops.ascendc import pre_process_bwd_kernel_merged`（等价 `npu_pre_process_bwd_kernel_merged`）默认走 Stable-ABI 适配层（`csrc/src/stable_pre_process_bwd_kernel_merged.cpp` + `torch.ops.fla_npu_stable`），`libfla_npu_stable.so` 不可用时回退 ctypes 参考实现；两条通路与上文 ATK 用例共用同一份输入与 CPU 标杆。已执行用例与结论（A5 / ascend950）：

| 用例 | E rel_norm | P rel_norm | 结论 |
| --- | --- | --- | --- |
| `pos_01_none_gate_dense`（无门控） | 5.562e-03 | 7.098e-03 | PASS |
| `pos_03_g_fp32_dense`（`g` 为 FP32） | 5.076e-03 | 5.466e-03 | PASS |
| `pos_04_gk_bf16_dense`（逐 K gate） | 6.280e-03 | 5.498e-03 | PASS |
| `pos_05_gk_varlen_first_segment`（gk + varlen） | 3.787e-03 | 4.515e-03 | PASS |
| `pos_14_fp16_inputs`（fp16） | 6.506e-04 | 6.721e-04 | PASS |
| `pos_15_head_contiguous_partition`（96 head 多 task） | 4.321e-03 | 4.356e-03 | PASS |

数值与 aclnn 直调口径逐项一致（同一份源码）。A2 / ascend910b 同口径复核也是 **6/6 PASS**
（`pos_01` 5.521e-03 / 7.169e-03、`pos_03` 5.068e-03 / 5.442e-03、`pos_04` 6.301e-03 / 6.572e-03、
`pos_05` 3.724e-03 / 4.519e-03、`pos_14` 7.124e-04 / 7.043e-04、`pos_15` 4.321e-03 / 4.357e-03）。

环境要点（复现该入口时容易踩）：稳定入口要求 custom OPP 指向**本算子 run 包的安装目录**
（`<install>/vendors/<vendor>`，同时把 `FLA_NPU_ENV` 指向该目录的 `set_env.bash`）。把 OPP
**复制**到别处再用会在 A2 上解析不到 tiling compile-info（`InitTilingParseCtx failed ...
compile info not contain [_pattern]`），从而在 `GetWorkspaceSize` 报 `aclnnStatus=161002`；
指回原安装目录即恢复正常。

## 精度判据

- `dhm` 为 FP32，但**链上状态按设计用模型 dtype 传递**（`Pc`/`PBf`/`dHBf` 为 bf16 或 fp16），因此绝对误差随
  序列长度放大（例如 32 chunk 用例 `max_abs` 可达 5.7e28）。判据采用**相对参考幅值**：
  `rel_norm = max_abs / max|参考|`，阈值 2%。
- 同时打印逐元素 `within2%`（相对误差小于 2% 的元素占比）作为辅助观察项；`max_rel` 会被参考中的极小值
  放大，不作为判据。
- 不允许通过收窄输入 range、跳过失败用例或放宽阈值来制造通过结论。
