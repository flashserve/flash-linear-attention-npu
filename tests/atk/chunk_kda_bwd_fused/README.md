# ChunkKdaBwdFused ATK：精度和边界验证

## 1. Executor 流程

当前唯一精度 executor 以 PR [#1418](https://github.com/flashserve/flash-linear-attention-npu/pull/1418/changes) 的 `executor_chunk_kda_bwd_A2.py` 为基准，不经过 `make_golden.py + kda_reference.py`，也不使用旧 A5 V2 的低精度路径。

公共入口：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

如果 ATK 的多路 GM 初始化并行预留导致 OOM，可使用下面的等价测试入口；它只关闭额外显存预留，不改变输入或精度判据：

```bash
ATK_GM_INIT_MODE=off bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

### 1.1 输入和 cache

executor 根据 JSON 中完整的 `case_spec` 生成：

```text
q/k/v/beta/raw_g/A_log/dt_bias/d_o
Aqk/Akk/w/qg/kg/v_new/h/gk
```

`gk` 和 `beta_eff` 为 FP32。启用 sigmoid 时，先按输入 dtype 保存 beta logits，再以 FP32 计算 `beta_eff`。cache 只是反向测试输入，不要求由前向 executor 或前向 kernel 生成。DUT、FP64 golden 和低精度 benchmark 使用同一份公开 BF16 cache，不额外给 golden 保留 FP64 cache。

### 1.2 高低精度角色

```python
high = bool(self.task_result.is_benchmark_task)
outputs = cpu_reference(self.prepared, self.spec, high_precision=high)
if not high:
    outputs = _cast_cpu_outputs_to_abi(outputs, self.spec)
```

高精度标杆使用 FP64 计算。低精度标杆跨 chunk 保留 FP32 dH，矩阵乘法使用 BF16 输入、FP32 累加，Vector 运算使用 FP32。
`termQ`、`termW`、`dv_local` 和 `dv_state` 保留 FP32。dH 快照以 BF16 送入 Cube，`dv_local + dv_state` 在 FP32 下相加后转为 BF16。

### 1.3 fused DUT 的必要适配

仅做以下 route 修改：

- chunk64 改为 chunk32，同步 cache shape、chunk 遍历和 metadata；
- 生成输入时将 `BF16(FP32(qg) × scale)` 存入 `qg`，DUT 和两套 CPU 标杆直接读取同一份 qgScaled；
- DUT 的 W slot 可传 `None`，CPU golden/benchmark 与 DUT 都使用无-W、经过 P 的公式；
- executor 直接读取当前 JSON 的完整 `case_spec`，不依赖旧 `PROFILES/gen` 和 standalone self-test。

W slot 在 chunk32 中不是必须传 `None`：Python wrapper 和 ACLNN host 都跳过 W 检查。已实测传 W 或 `None` 时输出逐位一致，这里置空只是让 W-free 语义更明确。

## 2. 测试覆盖

19 个 ATK 用例使用 BNSD、BF16 raw G 和 beta、q/k L2Norm 及普通 beta sigmoid。高精度参考和低精度对照使用相同的前向缓存。阈值沿用 JSON 配置。

在安装了本分支算子包、Torch 扩展和 ATK 的 Ascend 950 环境中，从仓库根目录运行以下命令。

```bash
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --long
```

- 接口测试覆盖四种布局、单 token、奇数 chunk、混合精度、缺失输入拒绝和 chunk64 回归。
- 精度测试覆盖对齐长度、双 batch、尾块、NTD/TND 变长序列及显式 chunk 索引。变长 case 的两段长度分别为 17 和 65，分别需要 1 和 3 个缓存块。
- 长序列用例使用 H=4、T=8192。
