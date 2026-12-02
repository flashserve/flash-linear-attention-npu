# ChunkKdaBwdFused ATK：执行流程与 worktool 差异

## 1. Executor 流程

公共入口：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

目录中只有一套精度 executor：

```text
executor_chunk_kda_bwd_fused.py
atk_chunk_kda_bwd_fused.json
```

`test_chunk32_fused.py` 是独立的公开 API、参数拒绝和 chunk64 回归测试，不参与 golden 生成。

### 1.1 生成公开输入和 saved caches

executor 继承 worktool A2 的 `build_inputs`，根据 JSON 中完整的 `case_spec` 生成：

```text
q/k/v/beta/raw_g/A_log/dt_bias/d_o
Aqk/Akk/w/qg/kg/v_new/h/gk
```

普通 case 的公开 cache dtype 为：

```text
Aqk/Akk/w/qg/kg/v_new/h：BF16
gk：FP32
```

这些 caches 只是反向测试输入；只要数值合理，不要求由前向 executor 或前向 kernel 生成。当前两个 case 都是 dense BNSD、chunk32、`disable_recompute=True`。

### 1.2 DUT、FP64 golden 和低精度 benchmark 共用 cache

这是 executor 最重要的输入契约：

```text
DUT ───────────────┐
FP64 golden ───────┼── 同一份 public BF16 caches
低精度 benchmark ──┘
```

CPU 高精度角色直接执行：

```python
outputs = cpu_reference(self.prepared, self.spec, high_precision=True)
```

它把同一组 BF16 caches 转成 FP64 后做数学反向。CPU 低精度角色执行：

```python
outputs = cpu_reference(self.prepared, self.spec, high_precision=False)
```

该路径进入 `cpu_benchmark`，使用 FP32 算术，并模拟公开的 BF16 stage handoff；不是用另一份高精度 cache 计算。

不再保留旧的 `make_golden.py + kda_reference.py` 路线。旧路线让 FP64 golden 使用未量化 cache，而 benchmark/DUT 使用量化 cache，使 benchmark 从反向入口就包含输入量化差，不能干净地衡量反向实现自身的误差。

### 1.3 fused DUT 的输入变换

NPU 调用前只改变 fused route 所需的输入表示：

```python
result["w"] = None
result["qg"] = (
    result["qg"].float() * float(spec["scale"])
).bfloat16().contiguous()
```

也就是：

```text
qgScaled = BF16(FP32(qg) × scale)
W = None
chunk_size = 32
```

CPU reference 仍保留未缩放 qg 和 W 的独立数学公式，用它检查 DUT 的 qgScaled/W-free 实现，而不是把 DUT 公式原样照抄成 golden。

DUT 和 CPU 输出都经过八个 slot、`dh0=None`、有限值和公开 ABI dtype/layout 检查。

### 1.4 当前实测结果

2026-12-02 在 Ascend 950 上通过上述公共入口实测：

```text
执行成功：2/2
精度通过：0/2
```

| Case | 未通过项 |
|---|---|
| H4/T256 | dk 小值域比例 53.0；dv 小值域比例 2.9677；dA 最大/平均相对误差比例 20.5107/9.0552；dBias 平均相对误差比例 1.6599 |
| H4/T8192 | dk 小值域比例 1315.0；dv 小值域比例 2.3367；dA 平均相对误差比例 1.7987 |

判据为最大相对误差比例不超过 5、平均相对误差比例不超过 1.5、RMSE 比例不超过 1.5；小值域数量阈值由 ATK 的对应混合容差规则检查。当前结果应如实报告为精度未通过，不能引用旧 executor 的 Pass 代替。

## 2. 与 worktool A2 的 code diff

### 2.1 chunk64 改为 chunk32

cache 形状、chunk 遍历、varlen metadata 和 Dhu benchmark 同步修改，不能只改 DUT 参数：

```diff
-chunk_count = (int(spec["T"]) + 63) // 64
+chunk_count = (int(spec["T"]) + 31) // 32

-x["Aqk"] = torch.zeros((*shape[:-1], 64), ...)
-x["Akk"] = torch.zeros((*shape[:-1], 64), ...)
+x["Aqk"] = torch.zeros((*shape[:-1], 32), ...)
+x["Akk"] = torch.zeros((*shape[:-1], 32), ...)

-for chunk, start in enumerate(range(token_begin, token_end, 64), chunk_begin):
+for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):

-result.update(chunk_size=64, ...)
+result.update(chunk_size=32, ...)
```

### 2.2 DUT 使用 qgScaled 且不读取 W

```diff
 if spec["disable_recompute"]:
+    result["w"] = None
+    result["qg"] = (
+        result["qg"].float() * float(spec["scale"])
+    ).bfloat16().contiguous()
```

低精度 Dhu benchmark 对 qgScaled 的舍入位置也显式建模：

```diff
-termq = bf(x["qg"][ix].float().T @ do)
+qg_scaled = bf(x["qg"][ix].float() * spec["scale"])
+termq = bf(qg_scaled.T @ do)
```

`scale` 已在 qgScaled 中，因此 `termq` 后不能再次乘 scale。

### 2.3 保留 worktool 的双精度角色

```python
high = bool(self.task_result.is_benchmark_task)
outputs = cpu_reference(self.prepared, self.spec, high_precision=high)
if not high:
    outputs = _cast_cpu_outputs_to_abi(outputs, self.spec)
```

高精度 golden 和低精度 benchmark 的公式、BF16 stage、Finalize 和输出舍入继承 worktool A2；本 executor 不引入另一套 NumPy golden。

executor 直接读取 JSON 的完整 `case_spec`，不依赖额外的 `gen_chunk_kda_bwd_fused.py`、`nodes.yaml`、自定义运行脚本或报告检查脚本。
