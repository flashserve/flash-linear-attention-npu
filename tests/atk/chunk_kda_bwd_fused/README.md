# ChunkKdaBwdFused ATK：A5 V2 executor 流程与适配差异

## 1. Executor 流程

公共入口：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

当前唯一精度 executor 基于：

```text
kda-test-suite/kda_bwd_v2/标杆/executor_chunk_kda_bwd_v2.py
```

目录只保留：

```text
executor_chunk_kda_bwd_fused.py
atk_chunk_kda_bwd_fused.json
README.md
test_chunk32_fused.py
```

不再使用 `make_golden.py + kda_reference.py`，也不使用 worktool A2 的 `_finalize_reference/cpu_benchmark` 路线。`test_chunk32_fused.py` 是独立的公开 API、参数拒绝和 chunk64 回归测试，不参与 golden 生成。

### 1.1 生成公开输入和 saved caches

executor 使用 A5 V2 的 `build_inputs`，根据 JSON 中的完整 `case_spec` 生成：

```text
q/k/v/beta/raw_g/A_log/dt_bias/d_o
Aqk/Akk/w/qg/kg/v_new/h/gk
```

普通 case 的公开 cache dtype 为：

```text
Aqk/Akk/w/qg/kg/v_new/h：BF16
gk：FP32
```

这些 caches 是反向测试输入，不要求由前向 executor 或前向 kernel 生成。当前两个 case 都是 dense BNSD、chunk32、`disable_recompute=True`。

### 1.2 DUT、FP64 golden 和低精度 benchmark 共用 cache

```text
DUT ───────────────┐
FP64 golden ───────┼── 同一份 public BF16 caches
低精度 benchmark ──┘
```

CPU 高精度角色执行：

```python
cpu_reference(self.prepared, self.spec, True)
```

低精度角色执行：

```python
cpu_reference(self.prepared, self.spec, False)
```

高精度路径把同一组 BF16 caches 转成 FP64 后计算；低精度路径使用 A5 V2 的 FP32 算术和 BF16 `stage`，不再额外引入另一份高精度 cache。

A5 低精度 Dhu 的主要舍入位置为：

```python
dv0 = stage(aqk.T @ do)
ds = stage(dv0 + kg @ dh)
dh_prev = stage(
    g[-1].exp()[:, None] * dh
    + spec["scale"] * qg.T @ do
    - w.T @ ds
)
```

### 1.3 fused DUT 的输入变换

NPU 调用前只改变 fused route 所需的输入表示：

```python
result["w"] = None
result["qg"] = (
    result["qg"].float() * float(spec["scale"])
).bfloat16().contiguous()
```

即：

```text
qgScaled = BF16(FP32(qg) × scale)
W = None
chunk_size = 32
```

CPU reference 仍使用未缩放 qg 和 W 的独立数学公式，不照抄 DUT 的 W-free 实现。

CPU 输出按当前公开 ABI 发布：QKV 梯度跟随 layout，`db/dg` 使用 token-major，`dg` 跟随 `raw_g` dtype，`dA/dBias` 使用 FP32。DUT 和 CPU 输出都检查八个 slot、`dh0=None` 和有限值。

### 1.4 当前实测结果

2026-12-02 在 Ascend 950 上通过上述公共入口实测：

```text
执行成功：2/2
精度通过：0/2
```

| Case | 未通过项 |
|---|---|
| H4/T256 | dk 小值域比例 53.0；dv 小值域比例 2.9677；dA 平均相对误差比例 3.0829；dBias 平均相对误差比例 2.0117 |
| H4/T8192 | dk 小值域比例 1315.0；dv 小值域比例 2.3509；dA 平均相对误差比例 2.4412；dBias 平均相对误差比例 1.8962 |

判据为最大相对误差比例不超过 5、平均相对误差比例不超过 1.5、RMSE 比例不超过 1.5；小值域数量阈值由 ATK 的对应混合容差规则检查。

旧 A5 V2 套件的历史结果是其筛选后交付矩阵全部通过，不代表当前 fused case 通过。这里保留实际失败结果，不引用旧结果替代。

## 2. 相对原 A5 V2 executor 的 code diff

### 2.1 chunk64 改为 chunk32

cache 形状、chunk 遍历和 varlen metadata 同步修改：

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

这只改变 DUT 输入表示；CPU reference 的独立 WY 数学公式保持不变。

### 2.3 对齐当前公开 ABI

原 A5 executor 的 head-major gate 输出在发布前转换为当前接口的 token-major：

```diff
+for name in ("db", "dg"):
+    out[name] = out[name].transpose(1, 2).contiguous()
```

低精度 `dg` 按公开 dtype 发布：

```diff
 if not high_precision:
     for name in ("dq", "dk", "dv"):
         out[name] = out[name].to(torch.bfloat16)
     out["db"] = out["db"].to(x["beta"].dtype)
+    out["dg"] = out["dg"].to(x["raw_g"].dtype)
```

NPU 输入也按当前 wrapper 要求分别转换 QKV、`d_o/raw_g/beta` 和 gate cache 的物理布局。

executor 直接读取 JSON 的完整 `case_spec`，不依赖额外的 `gen_chunk_kda_bwd_fused.py`、`nodes.yaml`、自定义运行脚本或报告检查脚本。
