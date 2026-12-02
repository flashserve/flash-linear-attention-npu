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

## 2. 相对原 A5 V2 executor 的完整 code diff

适配只包含以下必要类别：

1. chunk64 → chunk32：同步修改 cache 形状、chunk 遍历和 varlen metadata；
2. fused DUT 输入：使用 qgScaled、`W=None`，CPU reference 的独立 WY 公式不变；
3. 当前公开 ABI：转换 NPU 物理输入布局和 CPU 输出 dtype/layout；
4. ATK 入口：直接读取 JSON 的完整 `case_spec`，去掉对旧 `PROFILES/gen` 和 standalone self-test 的依赖。

除此之外没有改写 A5 V2 的 cache 生成、FP64 golden 或低精度 Dhu 公式。以下是原 A5 文件到当前 fused 文件的**完整 unified diff**，不是节选：

```diff
--- /home/w00982176/kda-test-suite/kda_bwd_v2/标杆/executor_chunk_kda_bwd_v2.py	2026-11-25 10:20:44.878928810 +0800
+++ /home/w00982176/flash-linear-attention-npu-pr1438/tests/atk/chunk_kda_bwd_fused/executor_chunk_kda_bwd_fused.py	2026-12-02 19:24:31.849641430 +0800
@@ -1,15 +1,14 @@
+"""A5 V2 reference adapted to the chunk32 fused public route."""
+
 from __future__ import annotations

-import argparse
+import json
 import math
 import os
-import sys
-from pathlib import Path

 import torch

-sys.path.insert(0, str(Path(__file__).resolve().parent))
-from gen_chunk_kda_bwd_v2 import OP_NAME, PROFILES, validate_profiles
+OP_NAME = "chunk_kda_bwd_fused"

 torch.set_num_threads(max(1, int(os.environ.get("KDA_BWD_ATK_CPU_THREADS", "1"))))
 DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
@@ -24,7 +23,7 @@
         if length:
             result.append((0, start, start + length, chunk))
         start += length
-        chunk += (length + 63) // 64
+        chunk += (length + 31) // 32
     return result


@@ -61,18 +60,18 @@
     x["dt_bias"] = randn((spec["H"], 128), 0.15, dtype=torch.float32) if spec["with_bias"] else None
     cache_dtype = torch.float64 if exact_caches else torch.bfloat16
     calc = torch.float64 if exact_caches else torch.float32
-    nc = sum((n + 63) // 64 for n in spec["seqlens"]) if spec["mode"] == "varlen" else (spec["T"]+63)//64
+    nc = sum((n + 31) // 32 for n in spec["seqlens"]) if spec["mode"] == "varlen" else (spec["T"]+31)//32
     for name in ("w", "qg", "kg", "v_new"):
         x[name] = torch.zeros(shape, dtype=cache_dtype)
     x["gk"] = torch.zeros(shape, dtype=calc)
     for name in ("Aqk", "Akk"):
-        x[name] = torch.zeros((*shape[:-1], 64), dtype=cache_dtype)
+        x[name] = torch.zeros((*shape[:-1], 32), dtype=cache_dtype)
     x["h"] = torch.zeros((spec["B"], nc, spec["H"], 128, 128), dtype=cache_dtype)
     for b, start, end, chunk0 in sequences(spec):
         for head in range(spec["H"]):
             state = torch.zeros((128, 128), dtype=calc)
-            for chunk, a in enumerate(range(start, end, 64), chunk0):
-                z = min(a+64, end)
+            for chunk, a in enumerate(range(start, end, 32), chunk0):
+                z = min(a+32, end)
                 ix = (b, head, slice(a, z))
                 q, k, v, beta, raw = (x[name][ix].to(calc) for name in ("q", "k", "v", "beta", "raw_g"))
                 bias = 0 if x["dt_bias"] is None else x["dt_bias"][head].to(calc)
@@ -115,9 +114,9 @@
     for b, start, end, chunk0 in sequences(spec):
         for head in range(spec["H"]):
             dh = torch.zeros((128, 128), dtype=calc)
-            spans = list(enumerate(range(start, end, 64), chunk0))
+            spans = list(enumerate(range(start, end, 32), chunk0))
             for chunk, a in reversed(spans):
-                z = min(a+64, end)
+                z = min(a+32, end)
                 ix = (b, head, slice(a, z))
                 q, k, v, beta, raw, do, vn, w, qg, kg = (
                     x[name][ix].to(calc) for name in
@@ -178,6 +177,16 @@
         for name in ("dq", "dk", "dv"):
             out[name] = out[name].to(torch.bfloat16)
         out["db"] = out["db"].to(x["beta"].dtype)
+        out["dg"] = out["dg"].to(x["raw_g"].dtype)
+        out["dA"] = out["dA"].float()
+        if out["dbias"] is not None:
+            out["dbias"] = out["dbias"].float()
+    # Current public ABI: QKV gradients follow layout; gate gradients are token-major.
+    for name in ("dq", "dk", "dv"):
+        if spec["layout"] in {"BSND", "TND"}:
+            out[name] = out[name].transpose(1, 2).contiguous()
+    for name in ("db", "dg"):
+        out[name] = out[name].transpose(1, 2).contiguous()
     if spec["mode"] == "varlen":
         for name in ("dq", "dk", "dv", "db", "dg"):
             out[name] = out[name].squeeze(0)
@@ -204,8 +213,8 @@
     for b, start, end, chunk0 in sequences(spec):
         for head in range(spec["H"]):
             state = torch.zeros(128, 128, dtype=calc)
-            for chunk, a in enumerate(range(start, end, 64), chunk0):
-                z = min(a+64, end)
+            for chunk, a in enumerate(range(start, end, 32), chunk0):
+                z = min(a+32, end)
                 ix = (b, head, slice(a, z))
                 q, k, v, beta, raw = (x[n][ix].to(calc) for n in ("q", "k", "v", "beta", "raw_g"))
                 bias = 0 if x["dt_bias"] is None else x["dt_bias"][head].to(calc)
@@ -239,130 +248,104 @@
     return tuple(visible)


-def npu_inputs(x, spec, device):
+def _external_input_token(value, spec):
+    if spec["layout"] in {"BSND", "TND"}:
+        value = value.transpose(1, 2).contiguous()
+    if spec["mode"] == "varlen":
+        value = value.squeeze(0)
+    return value
+
+
+def npu_inputs(cpu_inputs, spec, device):
+    """Convert canonical CPU tensors to the current public physical layouts."""
     packed = spec["mode"] == "varlen"
+    external = {"v"}
+    if not spec["with_l2"]:
+        external.update(("q", "k"))
+    absent_recompute_caches = {"gk", "w", "qg", "kg", "v_new", "h"}
     result = {}
-    for name, value in x.items():
-        if not spec["disable_recompute"] and name in {"gk", "w", "qg", "kg", "v_new", "h"}:
+    for name, value in cpu_inputs.items():
+        if not spec["disable_recompute"] and name in absent_recompute_caches:
             result[name] = None
-        elif value is None:
+            continue
+        if value is None:
             result[name] = None
-        else:
-            if packed and name not in {"A_log", "dt_bias"}:
+            continue
+        if name in {"d_o", "raw_g", "beta"}:
+            if name == "beta" and spec["use_beta_sigmoid_in_kernel"]:
+                result["beta_eff"] = (value.squeeze(0) if packed else value).float().contiguous().to(device)
+                divisor = 2 if spec["allow_neg_eigval"] else 1
+                value = torch.logit(value.float() / divisor).to(DTYPES[spec["beta_dtype"]])
+            value = value.transpose(1, 2).contiguous()
+            if packed:
                 value = value.squeeze(0)
-            result[name] = value.contiguous().to(device)
-    cu = indices = None
+        elif name in external:
+            value = _external_input_token(value, spec)
+        elif packed and name not in {"A_log", "dt_bias"}:
+            value = value.squeeze(0)
+        result[name] = value.contiguous().to(device)
+
+    # The chunk32 fused route consumes qgScaled and does not read W.
+    if spec["disable_recompute"]:
+        result["w"] = None
+        result["qg"] = (result["qg"].float() * float(spec["scale"])).bfloat16().contiguous()
+
+    cu_seqlens = None
+    chunk_indices = None
     if packed:
-        cu, indices = [0], []
-        for seq, length in enumerate(spec["seqlens"]):
-            cu.append(cu[-1] + length)
-            for chunk in range((length+63)//64):
-                indices.extend((seq, chunk))
-        if spec["metadata"] == "auto":
-            indices = None
-    result.update(scale=spec["scale"], chunk_size=64, safe_gate=True,
-                  use_gate_in_kernel=True, lower_bound=spec["lower_bound"],
-                  disable_recompute=spec["disable_recompute"], use_exp2=True,
-                  state_v_first=False, initial_state=None, dht=None,
-                  cu_seqlens=cu, chunk_indices=indices, implementation="optimized")
+        cu_seqlens = [0]
+        explicit_indices = []
+        for sequence, length in enumerate(spec["seqlens"]):
+            cu_seqlens.append(cu_seqlens[-1] + int(length))
+            for chunk in range((int(length) + 31) // 32):
+                explicit_indices.extend((sequence, chunk))
+        if spec["metadata"] == "explicit":
+            chunk_indices = explicit_indices
+
+    result.update(
+        scale=float(spec["scale"]), chunk_size=32, safe_gate=True,
+        use_gate_in_kernel=True, lower_bound=float(spec["lower_bound"]),
+        disable_recompute=bool(spec["disable_recompute"]), use_exp2=True,
+        state_v_first=False, implementation=str(spec["implementation"]),
+        layout=str(spec["layout"]),
+        use_beta_sigmoid_in_kernel=bool(spec["use_beta_sigmoid_in_kernel"]),
+        allow_neg_eigval=bool(spec["allow_neg_eigval"]),
+        initial_state=None, dht=None, cu_seqlens=cu_seqlens,
+        chunk_indices=chunk_indices,
+    )
     return result


-def self_test():
-    """Independent token-autograd oracle, including a 64/65 chunk boundary."""
-    validate_profiles()
-    for length in (1, 7, 65):
-        spec = dict(PROFILES[0], B=1, H=1, T=length, mode="dense", with_l2=False,
-                    with_bias=True, scale=0.125, lower_bound=-0.5)
-        x = build_inputs(spec, exact_caches=True)
-        names = ("q", "k", "v", "beta", "raw_g", "A_log", "dt_bias")
-        leaves = {n: x[n].double().detach().requires_grad_() for n in names}
-        state = torch.zeros(128, 128, dtype=torch.float64)
-        loss = torch.zeros((), dtype=torch.float64)
-        for t in range(length):
-            q, k, v, beta, raw = (leaves[n][0, 0, t] for n in names[:5])
-            gate = spec["lower_bound"] * torch.sigmoid(leaves["A_log"][0].exp() * (raw + leaves["dt_bias"][0]))
-            decayed = gate.exp()[:, None] * state
-            delta = beta * (v - k @ decayed)
-            state = decayed + k[:, None] * delta[None, :]
-            loss = loss + ((q @ state) * spec["scale"] * x["d_o"][0, 0, t].double()).sum()
-        expected = torch.autograd.grad(loss, tuple(leaves.values()))
-        # Short lengths exercise the CPU algebra only, not the restricted NPU
-        # recompute interface. Production profiles remain aligned and H%8=0.
-        for saved in (True, False):
-            actual = cpu_reference(x, dict(spec, disable_recompute=saved), True)
-            for name, a, e in zip(("dq", "dk", "dv", "db", "dg", "dA", "dbias"),
-                                  (actual[0], actual[1], actual[2], actual[3], actual[4], actual[6], actual[7]), expected):
-                torch.testing.assert_close(a, e, rtol=1e-8, atol=1e-10, msg=f"T={length} saved={saved} {name}")
-    # Repack two independent dense sequences, including empty packed entries.
-    # This checks state reset, chunk-major h, head/sequence offsets, L2 and
-    # parameter-gradient reductions without assuming the same memory layout.
-    dense = dict(PROFILES[0], B=2, H=2, T=65, mode="dense", with_l2=True,
-                 with_bias=True, scale=0.125, lower_bound=-0.5)
-    xd = build_inputs(dense)
-    packed = dict(dense, B=1, T=130, mode="varlen", seqlens=[0, 65, 0, 65, 0])
-    xp = {}
-    for name, value in xd.items():
-        if value is None or name in {"A_log", "dt_bias"}:
-            xp[name] = value
-        elif name == "h":
-            xp[name] = value.flatten(0, 1).unsqueeze(0)
-        else:
-            xp[name] = torch.cat(tuple(value.unbind(0)), dim=1).unsqueeze(0)
-    for high in (False, True):
-        od, op = cpu_reference(xd, dense, high), cpu_reference(xp, packed, high)
-        for i, (d, p) in enumerate(zip(od, op)):
-            if d is None:
-                assert p is None
-                continue
-            expected = torch.cat(tuple(d.unbind(0)), dim=1) if i < 5 else d
-            torch.testing.assert_close(p, expected, rtol=0, atol=0)
-    # Exercise all four tiling classes, dtypes, optional outputs and both modes.
-    for index in (0, 16, 20, 36, 40, 49):
-        spec = PROFILES[index]
-        x = build_inputs(spec)
-        for high in (False, True):
-            visible = _finite_outputs(cpu_reference(x, spec, high))
-            assert len(visible) == (7 if spec["with_bias"] else 6)
-            if high:
-                assert all(t.dtype == torch.float64 for t in visible)
-    # Absent caches are not inputs to the recompute API. Poisoning their
-    # placeholders must not affect either CPU role (regression for ATK R1).
-    spec = PROFILES[40]
-    x = build_inputs(spec)
-    poisoned = dict(x)
-    for name in ("gk", "w", "qg", "kg", "v_new", "h"):
-        poisoned[name] = torch.full_like(x[name], float("nan"))
-    for high in (False, True):
-        clean = _finite_outputs(cpu_reference(x, spec, high))
-        dirty = _finite_outputs(cpu_reference(poisoned, spec, high))
-        for a, b in zip(clean, dirty):
-            torch.testing.assert_close(a, b, rtol=0, atol=0)
-    print("PASS: token-autograd FP64 adjoints (T=1,7,65), dense/packed equivalence, CPU dual paths and profile contracts")
+def _case_spec(input_data):
+    raw = input_data.kwargs["case_spec"]
+    if isinstance(raw, bytes):
+        raw = raw.decode("utf-8")
+    spec = json.loads(raw) if isinstance(raw, str) else dict(raw)
+    if int(spec.get("chunk_size", 0)) != 32:
+        raise ValueError("the fused executor requires chunk_size=32")
+    return spec


 try:
     from atk.tasks.api_execute import register
     from atk.tasks.api_execute.base_api import BaseApi
 except ModuleNotFoundError as exc:
-    # Permit standalone CPU checks when only the local atk/ directory exists.
     if exc.name not in {"atk", "atk.tasks"}:
         raise
 else:
-    @register("executor_chunk_kda_bwd_v2")
+    @register("executor_chunk_kda_bwd_fused")
     class FunctionApi(BaseApi):
         def __init__(self, task_result):
             super().__init__(task_result)
             self.high_precision = self.device == "cpu" and bool(task_result.is_benchmark_task)
             self.prepared_id = None
             self.prepared = None
+            self.spec = None

         def init_by_input_data(self, input_data):
             case_id = int(input_data.kwargs["case_id"])
-            if not 0 <= case_id < len(PROFILES):
-                raise ValueError(f"invalid case_id {case_id}")
-            spec = PROFILES[case_id]
-            self.prepared = None  # Release previous case before allocating next.
+            spec = _case_spec(input_data)
+            self.prepared = None
             self.prepared_id = None
             cpu = build_inputs(spec)
             if self.device == "npu":
@@ -374,6 +357,7 @@
                 self.prepared = cpu
             else:
                 raise RuntimeError("Use the NPU DUT and CPU benchmark backends")
+            self.spec = spec
             self.prepared_id = case_id

         def __call__(self, input_data, with_output=False):
@@ -381,18 +365,8 @@
             if self.prepared_id != case_id:
                 self.init_by_input_data(input_data)
             if self.device == "npu":
-                from fla_npu.ops.ascendc import npu_chunk_kda_bwd
-                outputs = npu_chunk_kda_bwd(**self.prepared)
+                from fla_npu.ops.ascendc import chunk_kda_bwd
+                outputs = chunk_kda_bwd(**self.prepared)
             else:
-                outputs = cpu_reference(self.prepared, PROFILES[case_id], self.high_precision)
+                outputs = cpu_reference(self.prepared, self.spec, self.high_precision)
             return _finite_outputs(outputs)
-
-
-if __name__ == "__main__":
-    parser = argparse.ArgumentParser(description=__doc__)
-    parser.add_argument("--self-test", action="store_true")
-    args = parser.parse_args()
-    if args.self_test:
-        self_test()
-    else:
-        parser.print_help()
```
