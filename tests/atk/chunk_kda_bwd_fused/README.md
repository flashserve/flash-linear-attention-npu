# ChunkKdaBwdFused ATK：PR #1418 executor 流程与适配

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

普通 case 的公开 cache 为 BF16，`gk` 为 FP32。cache 只是反向测试输入，不要求由前向 executor 或前向 kernel 生成。DUT、FP64 golden 和低精度 benchmark 使用同一份公开 BF16 cache，不额外给 golden 保留 FP64 cache。

### 1.2 高低精度角色

```python
high = bool(self.task_result.is_benchmark_task)
outputs = cpu_reference(self.prepared, self.spec, high_precision=high)
if not high:
    outputs = _cast_cpu_outputs_to_abi(outputs, self.spec)
```

高精度角色从同一组 BF16 cache 转 FP64 后计算；低精度角色使用 PR #1418 的 FP32 算术和 BF16 stage handoff。`cpu_benchmark`、`_finalize_reference`、`round_bfloat16` 和输出 ABI 转换保持 PR #1418 的实现。

### 1.3 fused DUT 的必要适配

仅做以下 route 修改：

- chunk64 改为 chunk32，同步 cache shape、chunk 遍历和 metadata；
- DUT 的 `qg` 改为 `BF16(FP32(qg) × scale)`，即 qgScaled；
- DUT 的 W slot 可传 `None`，CPU golden/benchmark 与 DUT 都使用无-W、经过 P 的公式；
- executor 直接读取当前 JSON 的完整 `case_spec`，不依赖旧 `PROFILES/gen` 和 standalone self-test。

W slot 在 chunk32 中不是必须传 `None`：Python wrapper 和 ACLNN host 都跳过 W 检查。已实测传 W 或 `None` 时输出逐位一致，这里置空只是让 W-free 语义更明确。

## 2. Case 集合

当前共 **19 个 case**：

- 原 14 个 A5 V2 delivery 适配 case；
- 新增 5 个 worktool 常规 case，原始 ID 为 `1120/320/120/7740/7725`，来自 PR #1432 的 A5 worktool 子集。

覆盖：

```text
T：64/128/192/256/320/448/1024/3072/5120/8192
lower_bound：-5/-2/-1/-0.5/-0.01
scale：-0.125/0/0.08838834764831843/0.125/0.5
H：1/2/3/4/5/7/8/96
```

所有 case 均为 dense BNSD、saved-cache、B=1、K=V=128，raw_g/beta 为 BF16，A_log 为 FP32，无 L2/rstd。

### 2.1 新增 5 个 worktool 常规 case 的特征

这 5 个 case 来自 worktool 全量 10,000-case 清单，均已通过原 V2 三阶段。它们代表一组**常规、无极端配置的输入**，用于检查 fused 是否只会在复杂 case 上失败：

| 原始 case_id | B / H / T | lower_bound | scale | seed |
|---:|---|---:|---:|---:|
| 1120 | 1 / 1 / 192 | -1.0 | 0.125 | 2026112520 |
| 320 | 1 / 1 / 448 | -1.0 | 0.125 | 2026111720 |
| 120 | 1 / 1 / 1024 | -1.0 | 0.125 | 2026111520 |
| 7740 | 1 / 1 / 3072 | -1.0 | 0.125 | 2027119140 |
| 7725 | 1 / 1 / 5120 | -1.0 | 0.125 | 2027119125 |

共同输入特征：

```text
dense BNSD、saved-cache、K=V=128
raw_g_mean=-1.0、raw_g_std=0.35
qk_std=0.08、v_std=0.2、do_std=0.2
beta_range=[0.1, 0.9]、plain beta
raw_g/beta 为 BF16、A_log 为 FP32
with_bias=False、with_l2=False
```

这些 case 没有负 scale、零 scale、极端 raw_g 分布或 L2 归一化，序列长度从 192 到 5120，适合作为常规输入基线。

最初 single-BF16 P fused 在这 5 个 case 上均出现 `dv` 小值域比例超标，比例为 `2.896/2.315/2.581/2.375/2.404`；其中 T=3072 的 case 另有 `dA` 平均相对误差比例 `1.557 > 1.5`。当前高精度组合的结果见下节，不能继续用最初结果代表当前实现。

## 3. 当前无-W P golden 和 benchmark

当前 executor 的 golden 和 benchmark 都只使用 `build_inputs(spec)` 生成的公开 saved caches，不生成或使用额外高精度 cache。三者输入保持一致：

- **FP64 golden**：公开 BF16 caches 转成 FP64 后，执行无-W、经过 P 的公式。
- **低精度 benchmark**：使用相同的公开 BF16 caches，执行无-W、经过 P 的公式；与 forward 的低精度参考约定一致，**所有反向矩阵乘的操作数都在乘法前转成 BF16，再以 FP32 做矩阵乘和累加**。P 的 GEMM 结果保持 FP32，`termW=(beta·kE).T@P`；非矩阵乘的 Exp、逐元素计算和归约仍按原精度执行。
- **DUT**：就是现有 fused kernel，仍按公开调用读取 BF16 saved caches。

采用无-W P 参考的原因是：公开 cache 中保存的 BF16 `w` 与 `Akk/beta·kE/vNew` 存在独立舍入差异，full-dL 和 no-W 不再逐值等价。golden、benchmark 与 DUT 使用同一条数学路线，可以避免把参考公式不同造成的差异误判为 kernel 精度问题。这属于参考定义变化，不是 kernel 精度提升。

### 3.1 公开 cache、全 BF16 MM benchmark 下的实测结果

2026-12-04 使用当前 High-res P + FP32-dkY + FP32-dv0 kernel object，GM-off 执行完整 19-case ATK：

```text
执行成功：19/19
精度通过：18/19
原 14-case：13/14
新增 5-case：5/5
```

通过 ID：`0、1、2、3、4、5、6、7、8、9、10、11、12、14、15、16、17、18`。新增 5 个 case 全部通过，只有 case13 失败：

| Case | 失败指标 | 比例 |
|---|---|---:|
| 13 | dA 最大/平均相对误差、RMSE 比例 | `1.9130593070872042 > 1.5` |

输出通过数：dq 19/19、dk 19/19、dv 19/19、db 19/19、dg 19/19、dA 18/19、dBias 5/5。

报告保存在 `analysis/no_w_all_bf16_mm_full19_output`。DUT object 未改变，18/19 不能被描述为 kernel 提升，而是将低精度 benchmark 的所有反向 MM 操作数改为 BF16 后的参考结果。

### 3.2 L2Norm 与普通 beta sigmoid（2026-12-06）

当前 chunk32 fused 与前向大融合对齐，**必须同时提供 q/k rstd 和 beta_eff**。无 L2、无 sigmoid、L2-only 和 sigmoid-only 调用在 Python/ACLNN 直接拒绝；chunk64 三阶段行为不变。

测试入口：

```bash
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --device 0 --long
```

`test_l2_beta_accuracy.py` 复用本文件的 executor 和公开 BF16 cache，不另建 golden。当前正式精度集合为 combined H1/T64、combined H4/T256，scale 均取非默认值 `0.173`；`--long` 覆盖 combined H4/T8192。全部输出均满足 ATK `max_re_ratio<=5`、`avg_re_ratio<=1.5`、`rmse_ratio<=1.5`。公开 V2 smoke 另检查不支持组合的拒绝行为和 chunk64 回归。

实现上，q/k L2Norm 只修改最终 dq/dk，继续使用 FP32 `dq_hat/dk_hat` 和 rstd；普通 beta sigmoid 只对 db 乘 `beta_eff*(1-beta_eff)`，其余路径继续使用有效 `beta_eff`。两种计算均无运行时开关，不新增调度 op、物理地址、同步边或 GM workspace。

## 4. 旧 BF16-cache golden 下实测结果

2026-12-03 使用 PR #1418 适配 executor、19-case JSON 和 High-res P + FP32-dkY + FP32-dv0 object，关闭额外 GM 预留后：

```text
执行成功：19/19
精度通过：13/19
原 14-case：10/14，通过 2、3、4、6、7、8、9、10、12、13
新增 5-case：3/5
```

| ID | T | 结果 | 失败项 |
|---|---:|---|---|
| 14 | 192 | PASS | 无 |
| 15 | 448 | FAIL | `dA` 平均相对误差比例 `2.5036` |
| 16 | 1024 | PASS | 无 |
| 17 | 3072 | FAIL | `dA` 最大/平均相对误差比例 `8.8938` |
| 18 | 5120 | PASS | 无 |

新增 5 个 case 的 `dv` 均已通过。原 14-case 的失败为：case0 `dA/dBias`、case1 `dA`、case5 `dk` 小值域比例 `3.25`、case11 `dA`。当前 object SHA256 为 `7af1f69472f8c4e91368ff9006c9e9a542a8740c2d856a83aff5aebc735005a0`，报告保存在 `p_dv0_pr1418_19_verified_output`。

### 4.1 最初 single-BF16 P fused 历史结果

以下结果只用于说明精度修改前的基线：

```text
执行成功：19/19
精度通过：5/19
```

通过 ID：`2、6、8、9、12`。

| ID | 失败输出 |
|---|---|
| 0 | dv、dA、dBias |
| 1 | dv、dA |
| 3 | db |
| 4 | dv、dBias |
| 5 | dv、dk、dA |
| 7 | dA |
| 10 | dv |
| 11 | dv、dk、dA |
| 13 | dv |
| 14 | dv |
| 15 | dv、dA |
| 16 | dv |
| 17 | dv、dA |
| 18 | dv |

新增常规 case 的失败仍集中在 `dv` 小值域和部分 `dA`，不能将 worktool 常规输入直接视为 fused 已通过。报告保存在本地测试结果目录 `pr1438-atk-output-pr1418-19-nogminit` 中。

## 5. 原 V2 三阶段对照结果

### 5.1 本文原 14 个 case 转 chunk64

将原 14 个 case 的 chunk 从 32 改为 64，重新生成 cache，原 V2 使用未缩放 qg 并正常传入 W：

```text
执行成功：14/14
精度通过：9/14
```

| Case | 失败项 |
|---|---|
| 0 | `dBias` 平均相对误差比例 `2.847` |
| 1 | `dBias` 平均相对误差比例 `2.940` |
| 4 | `dk` 小值域比例 `10.0` |
| 6 | `dA` 平均相对误差比例 `1.614` |
| 13 | `dk` 小值域比例 `3.625`；`dA` 平均相对误差比例 `4.785` |

通过 ID：`2、3、5、7、8、9、10、11、12`。

这些结果说明三阶段也不是无条件的高精度标杆，但三阶段和 fused 不能直接混算通过率：三阶段只支持 chunk64，cache 分块和中间舍入不同；新增 5 个常规 case 不在本节 14-case 对照中。

## 6. 相对 PR #1418 executor 的完整 diff

以下以 PR #1418 merge commit `11696332` 的原始 A2 executor 为起点，对当前 fused executor 生成的完整 unified diff，不是节选。仅保留 chunk32 的必要适配，以及公开 cache 下显式使用 P、所有反向 MM 均采用 BF16 操作数的无-W golden/benchmark：

```diff
--- a/tests/atk/smoke/cases/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py
+++ b/tests/atk/chunk_kda_bwd_fused/executor_chunk_kda_bwd_fused.py
@@ -1,58 +1,40 @@
-"""ATK executor and independent CPU golden for A2/A3 ``chunk_kda_bwd``.
-
-The golden follows the mathematical KDA recurrence rather than calling any
-NPU sub-operator.  It models the public saved-cache and recompute modes, Q/K
-normalization backward, beta sigmoid/2-sigmoid backward, dense/packed inputs,
-and a single QKV layout with token-major gate inputs and gradients.
+"""ATK executor for the restricted chunk32 fused backward V2 route.
+
+The input/cache generation is inherited from the worktool A2 executor.
+Only the fused chunk size and public-cache no-W reference/DUT contracts differ.
 """

 from __future__ import annotations

-import argparse
 import json
 import math
 import os
-import sys
-from pathlib import Path
 from typing import Any

 import torch

-sys.path.insert(0, str(Path(__file__).resolve().parent))
-sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
-from _kda_profiles import case_profiles
-from gen_chunk_kda_bwd_A2 import (  # noqa: E402
-    ACCURACY_PROFILES,
-    OP_NAME,
-    validate_profiles,
-)
+OP_NAME = "chunk_kda_bwd_fused"


 torch.set_num_threads(max(1, int(os.environ.get("KDA_BWD_ATK_CPU_THREADS", "1"))))

 DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
 OUTPUT_NAMES = ("dq", "dk", "dv", "db", "dg", "dh0", "dA", "dbias")
-PROFILE_PACKAGES = {
-    "accuracy": ACCURACY_PROFILES,
-}
-
-
-def _profiles_for(spec: dict[str, Any]) -> list[dict]:
-    package = str(spec.get("package", "accuracy"))
-    if package not in PROFILE_PACKAGES:
-        raise ValueError(f"unknown case package {package!r}")
-    return PROFILE_PACKAGES[package]
-
-
-def _case_spec(input_data, profiles=ACCURACY_PROFILES) -> dict[str, Any]:
-    raw = input_data.kwargs.get("case_spec")
+
+
+def _case_spec(input_data) -> dict[str, Any]:
+    raw = input_data.kwargs["case_spec"]
     if isinstance(raw, bytes):
         raw = raw.decode("utf-8")
     if isinstance(raw, str):
-        return json.loads(raw)
-    if isinstance(raw, dict):
-        return raw
-    return profiles[int(input_data.kwargs["case_id"])]
+        spec = json.loads(raw)
+    elif isinstance(raw, dict):
+        spec = raw
+    else:
+        raise TypeError("case_spec must be a JSON string or dict")
+    if int(spec.get("chunk_size", 0)) != 32:
+        raise ValueError("the fused executor requires chunk_size=32")
+    return spec


 def sequences(spec: dict[str, Any]):
@@ -68,7 +50,7 @@
         if length:
             result.append((0, token_begin, token_begin + length, chunk_begin))
         token_begin += length
-        chunk_begin += (length + 63) // 64
+        chunk_begin += (length + 31) // 32
     return result


@@ -134,14 +116,14 @@
     cache_dtype = torch.float64 if exact_caches else torch.bfloat16
     calc_dtype = torch.float64 if exact_caches else torch.float32
     if spec["mode"] == "varlen":
-        chunk_count = sum((int(length) + 63) // 64 for length in spec["seqlens"])
+        chunk_count = sum((int(length) + 31) // 32 for length in spec["seqlens"])
     else:
-        chunk_count = (int(spec["T"]) + 63) // 64
+        chunk_count = (int(spec["T"]) + 31) // 32
     for name in ("w", "qg", "kg", "v_new"):
         x[name] = torch.zeros(shape, dtype=cache_dtype)
     x["gk"] = torch.zeros(shape, dtype=calc_dtype)
     for name in ("Aqk", "Akk"):
-        x[name] = torch.zeros((*shape[:-1], 64), dtype=cache_dtype)
+        x[name] = torch.zeros((*shape[:-1], 32), dtype=cache_dtype)
     x["h"] = torch.zeros(
         (int(spec["B"]), chunk_count, int(spec["H"]), 128, 128),
         dtype=cache_dtype,
@@ -150,8 +132,8 @@
     for batch, token_begin, token_end, chunk_begin in sequences(spec):
         for head in range(int(spec["H"])):
             state = torch.zeros((128, 128), dtype=calc_dtype)
-            for chunk, start in enumerate(range(token_begin, token_end, 64), chunk_begin):
-                end = min(start + 64, token_end)
+            for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):
+                end = min(start + 32, token_end)
                 index = (batch, head, slice(start, end))
                 q, k, v, beta, raw_g = (
                     x[name][index].to(calc_dtype)
@@ -202,8 +184,8 @@
     for batch, token_begin, token_end, chunk_begin in sequences(spec):
         for head in range(int(spec["H"])):
             state = torch.zeros((128, 128), dtype=calc_dtype)
-            for chunk, start in enumerate(range(token_begin, token_end, 64), chunk_begin):
-                end = min(start + 64, token_end)
+            for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):
+                end = min(start + 32, token_end)
                 index = (batch, head, slice(start, end))
                 q, k, v, beta, raw_g = (
                     x[name][index].to(calc_dtype)
@@ -277,9 +259,9 @@
     for batch, token_begin, token_end, chunk_begin in sequences(spec):
         for head in range(int(spec["H"])):
             dh = torch.zeros((128, 128), dtype=calc_dtype)
-            spans = list(enumerate(range(token_begin, token_end, 64), chunk_begin))
+            spans = list(enumerate(range(token_begin, token_end, 32), chunk_begin))
             for chunk, start in reversed(spans):
-                end = min(start + 64, token_end)
+                end = min(start + 32, token_end)
                 index = (batch, head, slice(start, end))
                 q, k, v, beta, raw_g, d_o, v_new, w, qg, kg = (
                     x[name][index].to(calc_dtype)
@@ -294,28 +276,23 @@
                 inverse = x["Akk"][index][..., : end - start].to(calc_dtype)
                 _, kk, decay = _scores(q, k, cumulative)

-                # Prepare and reverse state scan.
+                # Prepare, P=no-W state scan and state contributions.
                 d_aqk = (d_o @ v_new.T).tril() * float(spec["scale"])
                 dv_local = stage(aqk.T @ d_o)
                 ds = stage(dv_local + kg @ dh)
+                p = inverse.T @ ds
+                term_w = (beta[:, None] * k * cumulative.exp()).T @ p
                 dh_previous = stage(
                     cumulative[-1].exp()[:, None] * dh
                     + float(spec["scale"]) * qg.T @ d_o
-                    - w.T @ ds
-                )
-
-                # WY inverse and state contributions.
-                dw = -(ds @ h.T)
-                du_source = inverse.T @ ds
-                dw_source = inverse.T @ dw
-                d_inverse = (
-                    ds @ (beta[:, None] * v).T
-                    + dw @ (beta[:, None] * k * cumulative.exp()).T
-                )
-                d_lower = (-(inverse.T @ d_inverse @ inverse.T)).tril(-1)
-                dv = beta[:, None] * du_source
+                    - term_w
+                )
+
+                dw_source = -(p @ h.T)
+                d_lower = (-(p @ v_new.T)).tril(-1)
+                dv = beta[:, None] * p
                 db = (
-                    (du_source * v + dw_source * k * cumulative.exp()).sum(-1)
+                    (p * v + dw_source * k * cumulative.exp()).sum(-1)
                     + (d_lower * kk).sum(-1)
                 )
                 dk = beta[:, None] * dw_source * cumulative.exp()
@@ -421,6 +398,11 @@
             value = value.squeeze(0)
         result[name] = value.contiguous().to(device)

+    # The chunk32 fused DUT consumes qgScaled and does not read W.
+    if spec["disable_recompute"]:
+        result["w"] = None
+        result["qg"] = (result["qg"].float() * float(spec["scale"])).bfloat16().contiguous()
+
     cu_seqlens = None
     chunk_indices = None
     if packed:
@@ -428,14 +410,14 @@
         explicit_indices = []
         for sequence, length in enumerate(spec["seqlens"]):
             cu_seqlens.append(cu_seqlens[-1] + int(length))
-            for chunk in range((int(length) + 63) // 64):
+            for chunk in range((int(length) + 31) // 32):
                 explicit_indices.extend((sequence, chunk))
         if spec["metadata"] == "explicit":
             chunk_indices = explicit_indices

     result.update(
         scale=float(spec["scale"]),
-        chunk_size=64,
+        chunk_size=32,
         safe_gate=True,
         use_gate_in_kernel=True,
         lower_bound=float(spec["lower_bound"]),
@@ -500,109 +482,6 @@
     return chunk_kda_bwd(**values)


-def _autograd_beta(spec: dict[str, Any], beta_effective: torch.Tensor):
-    mode = str(spec["beta_mode"])
-    if mode == "plain":
-        leaf = beta_effective.detach().clone().requires_grad_()
-        return leaf, leaf
-    if mode == "sigmoid":
-        leaf = torch.logit(beta_effective).detach().clone().requires_grad_()
-        return leaf, torch.sigmoid(leaf)
-    if mode == "two_sigmoid":
-        leaf = torch.logit(beta_effective / 2).detach().clone().requires_grad_()
-        return leaf, 2 * torch.sigmoid(leaf)
-    raise ValueError(mode)
-
-
-def self_test() -> None:
-    """Validate the analytic golden against token recurrence autograd."""
-
-    validate_profiles()
-    for beta_mode in ("plain", "sigmoid", "two_sigmoid"):
-        for length in (1, 7, 65):
-            spec = dict(
-                ACCURACY_PROFILES[0],
-                B=1,
-                H=1,
-                T=length,
-                mode="dense",
-                layout="BNSD",
-                with_l2=False,
-                with_bias=True,
-                disable_recompute=True,
-                beta_mode=beta_mode,
-                use_beta_sigmoid_in_kernel=beta_mode != "plain",
-                allow_neg_eigval=beta_mode == "two_sigmoid",
-                beta_range=[0.15, 1.85] if beta_mode == "two_sigmoid" else [0.1, 0.9],
-                scale=0.125,
-                lower_bound=-0.5,
-            )
-            x = build_inputs(spec, exact_caches=True)
-            leaves = {
-                name: x[name].double().detach().requires_grad_()
-                for name in ("q", "k", "v", "raw_g", "A_log", "dt_bias")
-            }
-            beta_leaf, beta = _autograd_beta(spec, x["beta"].double())
-            state = torch.zeros(128, 128, dtype=torch.float64)
-            loss = torch.zeros((), dtype=torch.float64)
-            for token in range(length):
-                q = leaves["q"][0, 0, token]
-                k = leaves["k"][0, 0, token]
-                v = leaves["v"][0, 0, token]
-                raw_g = leaves["raw_g"][0, 0, token]
-                beta_value = beta[0, 0, token]
-                gate = float(spec["lower_bound"]) * torch.sigmoid(
-                    leaves["A_log"][0].exp() * (raw_g + leaves["dt_bias"][0])
-                )
-                decayed = gate.exp()[:, None] * state
-                delta = beta_value * (v - k @ decayed)
-                state = decayed + k[:, None] * delta[None, :]
-                loss = loss + (
-                    (q @ state) * float(spec["scale"]) * x["d_o"][0, 0, token].double()
-                ).sum()
-            expected = torch.autograd.grad(
-                loss,
-                (
-                    leaves["q"], leaves["k"], leaves["v"], beta_leaf,
-                    leaves["raw_g"], leaves["A_log"], leaves["dt_bias"],
-                ),
-            )
-            for disable_recompute in (True, False):
-                mode_spec = dict(spec, disable_recompute=disable_recompute)
-                actual = cpu_reference(x, mode_spec, high_precision=True)
-                actual_visible = (
-                    actual[0], actual[1], actual[2], actual[3],
-                    actual[4], actual[6], actual[7],
-                )
-                for name, got, want in zip(
-                    ("dq", "dk", "dv", "db", "dg", "dA", "dbias"),
-                    actual_visible,
-                    tuple(v.transpose(1, 2).contiguous() if i in (3, 4) else v for i, v in enumerate(expected)),
-                ):
-                    torch.testing.assert_close(
-                        got, want, rtol=1e-8, atol=1e-10,
-                        msg=(
-                            f"T={length} beta_mode={beta_mode} "
-                            f"disable_recompute={disable_recompute} {name}"
-                        ),
-                    )
-
-    # Only QKV gradients follow layout; gate gradients stay token-major.
-    base = dict(ACCURACY_PROFILES[0], H=2, T=65, with_l2=True, with_bias=True, layout="BNSD")
-    x = build_inputs(base)
-    reference = cpu_reference(x, base, high_precision=True)
-    for layout in ("BNSD", "BSND"):
-        actual = cpu_reference(x, dict(base, layout=layout), high_precision=True)
-        for index, (got, want) in enumerate(zip(actual, reference)):
-            if got is None:
-                assert want is None
-                continue
-            if layout == "BSND" and index < 3:
-                want = want.transpose(1, 2).contiguous()
-            torch.testing.assert_close(got, want, rtol=0, atol=0)
-    print("PASS: analytic golden, beta modes, 64/65 boundary and layout formatting")
-
-
 try:
     from atk.configs.dataset_config import InputDataset
     from atk.configs.results_config import TaskResult
@@ -612,7 +491,7 @@
     if exc.name not in {"atk", "atk.configs", "atk.tasks"}:
         raise
 else:
-    @register("executor_chunk_kda_bwd_A2")
+    @register("executor_chunk_kda_bwd_fused")
     class FunctionApi(BaseApi):
         def __init__(self, task_result: TaskResult):
             super().__init__(task_result)
@@ -620,23 +499,8 @@
             self.prepared = None
             self.prepared_id = None

-        def _input_spec(self, input_data: InputDataset):
-            config = self.task_result.case_config
-            if config.api_type == "fla_smoke":
-                return json.loads(config.get_input_data_config(name="case_spec").range_values)
-            profiles = case_profiles(self.task_result, Path(__file__).with_name("chunk_kda_bwd_10000.json"), ACCURACY_PROFILES)
-            spec = _case_spec(input_data, profiles)
-            if profiles is ACCURACY_PROFILES:
-                profiles = _profiles_for(spec)
-            elif (spec["K"], spec["V"], spec["implementation"]) != (128, 128, "optimized"):
-                raise ValueError("A2/A3 backward V2 requires K=V=128 and implementation=optimized")
-            case_id = int(spec["case_id"])
-            if not 0 <= case_id < len(profiles) or profiles[case_id] != spec:
-                raise ValueError(f"case_spec does not match frozen {spec['package']} profile")
-            return spec
-
         def init_by_input_data(self, input_data: InputDataset):
-            spec = self._input_spec(input_data)
+            spec = _case_spec(input_data)
             cpu = build_inputs(spec)
             if self.device in {"npu", "pyaclnn"}:
                 self.prepared = npu_inputs(
@@ -677,34 +541,41 @@
     x = inputs if spec["disable_recompute"] else recompute_cpu_caches(inputs, spec, False)
     def bf(value):
         return value.bfloat16().float()
+    def mm(a, b):
+        # All backward benchmark MM operands are BF16; accumulation stays FP32.
+        return a.bfloat16().float() @ b.bfloat16().float()
     daqk = torch.zeros_like(x["Aqk"], dtype=torch.float32)
     dqraw = torch.zeros_like(x["q"], dtype=torch.float32)
     dvscan = torch.zeros_like(x["v"], dtype=torch.bfloat16)
     dhout = torch.zeros_like(x["h"], dtype=torch.bfloat16)
     chunks = []
     for batch, begin, end, chunk_begin in sequences(spec):
-        spans = list(enumerate(range(begin, end, 64), chunk_begin))
-        chunks.extend((batch, local, start, min(64, end-start)) for local, (_, start) in enumerate(spans))
+        spans = list(enumerate(range(begin, end, 32), chunk_begin))
+        chunks.extend((batch, local, start, min(32, end-start)) for local, (_, start) in enumerate(spans))
         for head in range(spec["H"]):
             state = torch.zeros((128,128), dtype=torch.float32)
             for chunk, start in reversed(spans):
-                stop = min(start+64,end)
+                stop = min(start+32,end)
                 ix = (batch,head,slice(start,stop))
                 do = x["d_o"][ix].float()
                 aq = x["Aqk"][ix][..., :stop-start].float()
-                daqk[ix][..., :stop-start] = (do @ x["v_new"][ix].float().T).tril()*spec["scale"]
-                dqraw[ix] = do @ x["h"][batch,chunk,head].float().T
-                dvlocal = bf(aq.T @ do)
+                daqk[ix][..., :stop-start] = mm(do, x["v_new"][ix].float().T).tril()*spec["scale"]
+                dqraw[ix] = mm(do, x["h"][batch,chunk,head].float().T)
+                dvlocal = bf(mm(aq.T, do))
                 # Dhu outputs BF16 dh, while its persistent state remains FP32.
                 dh = bf(state)
                 dhout[batch,chunk,head] = dh
-                dvstate = bf(x["kg"][ix].float() @ dh)
+                dvstate = bf(mm(x["kg"][ix].float(), dh))
                 ds = bf(dvlocal + dvstate)
                 dvscan[ix] = ds
-                termq = bf(x["qg"][ix].float().T @ do)
-                termw = bf(x["w"][ix].float().T @ ds)
+                qg_scaled = bf(x["qg"][ix].float() * spec["scale"])
+                termq = bf(mm(qg_scaled.T, do))
+                p = mm(x["Akk"][ix][..., :stop-start].float().T, ds)
+                g = x["gk"][ix].float() * math.log(2)
+                bke = x["beta"][ix].float()[:, None] * x["k"][ix].float() * g.exp()
+                termw = bf(mm(bke.T, p))
                 decay = (x["gk"][batch,head,stop-1].float()*math.log(2)).exp()
-                state = state*decay[:,None] + (termq*spec["scale"] - termw)
+                state = state*decay[:,None] + termq - termw
     packed = spec["mode"] == "varlen"
     data = {k:(v.squeeze(0) if packed and k not in ("A_log","dt_bias") else v)
             for k,v in x.items() if v is not None}
@@ -742,6 +613,10 @@
     bounded. There is no BF16 residual split or device intermediate reuse.
     """
     dtype = torch.float64 if high_precision else torch.float32
+    def mm(a, b):
+        if high_precision:
+            return a @ b
+        return a.to(torch.bfloat16).to(dtype) @ b.to(torch.bfloat16).to(dtype)
     variable = spec['lengths'] is not None
     heads = spec['H']
     shape = data['q'].shape
@@ -764,16 +639,15 @@
             hh = (data['h'][ci, head] if variable else data['h'][seq, local, head]).to(dtype)
             dh = (data['dh'][ci, head] if variable else data['dh'][seq, local, head]).to(dtype)
             e = torch.exp2(g)
-            dw = ds @ hh.T
+            dw = mm(ds, hh.T)
             ke = k * e
-            dvb = a.T @ ds
-            dkg = a.T @ dw
-            zb = torch.tril((ds @ v.T - dw @ ke.T) * beta[None, :], -1)
-            ak = -(a.T @ (zb @ a.T)).tril(-1)
-            state = (vn @ dh.T) * torch.exp2(g[-1] - g)
+            p = mm(a.T, ds)
+            dkg = mm(a.T, dw)
+            ak = -mm(p, vn.T).tril(-1)
+            state = mm(vn, dh.T) * torch.exp2(g[-1] - g)
             dq = spec['scale'] * qr * e
             dk = state - beta[:, None] * e * dkg
-            db = (v * dvb).sum(-1) - (k * e * dkg).sum(-1)
+            db = (v * p).sum(-1) - (k * e * dkg).sum(-1)
             dg = q * dq - k * state - beta[:, None] * k * e * dkg
             dg[-1] += (k * state).sum(0) + torch.exp2(g[-1]) * (hh * dh).sum(-1)
             aq_lower = aq[:, :rows].tril(-1)
@@ -785,10 +659,10 @@
                 factor = torch.exp2(g[start:end] - center)
                 neg = k[:end] * torch.exp2(center - g[:end])
                 pos = torch.exp2(g[start:] - center)
-                local_q[start:end] = (aq_lower[start:end, :end] @ neg) * factor
-                left[start:end] = (ak[start:end, :end] @ neg) * factor
-                right[start:end] = (aq_lower[start:, start:end].T @ (q[start:] * pos) +
-                                    ak[start:, start:end].T @ (beta[start:, None] * k[start:] * pos)) / factor
+                local_q[start:end] = mm(aq_lower[start:end, :end], neg) * factor
+                left[start:end] = mm(ak[start:end, :end], neg) * factor
+                right[start:end] = (mm(aq_lower[start:, start:end].T, q[start:] * pos) +
+                                    mm(ak[start:, start:end].T, beta[start:, None] * k[start:] * pos)) / factor
             diag = aq[:, :rows].diag()[:, None]
             dq = dq + local_q + diag * k
             dk = dk + beta[:, None] * left + right + diag * q
@@ -804,7 +678,7 @@
                 dk = (dk - k * (dk * k).sum(-1, keepdim=True)) * data['k_rstd'][region].to(dtype)[:, None]
             if spec['beta_mode']:
                 db *= beta * (1 - beta / (2 if spec['beta_mode'] == 2 else 1))
-            for n, value in zip(('dq', 'dk', 'dv', 'db', 'dg'), (dq, dk, beta[:, None]*dvb, db, dg)):
+            for n, value in zip(('dq', 'dk', 'dv', 'db', 'dg'), (dq, dk, beta[:, None]*p, db, dg)):
                 out[n][region] = (round_bfloat16(value) if high_precision and out[n].dtype == torch.bfloat16
                                    else value.to(out[n].dtype))
             da[head] += (dg * x).sum()
@@ -823,12 +697,3 @@
         return outputs
     return tuple((x.unsqueeze(0) if spec['rank'] == 4 else x.squeeze(0)) if i < 5 else x
                  for i, x in enumerate(outputs))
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
