# ChunkKdaBwdFused ATK：执行流程与 golden 选择

## 1. Executor 流程

### 1.1 ATK 入口

公共调用方式：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

固定读取：

```text
executor_chunk_kda_bwd_fused.py
atk_chunk_kda_bwd_fused.json
```

当前只有 H4/T256 和 H4/T8192 两个 dense BNSD saved-cache case。

### 1.2 校验 case 并生成输入

executor 先检查 `case_spec`：

```text
case_id、H、T、seed 必须与 CASE_SPECS 完全一致
chunk_size 必须为 32
```

然后调用 `prepare_vectors`：

```text
make_golden.py
  → 按 seed 生成 q/k/v/beta/raw_g/a_log/dt_bias/dO
  → 用独立 NumPy FP64 recurrence 计算 forward caches
  → 写输入 bin、manifest 和两组 golden
```

这里生成的是 saved-cache，不是 DUT 的 forward recompute。当前 `disable_recompute=True`，DUT 直接使用这些 caches。

### 1.3 两组 golden 的含义

`make_golden.py` 生成两组结果：

```text
golden_*：使用未量化 FP64 forward caches 做 FP64 backward
benchmark_*：先将公开 caches 量化，再做 backward
```

量化规则为：

- Aqk/Akk/w/qg/kg/v_new/h 转 BF16；
- gk 转 FP32；
- benchmark 的数学 backward 仍用 FP64，便于和 DUT 的低精度实现区分。

`qg_scaled` 按 forward Prepare 的舍入顺序生成：

```text
BF16(FP32(BF16(qg)) × scale)
```

CPU 高精度角色读取 `golden_*`，低精度角色读取 `benchmark_*`，再按公开 ABI dtype 输出。

### 1.4 DUT 调用

`run_npu` 将上述 bin 和 manifest 转为公开输入：

```text
q/k/v/gk/aqk/akk/qg_scaled/kg/v_new/h
  → 按 BNSD 布局送到 NPU
  → w=None
  → chunk_size=32
  → 调用 fla_npu.ops.ascendc.chunk_kda_bwd
```

DUT 使用 qgScaled 且不读取 W，但 golden 仍由未缩放 qg 和 W 的旧 WY 公式独立计算。

返回后检查八个 slot、`dh0=None` 和有限值，并恢复 db/dg 的对比布局。

### 1.5 已验证的执行结果

在同一批新构建的 fused kernel、host/opapi、Python wrapper 和 Stable launcher 上：

```text
原 PR executor：H4/T256、H4/T8192 均 Pass，total=2, passed=2
```

本次先遇到的执行问题依次为：嵌套子模块下载、URMA 缺失、cust_opapi 缺失、Stable launcher 缺失和 binList 配置格式问题；它们都不是数值失败。

最后的精度对照表明：**设备可以正确执行，失败只来自后来替换的 worktool 低精度 golden。**

## 2. 实际 code diff、worktool 差异与选择依据

### 2.1 DUT 的 qgScaled 和 W-free 输入

```diff
 outputs = chunk_kda_bwd(
     head_major("q"), head_major("k"), head_major("v"), token_major("beta"),
     head_major("gk"), head_major("aqk"), head_major("akk"), None,
-    head_major("qg"), head_major("kg"), head_major("v_new"), head_major("h"),
+    head_major("qg_scaled"), head_major("kg"), head_major("v_new"), head_major("h"),
     token_major("do"), float(manifest["scale"]),
     raw_g=token_major("raw_g"), A_log=values["a_log"].to(device),
     dt_bias=values["dt_bias"].to(device), initial_state=None, dht=None,
```

解释：这里只改变 DUT 输入表示，不能因此把 golden 也改成 qgScaled/W-free。独立 golden 仍检查旧 WY 数学结果。

### 2.2 golden 的 cache 和 qgScaled 生成

```diff
+quantized = [
+    {name: (fp32_roundtrip(value) if name == "gk" else bf16_roundtrip(value))
+     for name, value in cache.items()}
+    for cache in caches
+]
+benchmark = REF['backward'](do, quantized, values['a_log'], values['dt_bias'],
+                            scale=scale, lower_bound=args.lower_bound)
+
+inputs['qg_scaled'] = bf16_roundtrip(
+    np.float32(scale) * bf16_roundtrip(inputs['qg']))
```

解释：benchmark 从量化后的 public caches 出发，而 DUT 也消费同样的 BF16 caches。这样是在比较设备实现与独立数学结果，不是比较两套不同的输入。

### 2.3 与 worktool 的实质差异

原先尝试把 executor 换成 worktool A2 的完整实现时，主要有以下差异：

```diff
-golden：未量化 FP64 forward caches + FP64 backward
-benchmark：量化 public caches + FP64 backward
+golden：worktool 的 public BF16 caches + FP64 backward
+benchmark：worktool 的 FP32 算术和 BF16 stage handoff
```

worktool 的低精度路径还额外模拟了 BF16 dvScan/dh/state、`_finalize_reference` 和 `round_bfloat16`；原 fused golden 则主要使用 FP64 backward 和 FP32 文件。

这些不是无害的“实现风格”差异。它们会改变小值域错误数量、平均相对误差和最终 ATK 判据。

### 2.4 实测选择结果

| executor | OPP 和 DUT | H4/T256 | H4/T8192 | 结论 |
|---|---|---|---|---|
| 原 PR executor + 原 golden | 完全相同 | Pass | Pass | 采用 |
| worktool 派生 executor + worktool 低精度模型 | 完全相同 | 精度失败 | 精度失败 | 不采用 |

worktool 派生版本的失败集中在 dk、dv、dA/dBias，说明并非所有输出或所有计算都错误，而是低精度模型与 fused 实现的容差定义不一致。

因此最终恢复：

```text
executor_chunk_kda_bwd_fused.py
make_golden.py
kda_reference.py
atk_chunk_kda_bwd_fused.json
```

不再强行用 worktool 的低精度模型替换已验证的 golden。**worktool 的 FP64 数学推导可以作为独立对照，但不能在没有重新验证容差的情况下直接替代 fused 的 benchmark。**

### 2.5 可信度边界

当前结果只能证明：

- 新构建的 fused kernel 能完成公开 V2 调用；
- 原 executor 的两个 saved-cache case 数值通过；
- 同一设备输出下，worktool 派生 golden 与 fused golden 不是同口径结果。

不能据此证明 recompute、varlen、L2、sigmoid/two-sigmoid、其它 lower_bound、其它 layout 或全部 chunk32 输入正确。最终合入前仍应保留本次实际 ATK xlsx 和构建产物，避免只引用旧的通过记录。
