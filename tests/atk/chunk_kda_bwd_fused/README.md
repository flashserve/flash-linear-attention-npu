# ChunkKdaBwdFused ATK：执行流程与代码差异

## 1. Executor 流程

### 1.1 ATK 入口

公共入口是：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
```

该脚本固定查找：

```text
tests/atk/chunk_kda_bwd_fused/executor_chunk_kda_bwd_fused.py
tests/atk/chunk_kda_bwd_fused/atk_chunk_kda_bwd_fused.json
```

当前只有两个 case：

```text
case 0：H=4，T=256， seed=2026102836
case 1：H=4，T=8192，seed=2026102837
```

两个 case 都是 dense BNSD、chunk32、saved-cache、plain BF16 beta、无 L2、lower_bound=-5。

### 1.2 读取并校验 case_spec

ATK 调用 `FunctionApi.init_by_input_data`：

```text
_case_spec(input_data)
  → 解析 JSON 中的完整 case_spec
  → 检查 case_id
  → 要求它与 generator 中冻结的 profile 完全一致
```

因此 executor 不会根据不完整的字段猜测输入，也不会误跑 recompute、varlen 或其他 layout。

### 1.3 生成原始输入和 forward saved caches

随后调用 `build_inputs(spec)`，顺序如下：

1. 用固定 seed 生成 q、k、v、beta、raw_g、a_log、dt_bias 和 dO。
2. 当前 frozen case 不做 Q/K L2 归一化，因此 q_rstd/k_rstd 都是 `None`。
3. 逐 head、逐 32-token chunk 计算 forward 中间量：
   - gate、gkk；
   - QK/KK causal scores；
   - Akk、Aqk；
   - w、qg、kg、v_new、h。
4. 普通 case 使用 FP32 计算这些 cache，再按公开接口保存为 BF16；gk 保持 FP32。
5. Aqk/Akk 的最后一维是 32，h 保存每个 chunk 的输入 state。

这里的 `build_inputs` 是在**生成 forward saved caches**，不是 backward 里的 recompute。

当前 case 为 `disable_recompute=True`，所以：

```text
DUT 直接使用这些 saved caches
不调用 recompute_cpu_caches
不重新执行 forward recompute
```

`recompute_cpu_caches` 只是从 worktool 继承的通用函数，当前 frozen case 不会进入该路径。

### 1.4 转换为 DUT 输入并执行公开 backward

NPU 分支调用 `npu_inputs(cpu_inputs, spec, device)`：

```text
原始 q/k/v/beta/raw_g/dO 和 saved caches
  → 转换成公开 BNSD 物理布局
  → w=None
  → qg 转成 qgScaled=BF16(FP32(BF16(qg))×scale)
  → chunk_size=32
  → 调用 fla_npu.ops.ascendc.chunk_kda_bwd
```

注意：qgScaled 只改传给 DUT 的字典，不修改 CPU golden 使用的原始输入。

返回后检查：

- 输出必须是 8 个 slot，且 `dh0=None`；
- 所有非空输出必须是有限值；
- db/dg 按 ATK 对比所需布局恢复。

### 1.5 CPU 如何生成 golden

CPU 角色与 DUT 使用同一套输入和 BF16 saved caches，但按 `is_benchmark_task` 分两条路径。

高精度路径：

```text
cpu_reference(..., high_precision=True)
  → 使用未缩放 qg 和 W 的旧 WY 数学公式
  → 用 FP64 完成 Prepare、Dhu、WY、Intra、Gate backward
```

低精度路径：

```text
cpu_benchmark
  → 使用 FP32 算术和明确的 BF16 stage
  → qg 先转 qgScaled，再计算 termQ
  → 按公开 ABI dtype 输出
```

因此 golden 不是由 DUT 或其他 NPU 子算子生成，也不是拿 fused ReWY 自己验证自己。DUT 的 W-free 与 CPU 的旧 WY 是两条独立数学路径。

### 1.6 ATK 如何比较

ATK 将公开 backward 输出与 CPU golden 对照，判据为：

```text
max_re_ratio          ≤ 5
avg_re_ratio          ≤ 1.5
root_mean_squared_ratio ≤ 1.5
```

七项实际输出为 dq、dk、dv、db、dg、dA、dBias，dh0 固定为 `None`。

当前已完成的辅助检查包括：

- 相同 chunk32 caches 下，新旧 reference 的最大绝对误差为 `5.55e-17`；
- 低精度 benchmark 可执行，输出全部有限；
- qgScaled 转换与 `w=None` 检查通过；
- generator `--check` 和 executor self-test 通过。

**这些检查不能替代设备 ATK。最终仍需用包含本 PR `ChunkKdaBwdFused` 的新 OPP 包执行上述公共入口，并检查实际 xlsx。**

### 1.7 独立的负例和回归测试

`test_chunk32_fused.py` 不属于上述 ATK golden 生成链，而是单独验证：

- chunk32 fused public V2 smoke；
- recompute、T=96、BSND、varlen、FP32 raw_g、rstd 均被拒绝；
- chunk64 regression。

## 2. 实际 code diff 与解释

基线文件：

```text
work_tool/FLA_ATK/chunk_kda_bwd/executor_chunk_kda_bwd_A2.py
work_tool/FLA_ATK/chunk_kda_bwd/gen_chunk_kda_bwd_A2.py
```

当前 executor 相对基线只有 33 行新增、35 行删除，具体如下。

### 2.1 算子和注册名

```diff
-OP_NAME = "chunk_kda_bwd_A2"
+OP_NAME = "chunk_kda_bwd_fused"

-@register("executor_chunk_kda_bwd_A2")
+@register("executor_chunk_kda_bwd_fused")

-@GENERATOR_REGISTRY.register("generator_chunk_kda_bwd_A2")
+@GENERATOR_REGISTRY.register("generator_chunk_kda_bwd_fused")
```

解释：只用于让公共入口找到独立 fused executor、case 和 generator，不改变数学行为。

### 2.2 chunk 长度和矩阵尾维

```diff
-chunk_begin += (length + 63) // 64
+chunk_begin += (length + 31) // 32

-chunk_count = (int(spec["T"]) + 63) // 64
+chunk_count = (int(spec["T"]) + 31) // 32

 for name in ("Aqk", "Akk"):
-    x[name] = torch.zeros((*shape[:-1], 64), dtype=cache_dtype)
+    x[name] = torch.zeros((*shape[:-1], 32), dtype=cache_dtype)

-for chunk, start in enumerate(range(token_begin, token_end, 64), chunk_begin):
-    end = min(start + 64, token_end)
+for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):
+    end = min(start + 32, token_end)
```

逆 chunk 和 benchmark 的循环也同步修改：

```diff
-spans = list(enumerate(range(token_begin, token_end, 64), chunk_begin))
+spans = list(enumerate(range(token_begin, token_end, 32), chunk_begin))

-stop = min(start + 64, end)
+stop = min(start + 32, end)
```

解释：这些替换覆盖 `sequences`、`build_inputs`、`recompute_cpu_caches`、`cpu_reference`、`cpu_benchmark` 和 chunk metadata，保证输入生成、反向递推和 Aqk/Akk 形状都使用 chunk32。

### 2.3 DUT 输入改为 qgScaled，W 不再传入

```diff
 result[name] = value.contiguous().to(device)

+# chunk32 fused V2 consumes qgScaled and does not read W. Keep the CPU
+# golden on the original unscaled-qg/W formulas so the DUT is independently checked.
+if spec["disable_recompute"]:
+    result["w"] = None
+    result["qg"] = (result["qg"].float() * float(spec["scale"])).bfloat16().contiguous()
+
 cu_seqlens = None
```

解释：

- fused L0 不读取 W，所以 DUT 的 `w=None`；
- DUT 的 qg 按 `BF16(FP32(BF16(qg))×scale)` 生成 qgScaled；
- CPU golden 仍读取原始 qg 和 W，保证独立验证。

### 2.4 benchmark 的 termQ 使用 qgScaled

```diff
-termq = bf(x["qg"][ix].float().T @ do)
+qg_scaled = bf(x["qg"][ix].float() * spec["scale"])
+termq = bf(qg_scaled.T @ do)
 termw = bf(x["w"][ix].float().T @ ds)
 decay = (x["gk"][batch,head,stop-1].float()*math.log(2)).exp()
-state = state*decay[:,None] + (termq*spec["scale"] - termw)
+state = state*decay[:,None] + termq - termw
```

解释：低精度 benchmark 也按 DUT 的 qgScaled 契约执行，避免重复乘 scale。其他 BF16 stage 和 worktool 相同。

### 2.5 frozen case 校验

```diff
-profiles = case_profiles(
-    self.task_result,
-    Path(__file__).with_name("chunk_kda_bwd_10000.json"),
-    ACCURACY_PROFILES,
-)
-spec = _case_spec(input_data, profiles)
+spec = _case_spec(input_data)

 case_id = int(spec["case_id"])
-if not 0 <= case_id < len(profiles) or profiles[case_id] != spec:
-    raise ValueError(f"case_spec does not match frozen {spec['package']} profile")
+if not 0 <= case_id < len(ACCURACY_PROFILES) or ACCURACY_PROFILES[case_id] != spec:
+    raise ValueError(f"case_spec does not match frozen chunk32 fused profile {case_id}")
```

解释：不再从通用 case 集合中选择，而是要求输入与本 fused generator 中的完整 spec 完全一致，防止执行不支持的 case。

### 2.6 两个 case 的生成方式

```python
for case_id, (tokens, seed) in enumerate(((256, 2026102836), (8192, 2026102837))):
    spec = _profile(
        f"chunk_kda_bwd_fused_h4_t{tokens}",
        soc="ascend950",
        H=4,
        T=tokens,
        chunk_size=32,
        layout="BNSD",
        with_l2=False,
        with_bias=True,
        beta_mode="plain",
        beta_dtype="bf16",
        raw_g_dtype="bf16",
        a_log_dtype="fp32",
        disable_recompute=True,
        implementation="optimized",
        lower_bound=-5.0,
        qk_std=0.08,
        v_std=0.20,
        do_std=0.20,
        raw_g_mean=-1.0,
        raw_g_std=0.35,
    )
    spec.update(case_id=case_id, package="accuracy", logical_id=case_id,
                seed_slot=0, seed=seed)
    specs.append(spec)
```

解释：继续使用 worktool 的 `_profile` 和 `case_payload`，因此 case_spec 包含输入生成、cache 生成、layout、dtype 和 CPU golden 所需的全部字段，而不是只有 H/T/seed 的简化字典。

没有改动的部分包括 FP64 公式、旧 WY 反向、FP32 benchmark 框架、beta 模式实现、layout/输出处理以及 `round_bfloat16`。
