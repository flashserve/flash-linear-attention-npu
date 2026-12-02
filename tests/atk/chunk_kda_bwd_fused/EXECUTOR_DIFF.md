# 通过与失败 Executor 的代码差异

## 1. 对照对象

**PASS：原 PR executor**

```text
executor_chunk_kda_bwd_fused.py + make_golden.py + kda_reference.py
```

**FAIL：worktool A2 派生 executor**

```text
executor_chunk_kda_bwd_A2.py 的 chunk32 修改版
```

两次测试使用完全相同的 fused device object、host/opapi、Stable launcher、公开 V2 wrapper 和 ATK 判据：

```text
max_re_ratio          = 5
avg_re_ratio          = 1.5
root_mean_squared_ratio = 1.5
```

结果：

```text
原 PR executor：       2/2 Pass
worktool 派生 executor：0/2 Pass，dk/dv/dA/dBias 失败
```

因此下面的差异只讨论 **CPU golden/benchmark 的不同**，不是 DUT 不同。

## 2. 总体流程差异

```diff
 # PASS：原 PR
- 用 make_golden.py 生成输入和两组 FP64 文件
- golden_*：未量化 FP64 caches + FP64 backward
- benchmark_*：量化 public caches + FP64 backward
- CPU 按 golden/benchmark 文件选择高低精度角色

 # FAIL：worktool 派生
+ 用 build_inputs 生成 public BF16 caches
+ 高精度：cpu_reference(..., high_precision=True)
+ 低精度：cpu_benchmark(..., high_precision=False)
+ 低精度路径额外执行 FP32 算术和 BF16 stage handoff
```

关键点是：**FAIL 版本不是简单地把 worktool 的 FP64 公式搬过来，还同时改变了低精度 benchmark。**

## 3. forward cache 生成方式

### PASS：先 FP64 生成，再分别处理两组 golden

```python
output, caches, _ = REF['forward'](**values, chunk=chunk, scale=scale,
                                  lower_bound=args.lower_bound)
grads = REF['backward'](do, caches, values['a_log'], values['dt_bias'],
                        scale=scale, lower_bound=args.lower_bound)

quantized = [
    {name: (fp32_roundtrip(value) if name == 'gk' else bf16_roundtrip(value))
     for name, value in cache.items()}
    for cache in caches
]
benchmark = REF['backward'](do, quantized, values['a_log'], values['dt_bias'],
                            scale=scale, lower_bound=args.lower_bound)
```

含义：

- `golden` 使用未量化的 FP64 forward caches；
- `benchmark` 使用量化后的 public caches；
- 两者的 backward 都保持 FP64 数学计算。

### FAIL：直接按 worktool 的 public cache 路径生成

```python
cache_dtype = torch.float64 if exact_caches else torch.bfloat16
calc_dtype = torch.float64 if exact_caches else torch.float32

inverse = inverse.to(cache_dtype).to(calc_dtype)
w = (inverse @ (beta[:, None] * k * cumulative.exp())).to(cache_dtype).to(calc_dtype)
qg = (q * cumulative.exp()).to(cache_dtype).to(calc_dtype)
kg = (k * (cumulative[-1] - cumulative).exp()).to(cache_dtype).to(calc_dtype)
```

含义：

- 普通 case 先用 FP32 计算 forward；
- saved caches 落成 BF16 后再做 FP64 或 FP32 backward；
- 与原 `golden` 的未量化 FP64 cache 起点不同。

这会影响误差基线，不能只看最终输出名称相同就认为同口径。

## 4. 低精度 Dhu benchmark 的差异

### PASS：量化 caches 后直接做 FP64 backward

```python
benchmark = REF['backward'](do, quantized, values['a_log'], values['dt_bias'],
                            scale=scale, lower_bound=args.lower_bound)
```

这里没有逐步模拟 worktool 的 BF16 stage。

### FAIL：增加 worktool 的 BF16 stage

```python
dvlocal = bf(aq.T @ do)
dh = bf(state)
dvstate = bf(x['kg'][ix].float() @ dh)
ds = bf(dvlocal + dvstate)
qg_scaled = bf(x['qg'][ix].float() * spec['scale'])
termq = bf(qg_scaled.T @ do)
termw = bf(x['w'][ix].float().T @ ds)
state = state * decay[:, None] + termq - termw
```

差异包括：

- `aq.T@dO` 后先转 BF16；
- state 先转 BF16；
- `kg@dh` 后转 BF16；
- dvScan 再转 BF16；
- qgScaled 和 termQ 也分别转 BF16；
- 最后才更新 state。

这些操作定义了另一套中间舍入位置，与当前 fused kernel 的实际实现不必一致。

## 5. qgScaled 的处理差异

### PASS：DUT 和 benchmark 分开处理

DUT 使用：

```python
inputs['qg_scaled'] = bf16_roundtrip(
    np.float32(scale) * bf16_roundtrip(inputs['qg']))
```

而独立 NumPy backward 仍用未缩放 qg 和 W 推导数学梯度。

### FAIL：worktool 低精度 Dhu 也模拟 qgScaled

```diff
-termq = bf(x['qg'][ix].float().T @ do)
+qg_scaled = bf(x['qg'][ix].float() * spec['scale'])
+termq = bf(qg_scaled.T @ do)

-state = state*decay[:,None] + (termq*spec['scale'] - termw)
+state = state*decay[:,None] + termq - termw
```

这部分本身是为了与 DUT 的 qgScaled 输入契约对齐，但它同时改变了 benchmark 的舍入位置。它不是导致差异的唯一因素，不能单独据此判断 DUT 错误。

## 6. 输出舍入与文件格式

### PASS

```python
# 高低精度结果先写 float32 文件
np.asarray(array, dtype=np.float32).tofile(path)

# 高精度角色读取后转 FP64
# 低精度角色读取后转 BF16（dq/dk/dv/db/dg）
```

### FAIL

```python
# worktool 还使用直接 FP64→BF16 的 round_bfloat16
_, exponent = torch.frexp(value)
step = (exponent - 8).clamp(min=-133)
rounded = torch.ldexp(torch.ldexp(value, -step).round(), step)
return rounded.bfloat16()
```

这不仅影响 dtype，也影响接近 BF16 midpoint 的值。输出 dtype、文件格式和中间舍入都不是同一套规则。

## 7. case_spec 的差异不是失败根因

PASS 的 case_spec 只冻结：

```python
CASE_SPECS = {
    0: {'case_id': 0, 'H': 4, 'T': 256, 'seed': 2026102836},
    1: {'case_id': 1, 'H': 4, 'T': 8192, 'seed': 2026102837},
}
```

FAIL 版本使用 worktool 的完整 `_profile` 字段。字段多少不同，但两次 DUT 的数学输入、seed、H/T 和 fused object 相同，因此 **case_spec 形式不是失败根因**。真正变化的是 golden 的数学和精度模型。

## 8. xlsx 中的实际失败项

### T256

| 输出 | 关键失败指标 | 判据 |
|---|---:|---:|
| dk（output_1） | 小值域错误比例 `53.0` | 应 ≤ 2 |
| dv（output_2） | 小值域错误比例 `2.9677` | 应 ≤ 2 |
| dA（output_5） | 平均相对误差比例 `9.0552` | 应 ≤ 1.5 |
| dBias（output_6） | 平均相对误差比例 `1.6599` | 应 ≤ 1.5 |

### T8192

| 输出 | 关键失败指标 | 判据 |
|---|---:|---:|
| dk（output_1） | 小值域错误比例 `1315.0` | 应 ≤ 2 |
| dv（output_2） | 小值域错误比例 `2.3367` | 应 ≤ 2 |
| dA（output_5） | 平均相对误差比例 `1.7987` | 应 ≤ 1.5 |

这些误差本身较小，但 worktool benchmark 的小值域错误数和相对误差比例更大，因此失败表现为“很多小误差超标”，不是所有输出完全错位。

## 9. 正确结论与不能得出的结论

可以确定：

- fused kernel 能执行公开 V2，并通过原 PR executor 的两个 case；
- worktool 派生 benchmark 与原 fused benchmark 不是同精度口径；
- 失败来自 golden/benchmark 的舍入模型，而不是 executor 的 case_spec 形式或 DUT 启动失败。

不能确定：

- worktool 的原公开 V2 kernel 一定比 fused 更精确；
- 原 golden 通过就等价于满足 worktool 的同精度标杆；
- 可以仅靠更换 golden 来宣称精度问题已经消失。

若验收目标固定为 worktool benchmark，则必须继续分析 fused 的 dk/dv/dA/dBias 误差，并评估恢复 P 的 high/residual 或增加 FP32 P 路径的成本，而不是用另一套 golden 掩盖未通过项。
