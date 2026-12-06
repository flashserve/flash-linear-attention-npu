# chunk32 fused backward：L2Norm 实现、完整 diff 与三阶段对照

本文对应当前 mandatory L2Norm + beta sigmoid 版本。chunk32 fused 与前向大融合对齐：**q/k L2Norm 和普通 beta sigmoid 都是必需输入，不再有运行时开关。**

## 1. 当前接口契约

chunk32 fused 必须同时提供：

```text
归一化后的 BF16 q_hat/k_hat
成对的 head-major FP32 q_rstd/k_rstd
raw BF16 beta logits
head-major FP32 beta_eff=sigmoid(raw_beta)
use_beta_sigmoid_in_kernel=true
```

以下 chunk32 调用在 Torch/ACLNN 直接拒绝：

- 无 rstd；
- 只有一个 rstd；
- `use_beta_sigmoid_in_kernel=false`；
- 未传 `beta_eff`；
- 单独 L2Norm 或单独 beta sigmoid。

chunk64 三阶段不继承这些 fused-only 限制。

## 2. 为什么 ReduceSum 后必须广播

arch35 `asc_reduce_sum` 的结果布局是：

```text
dst[0] = sum(src)
dst[i] = 0，i > 0
```

因此，下面的写法只会对第 0 个 lane 应用投影：

```cpp
ReduceSum(dot, product, full);
Mul(product, q, dot, full);
```

整行 L2Norm 必须显式广播：

```cpp
ReduceSum(dot, product, full);
Duplicate(dotBrc, dot, full);
Mul(product, q, dotBrc, full);
```

**三阶段也使用 `dotBrc + Duplicate`，不是不需要广播。** 两边算法一致。

证据卡：

- [asc_reduce_sum](</home/w00982176/cannbot-knowledge/knowledge/ops/ascendc/apis/simd_api/c_api/reg_compute/reg_reduce/asc_reduce_sum.md>)
- [Duplicate](</home/w00982176/cannbot-knowledge/knowledge/ops/ascendc/apis/simd_api/basic_api/reg_vector_compute/data_padding/duplicate.md>)

## 3. L2Norm 数学路径

```text
dotQ = sum_x(dq_hat[x] × q_hat[x])
dq   = (dq_hat - q_hat × dotQ) × q_rstd

dotK = sum_x(dk_hat[x] × k_hat[x])
dk   = (dk_hat - k_hat × dotK) × k_rstd
```

L2Norm 只修改最终 dq/dk，KDA 内部的 dv/db/dg/dA/dBias 继续使用修正前的内部梯度。

## 4. 完整 L2Norm 相关变更

### 4.1 V2 Host：rstd 改为强制输入

文件：`fla/ops/ascendc/kda/chunk_kda_bwd/op_host/op_api/aclnn_chunk_kda_bwd_v2.cpp`

chunk32 `supportedFused` 现在要求：

```cpp
qRstdOptional && kRstdOptional && useBetaSigmoidInKernel && betaEffOptional
```

错误信息同步改为：

```text
fused chunk32 requires saved-cache BNSD B=1, T%64=0, q/k rstd, beta sigmoid and BF16 raw_g/beta
```

不再有 gk 占位逻辑，直接传递：

```cpp
const auto *qRstd = qRstdOptional;
const auto *kRstd = kRstdOptional;
```

因此没有额外 rstd GM workspace，也没有默认无 L2 的 fused 路径。

### 4.2 Torch policy 和 Stable 直接调用同样拒绝

`_kda_policy.py` 新增：

```python
if int(args["chunk_size"]) == 32 and (args["q_rstd"] is None or args["k_rstd"] is None):
    raise ValueError("chunk32 fused backward requires q_rstd and k_rstd")
if int(args["chunk_size"]) == 32 and (
        not optional_bool(args["use_beta_sigmoid_in_kernel"], False) or args.get("beta_eff") is None):
    raise ValueError("chunk32 fused backward requires use_beta_sigmoid_in_kernel=True and beta_eff")
```

`stable_chunk_kda_bwd.cpp` 对绕过 Python policy 的直接 Stable 调用执行相同检查：

```cpp
if (arch35 && chunk_size == 32 && (!q_rstd.has_value() || !k_rstd.has_value())) {
    throw std::runtime_error("chunk32 fused backward requires q_rstd and k_rstd");
}
if (arch35 && chunk_size == 32 && (!use_beta_sigmoid_in_kernel || !beta_eff.has_value())) {
    throw std::runtime_error("chunk32 fused backward requires use_beta_sigmoid_in_kernel=true and beta_eff");
}
```

### 4.3 OpDef：rstd 为 required FP32，beta_eff 为 required FP32

```cpp
this->Input("beta").ParamType(REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
this->Input("q_rstd").ParamType(REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
this->Input("k_rstd").ParamType(REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
```

输入索引保持：

```text
q_rstd = 15
k_rstd = 16
```

以下属性和 tiling 字段已全部删除：

```text
use_beta_sigmoid
use_l2_norm
useBetaSigmoid
useL2Norm
USE_BETA_SIGMOID
USE_L2_NORM
```

由于 L0 的 beta 输入现在固定为 FP32 `beta_eff`，OpDef 不再需要 BF16/FP32 两组 dtype/format 组合。

### 4.4 L0 op-api：只传输入，不传模式标志

签名保留 q/k rstd：

```cpp
const aclTensor *qRstd, const aclTensor *kRstd,
```

但不再有 `useBetaSigmoid` 或 `useL2Norm` 参数：

```cpp
aclOpExecutor *executor, const char *layout = "BNSD");
```

launcher：

```cpp
OP_INPUT(q, k, v, beta, gk, aqk, akk, qg, kg, vNew, h, dO,
         rawG, aLog, dtBias, qRstd, kRstd),
OP_ATTR(layout, scale, chunkSize, static_cast<float>(lowerBound))
```

### 4.5 Kernel entry 和 tiling：删除所有开关

`RunSide` 不再接收或设置 `useBetaSigmoid/useL2Norm`，AIC/AIV context 也不再声明它们。

保留的输入只有：

```cpp
kernel.q_rstd_gm = reinterpret_cast<uint64_t>(qRstd);
kernel.k_rstd_gm = reinterpret_cast<uint64_t>(kRstd);
```

host/kernel tiling struct 均恢复为 seqLen/chunkNum/headNum/scale/lowerBound。

### 4.6 UB：只使用 fin_vec_in 原有尾部空间

```cpp
static constexpr uint32_t FQ_RSTD = 27232;
static constexpr uint32_t FK_RSTD = 27296;
static constexpr uint32_t FV_RSTD_BYTES = 27360;
static_assert(FV_RSTD_BYTES <= 27 * 1024, "rstd must fit the existing fin_vec_in slot");
```

每条 AIV 每个 chunk 读取：

```text
q_rstd：16 × FP32 = 64B
k_rstd：16 × FP32 = 64B
```

已有字段偏移和物理 UB 分配不变。

### 4.7 fin_load_vec：rstd 和 beta_eff 无条件读取

L2 rstd：

```cpp
AscendC::GlobalTensor<float> qRstd, kRstd;
qRstd.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q_rstd_gm) +
                      KdaHead() * seqlen + chunk * 32 + sub * 16);
kRstd.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k_rstd_gm) +
                      KdaHead() * seqlen + chunk * 32 + sub * 16);
AscendC::DataCopy(base[FQ_RSTD].template ReinterpretCast<float>(), qRstd, 16);
AscendC::DataCopy(base[FK_RSTD].template ReinterpretCast<float>(), kRstd, 16);
```

FP32 beta_eff：

```cpp
AscendC::GlobalTensor<float> betaEff;
betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta_gm) +
                        KdaHead() * seqlen + chunk * 32 + sub * 16);
AscendC::DataCopy(base[FB].template ReinterpretCast<float>(), betaEff, 16);
```

没有 `if (useL2Norm)` 或 `if (useBetaSigmoid)`。

### 4.8 fin_intra_x：q L2Norm 始终执行

在原有 FP32 out0/out1 和 dg_x 完成后、BF16 cast 前：

```cpp
auto qRstd = KdaVecPtr<float>(base, FQ_RSTD);
RegTensor<float> dot, broadcast, p0, p1, r;
Mul(p0, out0, q0, full);
Mul(p1, out1, q1, full);
Add(p0, p0, p1, full);
ReduceSum(dot, p0, full);
Duplicate(broadcast, dot, full);
Mul(p0, q0, broadcast, full);
Mul(p1, q1, broadcast, full);
Sub(out0, out0, p0, full);
Sub(out1, out1, p1, full);
DataCopy<float, LoadDist::DIST_BRC_B32>(r, qRstd + row);
Mul(out0, out0, r, full);
Mul(out1, out1, r, full);
```

dg_x 仍使用 L2 修正前的 dqb/X。

### 4.9 fin_intra_z：k L2Norm 始终执行

在 `fin_dk_y + Z` 合并后、BF16 cast 前：

```cpp
auto kRstd = KdaVecPtr<float>(base, FK_RSTD);
RegTensor<float> dot, broadcast, p0, p1, r;
Mul(p0, dk0, k0, full);
Mul(p1, dk1, k1, full);
Add(p0, p0, p1, full);
ReduceSum(dot, p0, full);
Duplicate(broadcast, dot, full);
Mul(p0, k0, broadcast, full);
Mul(p1, k1, broadcast, full);
Sub(dk0, dk0, p0, full);
Sub(dk1, dk1, p1, full);
DataCopy<float, LoadDist::DIST_BRC_B32>(r, kRstd + row);
Mul(dk0, dk0, r, full);
Mul(dk1, dk1, r, full);
```

### 4.10 删除模板分派，不是保留始终为真的模板参数

`fin_intra_x_impl/fin_intra_z_impl` 恢复为：

```cpp
template <int LANE>
```

调用恢复为：

```cpp
fin_intra_x_impl<0>(...);
fin_intra_z_impl<0>(...);
fin_intra_x_impl<1>(...);
fin_intra_z_impl<1>(...);
```

beta 消费的 `dhu_bke_compute_impl/fin_base_vec_impl/fin_intra_y_impl` 同样删除模板 bool 和所有 else 分支。FP32 beta_eff 和 sigmoid 导数始终执行。

Process 调用顺序、get/rls、SyncCV 和物理地址表没有变化。

## 5. 和三阶段的区别

### 相同点

三阶段 `FinalizeStage7VF/FinalizeStage10VF` 与 fused 使用相同公式和主 VF 序列：

```text
Mul → Add → ReduceSum → Duplicate → Mul(q/k, dotBrc)
→ Sub → 乘 rstd → BF16 输出
```

三阶段也明确使用 `dotBrc + Duplicate`，所以不能把性能差异归因于广播。

Torch 侧的 L2 开关语义也相同：backward 没有独立的 `use_qk_l2norm_in_kernel` 参数，都是通过 q/k rstd 是否存在决定 L2Norm。

### 不同点

| 项目 | 三阶段 | chunk32 fused |
|---|---|---|
| chunk | 64 | 32 |
| q 函数 | FinalizeStage7VF | fin_intra_x_impl |
| k 函数 | FinalizeStage10VF | fin_intra_z_impl |
| rstd 广播 | Duplicate | Duplicate |
| 单独 l2norm_bwd | 不需要 | 不需要 |
| fused 输入限制 | 不受 mandatory 组合限制 | rstd + beta_eff 必需 |

MindSpeed 的 Ascend950 Kimi K3 路径在三阶段后单独执行 sigmoid backward；当前 fused 则在 kernel 内完成 sigmoid 导数。

## 6. 广播必要性的实测证据

 fused 临时去掉 Duplicate 时：

| 输出 | max_re_ratio | avg_re_ratio | rmse_ratio |
|---|---:|---:|---:|
| dq | 54.4991 | 97.3604 | 0.145877 |
| dk | 287.668952 | 108.088951 | 0.154989 |

恢复 `ReduceSum + Duplicate` 后：

| 输出 | max_re_ratio | avg_re_ratio | rmse_ratio |
|---|---:|---:|---:|
| dq | 0.002595 | 0.359271 | 0.002206 |
| dk | 0.070753 | 0.380955 | 0.002205 |

这证明直接将 ReduceSum 结果用于整行 Mul 会产生不完整投影。

## 7. 当前验证和性能口径

正式精度集合是 mandatory combined：

- H1/T64；
- H4/T256；
- H4/T8192（`--long`）。

无 L2、无 sigmoid、L2-only 和 sigmoid-only 只做拒绝测试，不再作为支持的精度 case。

公平性能对照为：

```text
chunk64 三阶段（内部 L2Norm）+ 独立 sigmoid backward
vs.
chunk32 fused（内部 L2Norm + sigmoid 导数）
```

同 seed 的原生 chunk32/chunk64 cache、H96/T8192：

| 实现 | Host median | Device median |
|---|---:|---:|
| 三阶段 + 独立 sigmoid | 8194.295 μs | 7471.184 μs |
| fused combined | 5535.365 μs | 4894.667 μs |
| 加速比 | 1.480× | 1.526× |

 fused 的绝对时间更低。增量差异主要来自 chunk 结构、rstd 装载次数和流水关键路径，不是三阶段省掉了广播。
