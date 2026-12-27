# chunk32 fused backward：L2Norm 实现

本文对应当前 mandatory L2Norm + beta sigmoid 版本。chunk32 fused 与前向大融合对齐：**q/k L2Norm 和普通 beta sigmoid 都是必需输入，不再有运行时开关。**

## 1. 当前接口契约

chunk32 fused 必须同时提供：

```text
归一化后的 BF16 q_hat/k_hat
成对的 head-major FP32 q_rstd/k_rstd
raw BF16 或 FP32 beta logits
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
