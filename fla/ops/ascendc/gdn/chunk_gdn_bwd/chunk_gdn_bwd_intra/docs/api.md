# ChunkGdnBwdIntra API

[设计文档](design.md) |
[ATK 测试](../../../../../../../tests/atk/chunk_gdn_bwd_intra/README.md)

## 功能

`ChunkGdnBwdIntra` 融合以下两个设备调用，并按固定顺序返回 `w`、`u` 和
`dv_local`：

```text
recompute_w_u_fwd(k, v, beta, A, g, cu_seqlens) -> w, u
chunk_bwd_dv_local(q, k, d_o, g, scale, cu_seqlens, chunk_size) -> dv_local
```

两条计算支路没有结果依赖；算子只定义融合后的输入、属性、输出和数值语义，Stage、
workspace 与同步方案见[设计文档](design.md)。

## Python

```python
from fla_npu.ops.ascendc import chunk_gdn_bwd_intra

w, u, dv_local = chunk_gdn_bwd_intra(
    q,
    k,
    v,
    g,
    beta,
    A,
    d_o,
    scale,
    chunk_size,
    *,
    cu_seqlens=None,
    chunk_indices=None,
    use_exp2=True,
)
```

私有接口支持连续 BNSD 布局，返回顺序固定为 `(w, u, dv_local)`。

## OpDef

```text
OpDef: ChunkGdnBwdIntra
Inputs:
  q, k, v, g, beta, A, d_o                  REQUIRED
  cu_seqlens, chunk_indices                  OPTIONAL, value-dependent INT64 Tensor
Attrs:
  scale                                      REQUIRED float
  chunk_size                                 REQUIRED int
  use_exp2                                   OPTIONAL bool = true
Outputs:
  w, u, dv_local                             REQUIRED
```

## aclnn

```cpp
ACLNN_API aclnnStatus aclnnChunkGdnBwdIntraGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *a,
    const aclTensor *dO,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    double scale,
    int64_t chunkSize,
    bool useExp2,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *dvLocalOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnChunkGdnBwdIntra(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## L0

```cpp
namespace l0op {
const std::array<const aclTensor *, 3> ChunkGdnBwdIntra(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *a,
    const aclTensor *dO,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    double scale,
    int64_t chunkSize,
    bool useExp2,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *dvLocalOut,
    aclOpExecutor *executor);
}
```

## 输入与输出

| 名称 | 输入/输出 | dtype | shape |
| --- | --- | --- | --- |
| `q` | 输入 | FP16/BF16 | `[B,HK,T,K]` |
| `k` | 输入 | 与 `q` 相同 | `[B,HK,T,K]` |
| `v` | 输入 | 与 `q` 相同 | `[B,HV,T,V]` |
| `g` | 输入 | BF16/FP32 | `[B,HV,T]` |
| `beta` | 输入 | BF16/FP32 | `[B,HV,T]` |
| `A` | 输入 | 与 `q` 相同 | `[B,HV,T,chunk_size]` |
| `d_o` | 输入 | 与 `q` 相同 | `[B,HV,T,V]` |
| `cu_seqlens` | 可选输入 | INT64 | `[Seq+1]` |
| `chunk_indices` | 可选输入 | INT64 | `[Nchunk,2]` |
| `w` | 输出 | 与 `q` 相同 | `[B,HV,T,K]` |
| `u` | 输出 | 与 `q` 相同 | `[B,HV,T,V]` |
| `dv_local` | 输出 | 与 `q` 相同 | `[B,HV,T,V]` |

`q/k/v/A/d_o` 使用同一主 dtype；`g` 与 `beta` 可以分别选择 BF16 或 FP32，均不支持
FP16。当前版本固定 `K=V=128`、`chunk_size=64`，要求 `HV % HK == 0`。
以下范围适用于独立 Intra 入口，`G=HV/HK`：

| 平台 | GVA 比例 | 主输入 dtype |
| --- | --- | --- |
| A2/A3（DAV_2201 / arch22） | `1~16` | BF16 或 FP16 |
| A5（DAV_3510 / arch35） | `1~4` | BF16 或 FP16 |
| A5（DAV_3510 / arch35） | `5~16` | 仅 BF16 |
| A6（DAV_9201 / arch92） | `1~4` | BF16 或 FP16 |

独立 Intra 的支持范围不等同于完整反向父链的准入范围。完整
[`chunk_gated_delta_rule_bwd`](../../chunk_gated_delta_rule_bwd/README.md#支持范围)
在 A2/A3 与 A5 上均准入 `G=1~16`；调用父链时还须满足其余组合约束。

## 支持范围

```text
SoC                 A2 / Ascend 910B、A3 / Ascend 910C（ascend910_93）、A5 / Ascend 950、A6 / Ascend 960DT（ascend960dt）
layout              BNSD [B,H,T,D]
B/HK/HV/T           正整数
K/V                 固定为 128/128
chunk_size          固定为 64
G=HV/HK             A2/A3（DAV_2201）：1~16；A5：1~16（G>4 仅 BF16 主输入）；A6：1~4
```

A2 与 A3（Ascend 910C，`ascend910_93`）同走 arch22（`DAV_2201`）路径，GVA 支持范围一致。
A2/A3 上 `G>4` 的取值不再实例化新的编译期模板，而是统一落入 `G_KEY=0` 的运行时 G
实例：host tiling 把实际比例写入 `tilingData.groupSize`，kernel 在每个 work 的
head 级循环中按该值完成 `hv -> hk` 映射、Score leader 判定与 k 预取门控；`G<=4`
仍走原编译期模板实例。A5 上 `G>4` 统一选择 `G_KEY=5`，主输入必须为 BF16。
A6 继续使用 `G_KEY=1~4` 的编译期模板，并在 Host 校验阶段拒绝 `G>4`。

定长场景支持任意正 `B`；变长场景使用 `B=1` 的输入容器，由 `cu_seqlens` 描述多个
sequence 的边界。所有输出保持输入的 BNSD 逻辑排布。

## 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `scale` | float | 无，必传 | 直接参与 `dv_local` 支路计算 |
| `chunk_size` | int | 无，必传 | 当前版本必须为 64 |
| `use_exp2` | bool | `true` | `true` 使用 `exp2`，`false` 使用 `exp` |

## 定长与变长

- 定长场景：`cu_seqlens=None` 且 `chunk_indices=None`，每个 batch 独立按
  `ceil(T/chunk_size)` 个 chunk 处理。
- 变长场景：`cu_seqlens` 和 `chunk_indices` 必须同时提供；输入容器 `B=1`。
  `cu_seqlens` 从 0 开始、以物理 token 总数结束并单调不减；`chunk_indices` 每行是
  `(sequence_index, local_chunk_index)`，且不能超出对应 sequence 的 chunk 范围。
  A5 上 `G>4` 的独立 ACLNN 入口要求 `chunk_indices` 完整且唯一地列出所有非空序列的 chunk，
  允许调整 pair 顺序。缺块返回 `ACLNN_ERR_PARAM_INVALID`，报错包含实际和预期的 pair 数。
- 尾 chunk 只计算有效 token；输出仍按原输入的 `T` 维写回。

对变长 pair `(seq, lc)`：

```text
base = cu_seqlens[seq] + lc * chunk_size
M    = min(chunk_size, cu_seqlens[seq+1] - base)
```

物理 token 范围为 `[0,cu_seqlens[-1])`。`M=0` 不生成有效计算；尾 chunk 只使用前
`M` 行/列，输出按原 tensor stride 写回。

输入的 dtype、shape、布局、属性或变长元数据不满足上述契约时，接口在执行 kernel 前
返回参数错误。


## 输出约束

- 输出张量不支持非连续（带 stride/offset），调用方需保证输出连续。
