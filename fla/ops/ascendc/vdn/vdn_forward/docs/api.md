# VdnForward API

## Python

```python
import torch
import torch_npu
from fla_npu.ops.ascendc import vdn_forward

torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
with torch.inference_mode():
    out = vdn_forward(
        q,
        k,
        v,
        beta,
        bounds_npu,
        frame_mean,
        down_weight,
        up_weight,
        dt_bias,
        a_log,
        text_k=None,
        text_v=None,
        text_beta=None,
        k_spatial=None,
        k_temporal=None,
        v_spatial=None,
        v_temporal=None,
        grid_h=1,
        grid_w=q.shape[2],
        frame_tile=0,
    )
```

`vdn_forward` 与 `npu_vdn_forward` 为同一入口，经 Stable-ABI 适配层调用
`aclnnInnerVdnForward`。上例省略文本初态和短卷积，直接使用模型提供的 Q/K/V 视图。
算子计算逐帧衰减、可选文本初态和 K/V 短卷积，完成双向状态扫描和窗口外读出。
窗口内注意力、后续 RMSNorm、门控和输出投影由调用方完成。

### 模型入口

`fla_npu.ops.vdn` 也导出同一个 `vdn_forward_from_features` 函数。

```python
from fla_npu.ops.ascendc import vdn_forward_from_features

with torch.inference_mode():
    out = vdn_forward_from_features(
        q,
        k,
        v,
        beta,
        bounds,
        frame_mean=frame_mean,
        down_weight=down_weight,
        up_weight=up_weight,
        dt_bias=dt_bias,
        a_log=a_log,
        text_k=text_k,
        text_v=text_v,
        text_beta=text_beta,
        short_conv={"k": (k_spatial, k_temporal), "v": (v_spatial, v_temporal)},
        frame_size=(height, width),
        frame_tile=None,
        value_first=False,
    )
```

模型入口的前五项之后均为关键字参数。该入口检查 CPU 上的窗口边界后上传到当前 NPU，
将 `dt_bias` 展平，整理文本 beta 的视图并拆分卷积权重，再调用 `npu_vdn_forward`。
两种入口共用同一个设备算子。推理时使用 `torch.inference_mode()` 或 `torch.no_grad()`，
关闭 matmul 和 conv 的 HF32。模型入口不支持流捕获。

## 支持平台

A2（Ascend 910B，`ascend910b`）和 A3（Ascend 910C，`ascend910_93`）共用
`arch22` 实现。一次混合 AIC/AIV kernel 完成全部计算。Host 根据运行时平台信息
确定可用混合核组数、分块和 workspace。设备精度、性能和内存检测结果按实际测试平台记录。

## aclnn

以下接口由 OPP 构建时按 `VdnForward` 原型生成，供 Stable-ABI 适配层调用。

```cpp
aclnnStatus aclnnInnerVdnForwardGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *beta, const aclTensor *bounds,
    const aclTensor *frameMean, const aclTensor *downWeight,
    const aclTensor *upWeight, const aclTensor *dtBias,
    const aclTensor *aLog,
    const aclTensor *textKOptional, const aclTensor *textVOptional,
    const aclTensor *textBetaOptional,
    const aclTensor *kSpatialOptional, const aclTensor *kTemporalOptional,
    const aclTensor *vSpatialOptional, const aclTensor *vTemporalOptional,
    int64_t gridH, int64_t gridW, int64_t frameTile,
    const aclTensor *out,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnInnerVdnForward(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

## 输入

`F` 为帧数，`H` 为本卡头数，`S` 为每帧 token 数，`D` 为单头维度，
`W` 为帧均值宽度，`L` 为投影后的文本长度。下表列出 Python 直接入口的参数。

| 参数 | dtype | Shape 与约束 |
| --- | --- | --- |
| `q`, `k`, `v` | BF16 | `[F,H,S,D]`，视频投影视图，底层连续布局为 `[F,S,H,D]` |
| `beta` | BF16 | `[F,H,S]`，视频更新权重 |
| `bounds` | INT64 | `[F,2]`，每行给出读出时排除的闭区间 `[lo,hi]` |
| `frame_mean` | BF16 或 FP32 | `[F,W]`，已计算的逐帧均值 |
| `down_weight` | BF16 或 FP32 | `[D,W]`，降维投影权重 |
| `up_weight` | BF16 或 FP32 | `[H*D,D]`，升维投影权重 |
| `dt_bias` | BF16 或 FP32 | `[H*D]`，升维投影偏置 |
| `a_log` | BF16 或 FP32 | `[H]`，每头衰减率的对数 |
| `text_k`, `text_v` | BF16 | 可空，`[L,H,D]`，已投影的文本 K/V，末维连续 |
| `text_beta` | BF16 | 可空，`[H,L]`，sigmoid 后的文本权重 |
| `k_spatial`, `v_spatial` | BF16 | 可空，`[H*D,1,5,5]`，逐通道空间卷积权重 |
| `k_temporal`, `v_temporal` | BF16 | 可空，`[H*D,5]`，逐通道时间卷积权重 |

| 平台 | F | H | S | D | W | L |
| --- | --- | --- | --- | --- | --- | --- |
| A2 / A3 | 1 到 1024 | 1 到 64 | 正整数 | 128 | 1 到 65536 | 0 到 65536 |

`L` 独立于 `F*S`。五个帧衰减输入各自选择 dtype，支持全部 32 种组合。
视频单块及其卷积相邻帧的元素数须能用有符号 32 位索引表示。整次调用还受可用设备内存限制。
分块条件和各段大小见[设计说明](design.md)。

直接入口的全部输入位于同一张 NPU 上，使用基础格式。除 Q/K/V 和允许带步长的文本视图外，
输入均连续。除 `a_log` 和 `text_beta` 外，各设备输入的有效起始地址须 32 字节对齐。
两种 Python 入口均按 `[F,H,S,D]` 访问视频视图。Stable 适配层校验步长后将切片偏移计入
起始地址，使用 `[F,S,H,D]` 作为 Inner 的 `view_shape` 和 `storage_shape`，不复制 Q/K/V。

文本三项须同时提供或同时省略，省略时双向扫描都从零状态开始。文本 K/V 的头与行不可重叠。
文本视图各非单例轴的步长须为正，有效跨度 `1 + Σ((size[i]-1)*stride[i])` 不超过
`INT32_MAX` 个元素。带间隔的切片保留真实步长和存储范围。卷积的四项权重同样须成组提供，
省略时直接处理投影后的 K/V。文本和卷积可独立启用。

模型入口的参数与直接入口有以下差异。

| 参数 | dtype | Shape 与约束 |
| --- | --- | --- |
| `bounds` | CPU INT64 | `[F,2]`，第 i 行满足 `0 ≤ lo ≤ i ≤ hi < F`。直接入口接收 NPU 张量，由调用方保证取值合法 |
| `dt_bias` | BF16 或 FP32 | 连续，元素数为 `H*D` |
| `text_beta` | BF16 | `[L,H]` 或 `[L,H,1]`。当 `L=0` 时，模型入口将三个文本参数均置为 `None` |
| `short_conv` | BF16 权重字典 | 默认 `None`。启用时 `"k"`、`"v"` 各对应一对空间、时间权重 |

## 属性

| 属性 | 默认值 | 约束 |
| --- | --- | --- |
| `grid_h`, `grid_w` | 直接入口必传 | 正整数，高和宽的乘积等于 `S`。不使用卷积时可传 `1` 和 `S` |
| `frame_tile` | 直接入口 `0` | `0` 表示自动分块，或指定 1 到 1024 内的 2 次幂作为块长上限 |
| `frame_size` | 模型入口 `None` | 启用卷积时必传，按 `(height, width)` 排列。传入时要求两维均为正整数且乘积等于 `S` |
| `frame_tile` | 模型入口 `None` | 自动分块，或指定正的 2 次幂。传给直接入口的上限不超过 1024 |
| `value_first` | 模型入口 `False` | 兼容参数，取值不影响计算和输出布局 |

## 输出

| 输出 | dtype | Shape |
| --- | --- | --- |
| `out` | BF16 | `[F,H,S,D]` |

### 输出存储关系

Stable-ABI 适配层分配独立连续的 `out`。输出的 H 轴在 S 轴之前，最后一维连续。
算子不修改输入，不向模型返回中间状态。工作区按本次 `GetWorkspaceSize` 返回的字节数申请。

## 返回码

| 返回码 | 触发条件 |
| --- | --- |
| `ACLNN_SUCCESS` | workspace 查询成功或在当前流提交执行成功 |
| `ACLNN_ERR_PARAM_NULLPTR` | 生成接口在查询时检测到必传输入、输出或 executor 指针为空 |
| 其他非零 `aclnnStatus` | 由运行时返回，包含算子匹配、tiling 或执行失败 |

Python 参数检查失败时抛出异常。若 workspace 查询失败，适配层不提交设备计算。
