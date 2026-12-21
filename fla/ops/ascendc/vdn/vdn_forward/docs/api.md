# VDN 前向接口

`fla_npu.ops.vdn.vdn_forward_from_features` 根据视频投影、逐帧均值和可选的文本投影，计算每帧窗口外的读出。返回连续 BF16 张量 `[F,H,S,128]`。支持的目标设备为 Ascend 910B 和 910C。计算流程见[设计文档](design.md)。

## 模型入口

```python
vdn_forward_from_features(
    q, k, v, beta, bounds, *, frame_mean, down_weight, up_weight, dt_bias, a_log,
    text_k=None, text_v=None, text_beta=None, short_conv=None, frame_size=None,
    frame_tile=None, value_first=False,
)
```

## 输入约束

F 为帧数，H 为本卡头数，S 为每帧 token 数，W 为帧均值宽度，L 为文本长度。支持 1 ≤ F ≤ 1024、1 ≤ H ≤ 64、S ≥ 1、1 ≤ W ≤ 65536、0 ≤ L ≤ 65536。每头 128 维。视频分块及卷积的相邻帧必须满足 32 位索引范围，整次调用还受可用设备内存限制。

| 输入 | 要求 |
| --- | --- |
| q、k、v | BF16 [F,H,S,128]，物理连续布局为 [F,S,H,128]，用 `transpose(1, 2)` 取得视图 |
| beta | 连续 BF16 [F,H,S] |
| bounds | CPU int64 [F,2]，每行是读出时排除的闭区间，满足 0 ≤ lo ≤ 当前帧 ≤ hi < F |
| frame_mean、down_weight、up_weight、dt_bias、a_log | 连续 FP32 或 BF16，依次为 [F,W]、[128,W]、[H×128,128]、H×128 个元素、[H] |
| text_k、text_v、text_beta | 三项一起传入或一起省略。BF16 K/V 为 [L,H,128]，最后一维连续。经过 sigmoid 的 BF16 beta 为 [L,H] 或 [L,H,1]。省略或 L=0 时使用零初态 |
| short_conv、frame_size | 可一起省略。启用时同时给出 K/V 的连续 BF16 空间权重 [H×128,1,5,5] 和时间权重 [H×128,5]，按 (高,宽) 传入帧尺寸。只要传入 frame_size，就要求两维均为正整数且高×宽=S |
| `frame_tile=None` | 每个帧块的帧数上限，手动指定时为正的 2 次幂。默认自动选择，支持非整块尾帧 |
| `value_first=False` | 兼容参数，取值不影响计算和输出布局 |

除 bounds 外，输入位于同一张 NPU 卡，使用基础格式。视频张量、卷积权重、帧均值、投影权重、dt_bias 和文本 K/V 的起始地址须 32 字节对齐。文本视图的有效跨度须能用有符号 32 位元素索引表示。需要推理或 no_grad 模式，关闭矩阵乘与卷积的 HF32，支持 PyTorch 确定性开关的两种状态。暂不支持流捕获。输入超出支持范围时显式报错。

## 调用示例

```python
import torch
import torch_npu
from fla_npu.ops.vdn import vdn_forward_from_features

torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
with torch.inference_mode():
    # q_packed、k_packed、v_packed 各为连续的 BF16 [F,S,H,128]。
    q = q_packed.transpose(1, 2)
    k = k_packed.transpose(1, 2)
    v = v_packed.transpose(1, 2)
    output = vdn_forward_from_features(
        q, k, v, beta, bounds,
        frame_mean=frame_mean, down_weight=down_weight, up_weight=up_weight,
        dt_bias=dt_bias, a_log=a_log,
        text_k=text_k, text_v=text_v, text_beta=text_beta,
        short_conv={"k": (k_spatial, k_temporal), "v": (v_spatial, v_temporal)},
        frame_size=(height, width),
    )
```

前五项之后的参数均为关键字参数。省略 `text_k`、`text_v` 和 `text_beta` 即可使用零初态。省略 `short_conv` 和 `frame_size` 即可关闭短卷积。

## Ascend C 入口

`fla_npu.ops.ascendc.npu_vdn_forward` 接收同一张 NPU 上的张量。模型入口负责校验窗口值、上传窗口边界、整理文本 beta 和拆分卷积参数。直接调用时由调用方保证窗口的取值合法。

```python
npu_vdn_forward(
    q, k, v, beta, bounds, frame_mean, down_weight, up_weight, dt_bias, a_log,
    text_k=None, text_v=None, text_beta=None,
    k_spatial=None, k_temporal=None, v_spatial=None, v_temporal=None,
    *, grid_h, grid_w, frame_tile=0,
)
```

其余输入与模型入口相同。下表列出了需要调用方整理的参数。

| 参数 | 约束 |
| --- | --- |
| `bounds` | 连续 INT64 设备张量 [F,2] |
| `dt_bias` | 连续的一维张量 [H×128] |
| `text_k, text_v, text_beta` | K、V 为 [L,H,128]，beta 为 [H,L]，允许转置视图。L=0 时三者均传 None |
| `k_spatial, k_temporal, v_spatial, v_temporal` | 按 K 空间、K 时间、V 空间、V 时间的顺序传入四个权重。关闭卷积时全部传 None |
| `grid_h, grid_w` | 两者为正且乘积等于 S。关闭卷积时可传 1、S |
| `frame_tile` | 0 表示自动选择，或指定 1～1024 内的 2 次幂作为上限 |

## 设备接口与布局

Stable ABI 校验 17 个张量参数的设备、类型、地址范围和可选组完整性。视频 Q/K/V 在两层 Python 接口均为模型使用的 [F,H,S,128] 视图。适配器校验物理步长后，仅在描述符中恢复 [F,S,H,128]，将切片偏移计入起始地址，使 Inner 接口的 `view_shape` 和 `storage_shape` 一致。此操作不搬运视频数据。连续输入和输出也使用与视图相同的存储形状。对于带间隔的文本切片，保留实际步长、偏移及底层存储范围。

构建时由算子原型生成 `aclnnInnerVdnForwardGetWorkspaceSize` 和 `aclnnInnerVdnForward`。适配器依次查询工作区和执行器、分配工作区、在当前流发射一次计算。输入不符合接口约束时调用报错。
