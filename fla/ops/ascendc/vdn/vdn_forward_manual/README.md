# VDN 视频线性注意力大融合

`fla_npu.ops.vdn.vdn_forward_from_features` 在 Ascend 910B 上发射一个混合 AIC/AIV kernel。输入从视频 Q/K/V、逐帧均值和已投影的文本 K/V、beta 开始。设备计算逐帧衰减 α 和文本初态，完成可选的 K/V 短卷积、特征变换、FP32 Newton–Schulz 求逆、双向扫描、窗口外状态合并和读出。输出为 [F,H,S,128] 的 BF16 张量，后续 RMSNorm、门控和输出投影由模型执行。

## 调用

```python
import torch
import torch_npu
from fla_npu.ops.vdn import vdn_forward_from_features

torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
with torch.inference_mode():
    output = vdn_forward_from_features(
        q, k, v, beta, bounds,
        frame_mean=frame_mean, down_weight=down_weight, up_weight=up_weight,
        dt_bias=dt_bias, a_log=a_log,
        text_k=text_k, text_v=text_v, text_beta=text_beta,
        short_conv={"k": (k_spatial, k_temporal), "v": (v_spatial, v_temporal)},
        frame_size=(height, width),
    )
```

## 输入约束

F 为帧数，H 为本卡头数，S 为每帧 token 数，W 为帧均值宽度，L 为文本长度。支持 1 ≤ F ≤ 1024、1 ≤ H ≤ 64、S ≥ 1、1 ≤ W ≤ 65536、0 ≤ L ≤ 65536。每头 128 维。视频分块及卷积的相邻帧必须满足 32 位索引范围，整次调用还受可用设备内存限制。

| 输入 | 要求 |
| --- | --- |
| q、k、v | BF16 [F,H,S,128]，物理连续布局为 [F,S,H,128]，用 `transpose(1, 2)` 取得视图 |
| beta | 连续 BF16 [F,H,S] |
| bounds | CPU int64 [F,2]，闭区间，每行满足 0 ≤ lo ≤ 当前帧 ≤ hi < F |
| frame_mean、down_weight、up_weight、dt_bias、a_log | 连续 FP32 或 BF16，依次为 [F,W]、[128,W]、[H×128,128]、H×128 个元素、[H] |
| text_k、text_v、text_beta | 三项一起传入或一起省略。BF16 K/V 为 [L,H,128]，最后一维连续。经过 sigmoid 的 beta 为 [L,H] 或 [L,H,1]。省略时使用零初态 |
| short_conv、frame_size | 可一起省略。启用时同时给出 K/V 的连续 BF16 空间权重 [H×128,1,5,5] 和时间权重 [H×128,5]，按 (高,宽) 传入帧尺寸，高×宽=S |
| frame_tile | 默认按工作区预算选择，手动指定时为正的 2 次幂 |

除 bounds 外，输入位于同一张 NPU 卡，使用基础格式。视频张量、卷积权重、帧均值、投影权重、dt_bias 和文本 K/V 的起始地址须 32 字节对齐。文本视图的有效跨度须能用有符号 32 位元素索引表示。需要推理或 no_grad 模式，关闭矩阵乘与卷积的 HF32，支持 PyTorch 确定性开关的两种状态。支持 20 AIC / 40 AIV 和 24 AIC / 48 AIV，暂不支持流捕获。

## 单核调度

- 所有规格由 `dynamic.asc` 一次发射。帧块大小按单个 BF16 特征缓冲区 512 MiB 和单个 FP32 矩阵缓冲区 128 MiB 的目标预算、索引上限及可选的 frame_tile 上限共同决定。分块后均分帧，卷积按需向两侧各多读两帧，递推状态和输出按完整视频保存。
- 空间卷积的 M 分块由网格面积和 L0C 容量计算。当两个输入平面及滤波器无法同时放进 L1 时，在同一 kernel 内用向量核按行分块。Gram 按数据类型、L1 容量及实际尾块选择 K 分块。前端按需使用与本机 CANN 匹配的 tiling，长文本按头分组，长度独立于视频。
- 视频 Newton 缩放使用 S × 33/32 的谱界。S 大于 1024 时保留 FP32 残差修正。不同分块和缩放可能改变 BF16 输出末位。支持确定性执行，不承诺跨版本逐位一致。

## 构建及验证

使用 CANN 8.5 或更新版本的 Ascend 910B 开发环境、CATLASS、PTO、opc 和 LLVM 工具链。按仓库的 wheel 构建流程执行。只指定 `FLA_NPU_OPS=vdn_forward` 时，打包脚本构建基础 OPP 并额外编译一份大融合设备库。已有兼容基础包时可使用仓库的 `build_py --opp-run` 选项。混合筛选中其余算子决定基础 OPP 的范围。

[精度、确定性和性能测试](../../../../../tests/atk/vdn_forward/README.md)
