# aclnnVdnForward

在 Ascend 910B 上计算视频线性注意力的窗口外读出。数学语义、模型边界和 Python 示例见[算子说明](../README.md)。

## 调用方式

接口声明位于 [aclnn_vdn_forward.h](../op_host/op_api/aclnn_vdn_forward.h)。在当前设备上创建 ND 格式的输入、输出和流。先查询工作区字节数和执行器，再将足够大的设备工作区和执行器传给第二阶段。输入、输出和工作区应保持有效，直至流完成计算。

```cpp
aclnnStatus aclnnVdnForwardGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *beta,
    const aclTensor *bounds, const aclTensor *frameMean, const aclTensor *downWeight,
    const aclTensor *upWeight, const aclTensor *dtBias, const aclTensor *aLog,
    const aclTensor *textKOptional, const aclTensor *textVOptional, const aclTensor *textBetaOptional,
    const aclTensor *kSpatialOptional, const aclTensor *kTemporalOptional,
    const aclTensor *vSpatialOptional, const aclTensor *vTemporalOptional,
    int64_t gridH, int64_t gridW, int64_t frameTile, const aclTensor *out,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnVdnForward(void *workspace, uint64_t workspaceSize,
                            aclOpExecutor *executor, aclrtStream stream);
```

## 参数

F 为 1～1024 帧，H 为 1～64 个本卡头，S 为每帧正整数个 token，D 固定为 128。帧均值宽度 W 为 1～65536，投影文本长度 L 为 0～65536。所有张量均在同一张 NPU 上。除表中注明的视图外，张量均连续。除 aLog 和 textBetaOptional 外，各张量起始地址须 32 字节对齐。

| 参数 | 类型和形状 | 要求 |
| --- | --- | --- |
| q、k、v | BF16 [F,H,S,D] | 底层连续布局为 [F,S,H,D]，保留转置视图的步长 |
| beta | BF16 [F,H,S] | 视频门控权重 |
| bounds | INT64 [F,2] | 设备张量。调用方保证第 i 行满足 0 ≤ lo ≤ i ≤ hi < F。Python 高层接口接收 CPU 张量并检查后上传 |
| frameMean、downWeight、upWeight | 各自可为 FP32 或 BF16 | 依次为 [F,W]、[D,W]、[H×D,D] |
| dtBias、aLog | 各自可为 FP32 或 BF16 | 依次为 [H×D]、[H] |
| textKOptional、textVOptional | BF16 [L,H,D] | 允许带步长的视图。末维连续，头和行互不重叠 |
| textBetaOptional | BF16 [H,L] | sigmoid 后的文本门控权重，可为转置视图 |
| kSpatialOptional、vSpatialOptional | BF16 [H×D,1,5,5] | 空间卷积权重 |
| kTemporalOptional、vTemporalOptional | BF16 [H×D,5] | 时间卷积权重 |
| gridH、gridW | INT64 | 正整数且乘积为 S。关闭卷积时传 1 和 S |
| frameTile | INT64 | 传 0 自动分块，或传 1～1024 内的 2 次幂作为块长上限 |
| out | BF16 [F,H,S,D] | 连续输出，不得与输入重叠 |

L 为 0 时三个文本指针都传 `nullptr`。关闭卷积时四个卷积指针都传 `nullptr`。每组可选张量须一起提供或全部省略。文本视图有效跨度以及含时间卷积相邻帧的单块视频元素数须能用有符号 32 位表示。工作区大小取决于实际分块、头数、帧数、文本长度和设备核数，使用第一阶段返回的 `workspaceSize`。

两个接口成功时返回 `ACLNN_SUCCESS`。调用方应检查两次返回值，第一阶段失败时不得提交第二阶段。
