# FlashKdaCpFwd

## 功能

对连续 CP 切分的 KDA 序列计算本地前向。占有同一条序列的 rank 通过
SHMEM 交换 FP32 仿射摘要，并按逻辑序计算本地真实初态。

## 输入

每 rank 的 Q/K/V、gate、beta、A_log、可选 bias，及由全局序列边界
派生出的本批 CP 描述。Q/K/V 为 BF16，gate 和 beta 可分别为 FP32 或 BF16。

## 输出

本地 token 顺序下的 BF16 attention 输出，和按请求写出的 FP32 末态。
A5 AllGather 路径可以显式保存前向缓存。各槽的顺序与传空规则见接口页。

## 属性

支持 BSND、BNSD、TND 和 NTD。默认 BSND、scale 为 1/sqrt(128)。
使用核内 Q/K L2Norm、SafeSigmoid gate、beta sigmoid 和零全局初态。

## 支持范围

A2/A3 使用 arch22，A5 使用 arch35。当前切分为连续、等长且每个 rank
有 token。支持无跨卡依赖、摘要 AllGather 和按距离倍增的 PTP Scan。
需使用 SHMEM 1.7.0。设备与传输的验收范围见验证记录。

## 已知限制

当前只提供前向执行入口。A2/A3 和 PTP Scan 只支持无缓存输出的前向。
Zigzag 和 NPU 图捕获暂未开放。

## Shape 变量

| 变量 | 含义 |
| --- | --- |
| CP | 同组逻辑 rank 数 |
| HV | 每 rank 输入持有的 value head 数 |
| T_local | 本 rank 的 token 数 |
| S_local | 本 rank 的连续片段数 |
| K、V | head 宽度，当前均为 128 |
| BT | 每 chunk token 数，当前为 32 |

[接口](docs/api.md) · [设计](docs/design.md) · [代码导读](docs/code-review.md) ·
[实卡示例](../../../../../examples/cp/README.md)
