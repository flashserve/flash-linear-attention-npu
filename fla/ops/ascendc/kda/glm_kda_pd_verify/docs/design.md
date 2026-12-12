# GlmKdaPdVerify Ascend 950PR&950DT系列产品设计总览

接口与完整范围：[docs/api.md](api.md)。唯一 CPU 标杆：`reference/reference.py`。模板数量：2。划分版本 plan-v2；基于 02 原模型对齐证据和用户短窗探针草案完成语义核对，程序准出记录由 workflow 保存。

## 1. 模板划分依据

| 分支/组合 | Stage 与计算依赖 | 任务划分 | 数据与空间 | 流水与同步 | 归属模板及合并/拆分依据 |
|---|---|---|---|---|---|
| FP32 checkpoint | S0 探针→S1 矩阵乘→S2 前代门控 | 同一请求的 CG=2 个 head 组成单元，两个 AIV 各独占一个完整head | 每探针一行 FP32，16行；直接 FP32 乘积 | 双代槽、双 AIV ready/free，S2 RMS在所属AIV本地完成 | T01；数据组织无 high/low 对，结果合并及 Cube 格式与 T02 不同 |
| BF16 checkpoint | 相同三级依赖，S2 合并高低两份乘积 | 同一 CG 映射，B 和长度改变单元数 | 每探针 high/low 两行 BF16，32行；FP32 累加 | 同一双代槽协议，结果物理容量不同 | T02；high/low 中间组织和恢复结构独立，不能只改变 dtype |

H固定96，B限定1–16。B1有48单元，B12有576单元，B16有768单元。每单元固定在同一 AIC 和其两个 AIV 上，任务 i+n*A 不跨核迁移。第 n+2 代首次复用 n 的槽；Cube 探针读取、Vector 前代/门控和所有写回完成后才复用。0长度、空页保持配对通知但不读状态页。均衡分派使B1使用24个AIC、每核2代；B12/B16使用32个AIC、每核18/24代。

## 2. 模板与支持范围

| 模板 ID | 支持范围与选择条件 | 方案特点 | 完整设计 |
|---|---|---|---|
| T01 | checkpoint FP32，其余全部合法 shape/stride/属性 | FP32 16行探针，关闭 HF32，checkpoint 不降精度 | [T01](design/T01.md) |
| T02 | checkpoint BF16，其余全部合法 shape/stride/属性 | BF16 high/low 32行探针，不展开整个页池 | [T02](design/T02.md) |

## 3. 模板选择与覆盖

选择规则：先验证 17 张量静态契约与属性，再按 checkpoint.dtype 唯一分支。

```text
validate H == 96, 1 <= B <= 16, shape, dtype, same device, positive non-overlapping outer strides, capacity arithmetic
if checkpoint.dtype == FP32: select T01
else if checkpoint.dtype == BF16: select T02
else: raise input error
if C == 0: selected template returns zero capacity-shaped output without a device task
```

完整覆盖依据：checkpoint 只有这两种合法 dtype；两模板均支持 1<=B<=16、P>=1、R>=B、T<=C、每请求 L=0..6、页0、末维连续、外层可非连续的六个历史/状态/记录张量、两种 gamma dtype、合法属性全域。动态元数据由设备消费，调用方保证其合法性。
唯一选择依据：FP32 与 BF16 dtype 互斥且穷尽，B1–16 的性能必测身份不作为分支条件。
边界行为：合法 B 下的空 C 先静态校验后返零；短窗、空页与容量尾部保留 guard；无效 shape/device/stride/属性在启动前拒绝；不在 Host 读回动态页号。

## 4. 划分变更与影响范围

本轮按用户指示将普通 PD 接口从 H64 替换为固定 H96，合法 Batch 收敛为1–16；
Python、ACLNN和模型适配选择器共同执行范围检查，B0/B17及H64不进入设备路径。
保持17张量签名、dtype分支、数学公式、三处BF16观察点、状态副作用和Stage同步协议。
T01/T02分别复用已实测H96全head kernel；CPU标杆仅调整head维数并重新校准。
旧H64 fallback不再构建或保留，避免错误选择。2026-12-11已完成H96正式构建、新增范围校验与模型接入的硬件验证，并补采全部32组原生性能；
Triton沿用同卡同fixture的已测H96基线，原始五次样本及新构建身份见验收记录。
原H64六阶段记录属于历史版本；本轮修改的接口、标杆、方案、实现、测试和性能依据在本PR对应文档归档。

布局扩展：见 [非连续实现约定](noncontiguous.md)。kernel 新增 checkpoint V stride 和四份记录各自的请求/head/时间 stride；不改变计算、两种 dtype 模板及同步协议。
