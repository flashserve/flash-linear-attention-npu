# KDA / GDN：直接启动修改方案与详设

先读 [接口定义](01-interface.md)。本次将既有 kernel 启动替换为 `<<<>>>`，
复用原 Host tiling、数学子 kernel、工作区规划及公开输出语义。
实施状态和实际验证范围见 [validation.md](validation.md)。

## 1. 四条调度链

| 接口 / issue | 沿用的生产路径 | 直接启动适配 |
| --- | --- | --- |
| KDA fwd / #675 | 原融合核；特性或工作量命中 V2 时 Prepare → FwdH → Finalize | 保留生产 route 的选择依据、模板 key 和输出模式 |
| KDA bwd / #676 | 当前 A2 总接口的 Prepare → Dhu → Finalize；重算时先 Recompute → FwdH | 必须适配当前总接口，不能用历史旧融合核的小样例替代 |
| GDN fwd / #677 | issue 的 BF16/C64/KV128 主路径为 Prepare → FwdH → FwdO | 复用 GVA、norm、sigmoid、保存值和状态方向约定 |
| GDN bwd / #678 | Intra → FwdH → Dhu → Finalize | 保留各阶段布局和公共 gate dtype 转回输入 dtype 的处理 |

物理 kernel 数量保持生产场景已有的融合边界。大融合接口可以提交多阶段计算。
所有泛化结论均须经过完整公开入口测试，单独 stage 成功只证明该实例可运行。

## 2. 实现分层

```mermaid
flowchart TD
    P[原公开 Python 函数与参数整理] --> B{进程后端配置}
    B -->|aclnn| A[原 Stable / ACLNN]
    B -->|direct| D[内部调度与 Tensor 分配]
    D --> H[原生产 Host tiler]
    H --> T[blockDim / key / tiling / workspace]
    T --> C[CANN-only stage C ABI]
    C --> K[原设备函数体的 <<<>>> 启动]
    A --> O[相同公开输出契约]
    K --> O
```

`tiling_api.cpp` 通过 CANN ContextBuilder 建立生产 tiling context；缺失 optional
输入通过 IR instance count 表达，不移动后续逻辑索引。属性保持原顺序和真实类型。
CANN 9.2 的 builder 无 double 重载时，用原八字节 payload 传递原 double 属性。
平台判断使用原生 `GetCurNpuArch`；设备源码仍使用 `__NPU_ARCH__`。
平台实例字符串仅用于 CANN 创建 platform 信息，不参与自建 SoC 字符串路由。

`generate.py` 从明确登记的原设备函数提取入口签名和函数体，包含原 helper，
绑定固定 numeric key 或原模板参数。模板 key 由当前 CANN 编码器生成。
多个架构入口显式登记索引及总数；源码入口数改变时构建失败，防止误取另一个架构。
编译输出包括 ABI envelope/key 检查和 `<<<>>>`；不手写数学算法副本。

`build_bundle.py` 按显式 JSON 列出的 stage/dtype/模板实例编译，生成 manifest 和库 SHA256。
只有所列实例全部编译完成才发布 manifest；当前不是覆盖所有合法参数的完整发布 wheel。
`_direct_runtime.py` 依据 Host 返回的真实 key 精确查 manifest，不用猜测 key 或静默回退。

## 3. 布局、可选输出和缓存

Q/K 头数为 HK，V/g/beta 与状态头数为 HV。保留生产的 head 映射，不能用改变头数
规避 GVA 失败。KDA 反向现有等头数 guard 尚需单独解决；原 ACLNN 不支持的 R>1
不能记为这次同输入对照通过。

GDN 的公开 g/beta/dO 为 token-major；计算链中按生产路径转换成 head-major。
KDA 反向 q/k/v 由 layout 描述，dO/raw_g/beta 固定 token-major，保存缓存为 head-major。
norm 后 q/k 与 rstd 的缓存布局按原契约处理，不能仅由原 layout 再次转置。
packed 的 singleton batch view、尾块和 canonical chunk_indices 保留原序列边界。

状态 `state_v_first` 仅改变存储方向。GDN backward 的 FwdH/Finalize 使用 K-first
状态，Dhu 的外部初态/末态梯度仍遵守原方向。Finalize 的 QKV 梯度与 QKV 同 dtype，标量梯度使用生产链的公共 gate dtype，再转回原 dtype。
KDA forward 12 槽、GDN forward 10 槽、两种 backward 8 槽的 None/别名必须全部核对。
不需要的输出只作原 tiler 所需占位，不对外增加返回项。

## 4. 异步提交与内存

进入原始 launcher 前获取普通 current-stream accessor，确保先前 Torch 转置/拷贝
已提交，避免 raw launch 越过 Torch 的提交队列。tiling 上传后再次确保提交顺序。
输入、输出、tiling、workspace 登记到当前 stream；调用内不等待设备完成。
这保证异步内存生命周期，不等于已经验证多 stream、图捕获或性能收益。

KDA forward 根据原 shape 读取维度，只有实际使用 packed V1 时才创建 head-major 副本；
V2 Prepare 直接消费原布局。GDN backward 的 u 在 FwdH 后释放，w/dvLocal 在 Dhu 后释放。
这些张量在最后消费的 stream 上登记后才结束 Python 引用，保持数学顺序和异步提交顺序。

本次先沿用已有全序列工作区，测量同功能 ACLNN/direct 的峰值增量。
记录调用前已分配量、最大 allocated、实际公开输出和内部临时量，分别报告
M_total、M_temp 以及 delta。按 issue 的“额外 200M”比较同功能、同保存策略下的
direct−ACLNN 峰值增量，绝对临时量另记。当前 allocated 观察包含公开输出，
正式结论仍须细分内部临时量并补充驱动分配，不能将局部口径当作完整显存验收。
若实测超限，再根据占用归因决定 workspace 复用或分窗，保持当前数学顺序。

## 5. 泛化精度与验收

`tests/cann_direct_launch/compare_aclnn.py` 使用原公开 ACLNN 为基准，同输入哈希，
分别克隆输入，完整保存 tensor 和 JSON。反向使用同一批 ACLNN 前向缓存。
比较所有槽的 shape/dtype/None、有限值、误差、别名与输入更新；双方都非有限仍失败。
默认逐位一致，非零容差只能由命令行显式传入，不根据当前差值反推阈值。

| 层次 | 必须覆盖的场景 |
| --- | --- |
| 小规模完整链 | 四个公开函数，保存/重算，开启/关闭可选输出，初态与状态方向 |
| 泛化矩阵 | dense/packed，整块/尾块，BNSD/BSND/NTD/TND，BF16/FP32 gate/beta，R=1…16，norm/sigmoid 支持组合 |
| 目标形状 | F1: B1/HK16/HV32/T11264；V1: B1/HK16/HV32/T65536，保存完整 cu 与 seed |
| 性能 / 内存 | 同功能、相同保存策略，warmup 3 次、采样 10 次；wall/event 中位数仅作观察，正式性能使用 msprof Task Duration；allocated 峰值增量单列 |
| 回归 | 原 ATK/CPU 资产、Example/ST、异步与确定性、A2/A5 分平台验证 |

结果分类为 PASS、MISMATCH、BASELINE_ERROR、DIRECT_ERROR、PREPARE_ERROR。
不支持、未执行和失败分别记录，不能通过筛选输出、修改原范围或放宽原 ATK 门槛变成 PASS。
四个 issue 仍以各自完整要求闭环；未完成的 GVA、平台或性能项继续保持草稿并明确列出。
