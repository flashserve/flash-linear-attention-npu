# chunk_kda_bwd_finalize GVA：多 AIC 实现与复验

本文记录早期 arch22 版本在 A2（Ascend910B3）的验证。A2 后续验证见
[复验记录](REVIEW_FIX_VALIDATION_20261212.md)，当前 A5/A6 能力见 [接口约定](api.md)。

日期：2026-12-03。此报告替代上一轮 Block Num=1 的正确性首版报告。
已完成 **Ascend910B3 / arch22 多 AIC 调度、精度、确定性、显存、memcheck 和两条 msprof 性能测量**。
详设的跨平台、原生性能合同及超大 shape 有界 partial 分区仍有未完成项，见末节。

## 按详设实现的调度

任务所有权为 `(hk, canonical_chunk)`，每个 MIX 核组按固定 r 顺序消费同组 HV。
活跃核数取 `min(平台 AIC 数, HK × 总 chunk 数)`，各 core 以 grid-stride 分配任务。
修复了编译平台对象核数为零时旧 Host 静默 fallback=1 的问题：arch22 GVA 改用
`PlatformAscendCManager` 查询实际 AIC 数，查询仍失败则明确报错，不再静默单核。
该方式与仓库 recompute 算子的已有平台查询模式一致，没有硬编码 20。
本轮 msprof 两模型均实际记录 **Block Num=20、Task Type=MIX_AIC、key103**。

“单 lane”是每个 MIX 核组内部 lane0 计算、lane1 履行 absent-owner 同步，属于详设第6节
允许的首个正确性候选；不等于整台设备只使用一个 AIC。
没有加入双 lane 并行优化；不把本轮结果称为该优化的验收。

Q/K/rstd 按 HK，value/state/gate/参数按 HV；R=1 保留旧 key101/102，R=2–16
统一使用独立 key103 和112-byte GVA tiling；旧88-byte tiling ABI 保持。
gate 先消费各 HV 的原始贡献，然后将未舍入 FP32 dq/dk 累加到每核64 KiB scratch，
组内合并完毕后只做一次可选 norm 和 BF16 写回。没有完整 GM Q/K repeat、完整 HV
dq/dk 中间量或浮点原子加。Stable ABI 分别按 HK/HV 分配并转换输出布局。

## 多核版本实测

| 项目 | 结果 |
| --- | --- |
| 新增200条小 shape GVA精度 | 三个固定 seed 各200/200通过，合计4200/4200个输出比较通过 |
| 补充分支精度 | 8/8，56/56个输出；包括HK16、多任务/core、HK=T、旧key101/102和sigmoid分支 |
| 确定性 | 主集合200/200 + 补充8/8；每条固定输入50次重复全部通过 |
| 非法输入 | 4/4按预期拒绝 |
| mssanitizer memcheck | 单进程完整31/31通过；包括23条GVA覆盖和8条补充（含旧key101/102） |
| 小 shape 临时显存 | 200/200完成；最大42,766,256 bytes |
| M0 临时显存 | 72,290,816 bytes |
| M1 临时显存 | 77,861,376 bytes |

200条新增用例独立存放，T≤129、HK≤3、HV≤48；补充HK16也保持小T。
覆盖R=2–16、dense B1/2、packed空序列元数据、tail、norm、四种输出layout和raw_g/beta
四种BF16/FP32组合；K=V=128、chunk=64。R=1在补充回归中覆盖。
使用原资产FP32 benchmark / FP64 golden及原 `cv_fused_double_benchmark`
标准（max=5、avg=1.5、rms=1.5），未放宽阈值。七个输出全部比较。

显存统计先预热、释放预热输出并同步，输入保持已分配；临时分配为
`peak_allocated - 调用前 allocated - 七个必要输出字节数`。
逐case保留allocated/reserved原始值。包括所有活跃核workspace、共享scratch、
partial和调用适配临时量，202条均低于200,000,000 bytes。

最初多进程sanitizer在case7启动前卡在 `DomainSocketClient::Write / SanitizerPre`
向工具进程发送消息，未进入该case的设备执行；保存了栈和日志后停止该进程树。
改为 `TASK_QUEUE_ENABLE=0`、ATK `-sp` 后从头完整执行31条，全部使用本轮多核版本。
最终统计仅取 `memcheck_sp` 的31条，不将中断轮次拼入成功数。
工具报告VECTOR_MASK/FFTS_BASE_ADDR默认寄存器状态警告（旧key亦存在），
没有内存越界错误，31条ATK内存判定均为通过；警告原文保留。
发布二进制缺少debug_line，工具同时提示错误调用栈定位信息不完整。

## msprof 两模型性能

全部上述验证结束后执行ATK `performance_device --performance_data 10,20,20
--save_data profile -sp`，再以 `msprof --export=on` 导出 `op_summary`。
每模型预热10次，保留20个目标kernel的 `Task Duration(us)` 样本。

| 模型 | 中位数 μs | P95 μs | 最小–最大 μs | 相对上一轮单AIC版本加速 |
| --- | ---: | ---: | ---: | ---: |
| M0 | 47921.768 | 47941.558 | 47903.557–47950.278 | 19.43x |
| M1 | 69777.644 | 69798.814 | 69739.033–69809.474 | 19.40x |

M0：B1/HK16/HV128/T11264 dense BNSD；M1：B1/HK16/HV128/T16384 packed16×1024 NTD。
两条均K=V=128、chunk64、FP32 raw_g/beta、无norm、scale=1/√128、lower_bound=-0.5。
具体输入和cu_seqlens固定在perf JSON。数据来自实际kernel时长，非Python wall time。
实际kernel名以 `_103` 结尾，两个case的Block Num均20。
对比的是同一代码数学链路的上一轮单AIC版本，仅用于衡量调度修复收益；
**没有冻结原生GVA baseline，不能据此声称详设0.4x原生性能目标已达标。**

## 环境与交付

- 源码：`/home/yqw/chunk_kda_bwd_finalize_gva`，分支 `codex/finalize-gva-20261203`；
  基线 `c4ca968446089b4293248483eecd56a0eaa66a18`。
- 设备Ascend910B3；CANN9.3.0；Python3.11.17；torch2.9.1+cpu+torch_npu；
  ATK26.9.24；mssanitizer26.2.0；独立环境 `/data/miniconda3/envs/finalize_gva`。
- 最新run包SHA256：`8f70295e337878401ea10d57af2a63d0451942f420e827f25d6cf94f35f9e40f`。本次Host-only核数修复已重新构建package、安装，
  并完成op_api/六个kernel二进制一致性核对；运行时核数由本轮msprof再次证实。
- 当前环境是包含更新Stable ABI的wheel + 最新run overlay。开发早期dist wheel不含
  最终同步修复，不能单独作为最终产物重装；交付最新run、源码和可检查补丁。
- 原用例路径 `/home/yqw/worktool/work_tool/FLA_ATK/chunk_kda_bwd_finalize` 七文件
  SHA256再次全部一致，未修改。新增资产位于独立开发目录 `tests/atk/chunk_kda_bwd_finalize/gva_assets`。
- 本轮证据根目录 `/home/yqw/finalize_gva_multicore`，含 `acceptance_summary.json`、
  各scope逐case reports、202条显存记录、sanitizer日志/栈，以及
  `performance/performance_summary.json`、完整20样本和op_summary CSV。
- 交付目录 `/home/yqw/finalize_gva_multicore_delivery`，包含源码tgz、patch、证据tgz、
  run包、摘要与本报告；补丁已做reverse-check，源码git diff --check通过。

## 尚未完成的详设范围

本轮实测平台为 A2。A5 GVA 后续实现见 [A5 设计](design.md#a5-gva-correction-2026-12-04)。
任意超大shape的参数partial有界分区fallback尚未实现，本轮只证明已测200条及两模型的显存预算。
内部总backward混合布局未完成端到端验收；原有大shape全集未重跑。
双lane优化、全部平台/辅助dtype模型性能矩阵、独立原生GVA性能基线及耗时比验收仍未完成。
这些项目没有以本轮通过结果代替，也未把整体状态标为详设全部complete。
