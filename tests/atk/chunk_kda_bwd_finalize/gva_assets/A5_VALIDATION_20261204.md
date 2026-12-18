# PR #1503 A5 GVA 修复与验证
日期：2026-12-04。服务器 179.223.2.2，Ascend950PR_9579，设备5，SoC 配置 ascend950。
基础提交：cedf84e13dd586430f026b8c3d97032f7a6de03b；本记录对应随后提交的 A5 GVA 修复。

## 修复
移除 A5 的 HK!=HV 拒绝条件，并补齐 Q/K、rstd 的 HK 寻址和 HK 输出 stride。
以 (HK head, canonical chunk) 为独占工作项，按 value head 升序在 FP32 累加 Q/K 梯度，最后执行一次 norm 和 BF16 写回。
组内使用 AIV0，AIV1消费任务 credit；复用未使用的 owner-1 workspace，额外借用64 KiB/core，不扩展 tiling ABI或分配完整HV梯度中间量。
补齐 scratch DMA 复用 UB 前的 V→MTE2 等待；保留每个 value head 的独立 gate 贡献。
移除 L2/L0 的旧 sigmoid 禁用检查，支持保存的 FP32 effective beta 的导数；A6仍由tiling拒绝该模式。
公开 Python/ACLNN 签名及七输出顺序不变。输入、seed、CPU FP32/FP64标杆及精度阈值未改变。

## 最终包验证
| 检查 | 结果 |
|---|---|
| 主精度 | 200/200，1400/1400输出比较通过 |
| 补充精度 | 8/8，56/56输出比较通过，含sigmoid和旧等头数路径 |
| 确定性 | 208/208；每条固定输入重复50次，逐条确定性结果为True |
| 小shape显存 | 200/200；最大临时分配25,166,768 bytes |
| 补充显存 | 8/8；最大临时分配35,652,352 bytes |
| 模型显存 | 2/2；M0 48,234,496 / M1 52,953,600 bytes |
| mssanitizer memcheck | 31/31，逐条内存检测通过，工具报告No error detected |
| 非法输入 | 4/4按预期拒绝 |

所有210条显存测量均小于200,000,000 bytes。临时量为预热后peak_allocated-baseline-七个必要输出字节数。
此外，最终L0 sigmoid检查移除前，同一kernel完成3组seed全量600/600、4200/4200输出比较；kernel_equivalence.json证明两包6个kernel文件SHA256完全一致。最终包仍重新完整执行了上表200+8精度。
正常和sanitizer包分别独立安装；op_api、6个kernel和Python wrappers均经verify_libcust_opapi_md5.py校验。
历史失败、定向定位及中间版本结果单独保留，未拼入最终通过统计。

## 性能
全部正确性门禁通过后，使用正常包和ATK performance_device采样，由msprof导出op_summary的Task Duration(us)。
10次预热，20个有效kernel样本；两模型均记录28 AIC、MIX_AIC，测量时设备5仅有本次ATK进程。

| 模型 | Shape | 中位数(ms) | P95(ms) |
|---|---|---:|---:|
| M0 | B1, HK16, HV128, T11264, dense BNSD | 22.526377 | 22.532181 |
| M1 | B1, HK16, HV128, T16384, packed 16x1024 NTD | 32.787334 | 32.795225 |

raw_g/beta均FP32，norm=false。此为kernel耗时，不是端到端延迟；未与原生GVA baseline比较。
逐样本、原始profile和CSV路径保存在performance/performance_summary.json。

## 产物和复现
源码：/home/annyqw/requirement/pr1503-source
sanitizer源码：/home/annyqw/requirement/pr1503-sanitizer
正常wheel：pr1503-source/dist/*.whl；sanitizer wheel：pr1503-sanitizer/dist/*.whl（均位于/home/annyqw/requirement）。
准确文件名和SHA256见build_metadata.json；修复补丁见a5_gva_fix.patch。
正常环境：/home/annyqw/requirement/pr1503-runtime
sanitizer环境：/home/annyqw/requirement/pr1503-runtime-san
用例目录：/home/annyqw/requirement/chunk_kda_bwd_finalize_gva_test_suite_20261204
最终证据：results/pr1503_a5_final；逐case报告位于各检查目录的atk_output下。

进入用例目录后使用 GVA_DEVICE=5 GVA_PORT=<空闲端口> bash run_suite.sh accuracy|extra|determinism|memory|model_memory|negative|memcheck|model。
补充显存使用 GVA_DEVICE=5 GVA_SUITE=atk_finalize_gva_extra.json bash run_device_checks.sh memory。
原始SoC和运行脚本备份在backup_before_a5_*中。全量结果见validation_summary.json。
