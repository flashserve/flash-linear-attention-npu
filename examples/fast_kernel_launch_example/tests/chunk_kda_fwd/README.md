# chunk_kda_fwd Host 直调验证

接口定义见 [api.md](../../csrc/chunk_kda_fwd/docs/api.md)，
调用与 tiling 详设见 [design.md](../../csrc/chunk_kda_fwd/docs/design.md)。
当前新增测试只验证 KDA 正向独立入口，对照为原 `fla_npu.ops.ascendc.npu_chunk_kda_fwd`。

## 构建与运行

按 API 文档开启 `KDA_FWD_USE_HOST_TILING=ON` 构建后，在 example 目录运行：

```bash
python3 -m pytest tests/chunk_kda_fwd/test_chunk_kda_fwd.py -v -s
```

保留的 `test_chunk_kda_fwd_direct.py` 对应默认构建的旧版限定示例；该文件与旧入口未改动，
不属于新构建选项的测试入口。

两条路径共享同一份 CPU 固定种子生成、转到 NPU 的输入，检查全部 12 个返回槽位的
None、shape、dtype、有限值及全部元素，`rtol=0, atol=0`。不屏蔽区域或省略保存值。
ACLNN 自身失败的用例单独记录原因；正常 ACLNN 用例的直调失败必须修复。

## 覆盖与性能口径

| 测试 | 覆盖 |
| --- | --- |
| head_ratios_and_dtypes | HV/HK=1～16，g/beta 独立 BF16/FP32，3 个固定种子，共 192 项 |
| boundaries | BSND/BNSD，T=1/63/64/65/129、变长及空序列，3 个种子，共 48 项 |
| input_value_profiles | 单位均匀、单位正态，3 个种子，共 6 项；默认矩阵另使用小方差正态 |
| packed_rank_three | TND/NTD 变长，3 个种子，共 6 项 |
| output_options | safe_gate、核内 gate、保存值/状态/最终状态组合，3 个种子，共 15 项 |
| composition_keys | 24 种合法 Prepare dtype/gate/output key 组合 ×3 个种子，共 72 项；同时覆盖 H 状态/布局 key |
| generalization_shapes | HK=1/3/4/8/32、ratio=1/3/7/16、两种 dense 布局和 B=1/2；长序列组合路径的非整块尾部、TND/NTD 变长及保存选项，共 360 项；含 32 项原 ACLNN head 上限之外的边界对照 |
| metadata_cache_uses_values | 原位更改同一个 CPU 元数据 Tensor 的序列边界，再恢复 |
| multiple_batches、optional_bias | B=2 的两种布局；g 两种 dtype 的 dt_bias=None |
| initial_state_and_stream | 定长/变长、两种状态排列、3 个种子，独立流及初始状态别名，共 12 项 |
| invalid_inputs | chunk、K/V、QKV/g/beta dtype 和 head ratio 的 6 类 Host 拦截 |
| model_cases | 两个原始模型 shape ×4 种 g/beta 类型 ×保存/不保存中间结果，共 16 项；完整精度、调用链计时与峰值分配 |

模型计时先同时预热两条路径，再交错交换采样顺序，20 次同步样本取中位数。
设备计时另由 msprof 导出 `Task Duration(us)`：完整调用全部任务相加，13 次中去前 3 次，
其余 10 次取平均。两个口径分别报告。慢≤5% 视为波动；直调与 ACLNN 的峰值分配差
不得超过 200,000,000 字节。

设备采样入口（在 example 目录执行；分别采两个 token 数与两条 route）：

```bash
msprof --application="python3 tests/chunk_kda_fwd/profile_chunk_kda_fwd.py --tokens 65536 --route direct" \
  --output=/tmp/kda-fwd-65536-direct --aicpu=off
```

`--gate-dtype`、`--beta-dtype` 分别选择 `bf16`/`fp32`，默认 `fp32`；
`--save-intermediates` 选择 0/1，默认 1。对每项模型配置分别采 `--route aclnn` 和 `direct`，
其余参数一致；所有配置均请求最终状态和 h。采样时取消内存检查专用的
`PYTORCH_NO_NPU_MEMORY_CACHING`，使用正常的框架分配器。

## ATK

`atk/` 复用同一输入与逐槽比较器。ATK 的 CPU 标杆节点实际执行原 ACLNN 并回传 CPU
数据，符合本任务指定的 ACLNN 对照；精度和确定性初始化还执行一次全部槽位的严格比较。
ATK 使用 `equal` 精确比较标准，不使用混合容差。

```bash
cd tests/chunk_kda_fwd/atk
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
atk case -f chunk_kda_fwd.yaml -p gen_chunk_kda_fwd.py -dt 1 -en 0 -s 20260812
atk node --name direct --backend npu --devices 0 --output_path /tmp/kda-accuracy \
  node --name aclnn --backend cpu --output_path /tmp/kda-accuracy \
  task -c atk_chunk_kda_fwd.json --task accuracy --bm_device cpu \
  -p executor_chunk_kda_fwd.py -to 3600
KDA_FWD_DUT_ONLY=1 atk node --name direct --backend npu --devices 0 --output_path /tmp/kda-perf \
  task -c atk_chunk_kda_fwd_perf.json --task performance_device \
  -p executor_chunk_kda_fwd.py --save_data profile -sp -to 3600
KDA_FWD_DC_REPETITIONS=50 atk node --name direct --backend npu --devices 0 \
  task -c atk_chunk_kda_fwd_mss.json --task accuracy_dc --dc_loop_nums 2 \
  -p executor_chunk_kda_fwd.py -to 3600
PYTORCH_NO_NPU_MEMORY_CACHING=1 KDA_FWD_DUT_ONLY=1 \
  mssanitizer --tool=memcheck --log-file /tmp/kda-mss-details.log -- \
  atk node --name direct --backend npu --devices 0 \
  --output_path /tmp/kda-mss task -c atk_chunk_kda_fwd_mss.json --task run \
 --mssanitizer -msl /tmp/kda-mss-details.log -p executor_chunk_kda_fwd.py -to 3600
```

内存检查单独设置 `PYTORCH_NO_NPU_MEMORY_CACHING=1`，由 torch_npu 在进程初始化时消费，
关闭 NPU 内存池；未设置时使用默认缓存分配器。此选项只用于检查，不用于性能采样，
退出进程并取消设置即可恢复。该配置遵循
[msSanitizer 的 Torch 接入说明](https://github.com/Ascend/mssanitizer/blob/master/docs/zh/support/mssanitizer_faq.md)，
避免内存池复用干扰检查。`--log-file` 与 ATK 的 `-msl` 必须指向同一份实际诊断日志，
同时检查日志非空、用例完成数、工具诊断和 ATK 报告；不能仅凭退出码或空日志判定通过。

精度包 324 项，3 个种子：每个种子 64 个 dtype/head、16 个边界、2 个值域、
2 个 rank-3 和 24 个组合路径用例。性能包为原始两个模型 ×四种类型 ×两种保存模式，
共 16 项，独立于精度生成器构造。内存/确定性包共 32 项，按可达 key 和资源分支选取。
确定性任务每次调用在 NPU 上检查 50 轮全部返回 Tensor 的 uint8 视图，要求逐字节一致；
ATK 再对两次调用的完整输出做跨次比较。普通精度、性能和内存任务不启用这个循环。

测试环境变量只由本目录 executor 消费：`KDA_FWD_DC_REPETITIONS` 默认值 1，
确定性任务设为 50；非整数值产生 ValueError，值≤1 时不增加重复轮次。
`KDA_FWD_DUT_ONLY` 默认未设置，仅值为 1 时跳过 ACLNN 初始化，其它值保留完整初始化。
这两个变量不影响生产调用，命令结束即取消设置即可回退；不得在精度或确定性验收中启用 DUT_ONLY。
两端验证均使用 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4` 固定 CPU 线程数；
它们由 OpenMP/MKL 消费，未设置时使用运行库默认线程策略，非法值按运行库规则处理。

| 包 | case id 与覆盖映射 |
| --- | --- |
| accuracy | 0～63、84～147、168～231：dtype/head；64～79、148～163、232～247：边界；80～83、164～167、248～251：值域/rank-3；252～323：组合路径 |
| perf | 0～7：T=11264 定长；8～15：T=65536、64 条长度 1024 的变长序列。每组按 g/beta 的 BF16/FP32 顺序排列，各类型相邻两项为不保存/保存 |
| mss | 0～3：融合尾块四种类型；4～27：组合路径 24 项；28～29：融合变长尾块及保存模式；30～31：单块、不保存、不同 gate dtype |

本接口可达 key 的范围如下；数值 key 由原模板编码，保留其编译 ABI。

| 内部依赖 | 可达 key 与 mss case |
| --- | --- |
| ChunkKdaFwd | BF16 QKV 的原 key=2，beta BF16/FP32 两个私有编译实例；0～3、28～31，A5 尾块执行原 stage 0～3 |
| Prepare / A2 | `(NORM=0,GATE=0/1/2)`，4～27；g/beta 四种 dtype、output_mode=2/3 在原 tiling 数据中区分 |
| Prepare / A5 | `(g,beta,NORM=0,BETA=0,GATE,EXP2=1,SAFE,OUTPUT)`，g/beta 各两种，`(GATE,SAFE)=(0,0)/(1,0)/(2,1)`、OUTPUT=2/3，共 24 个 key，4～27 |
| H | 固定 `(g=FP32,V=128,GK=1,EXP2=1,STATE_FP32=1)`；SVF/FINAL 各两种，A2 DENSE=0/1、A5 DENSE=0，4～27 |
| Finalize | A2 mover=0；A5 mover=0/1，4～27 的定长/变长覆盖 |

`safe_gate=True,use_gate_in_kernel=False` 的组合路径被原 ACLNN Prepare tiler 拒绝，
不列为正常可达 key。其它 optional 与独立流行为由 Python 完整输出测试覆盖。

## 实测记录

2026-12-10～11，CANN 9.2.1、ATK 26.11.11；A2 使用 Torch 2.7.1+cpu / torch_npu 2.7.1.post5，
A5 使用 Torch / torch_npu 2.12.0。ACLNN 基线为独立安装的干净 `1a288dc4` wheel；
该基线与本分支起点 `d880638c` 的 KDA、H 和公开适配源码相同。

本轮删除 `common/direct_launch`，C++ 实现收敛为四个 `.cpp` 与 KDA 自己的两个私有头文件。
两端均从新目录完整构建，核对源文件摘要后执行以下精度、确定性与性能任务。

| 验证 | A2 | A5 |
| --- | --- | --- |
| 独立 example 构建 | 通过 | 通过 |
| 完整 Python 测试，含泛化矩阵 | 706 通过，32 项 ACLNN 基线拒绝，0 失败 | 706 通过，32 项 ACLNN 基线拒绝，0 失败 |
| ATK 精度 | 324/324，通过 | 324/324，通过 |
| ATK performance_device | 16/16，通过 | 16/16，通过 |
| ATK 确定性，32 项 ×50 轮 | 32/32，通过 | 32/32，通过 |
| 模型调用链最大耗时差异 | +3.716% | +2.410% |
| 模型设备耗时最大差异 | +0.227% | +2.685% |
| 模型额外峰值分配最大值 | 18,350,080 字节 | 25,702,912 字节 |
| memcheck，同一设备二进制的上一轮记录，直调与 ACLNN 各 32 项 | 两端各 80 次目标 kernel 完成，0 ERROR，有 WARNING | 两端各 98 次目标 kernel 完成，0 ERROR，有 WARNING |

本轮在新构建上一次性执行全部 738 项，包含原有 378 项与新增泛化矩阵 360 项。
两平台各 706 项通过、32 项基线拒绝。
32 项均为 HK=32、HV=224/512，原 ACLNN 在 GetWorkspaceSize 返回 161002，
明确要求 HK/HV≤128；这些项保留为支持范围之外的边界对照，不计为直调精度通过。
新增矩阵中其余奇数 head、长序列非整块尾部、TND/NTD 变长和保存选项均完整严格对照通过。

设备采样按前述 32 项检查全部可达模板，并对 16 项模型配置逐项采集两条路径的完整设备耗时。

逐项记录如下。设备耗时单位 μs，调用链耗时单位 ms，额外分配单位字节。
保存表示 `disable_recompute=True`，控制 w/u/qg/kg/v_new 的返回；所有模型均请求最终状态和 h。

| 平台 | T | g/beta | 保存 | 设备 ACLNN/直调 (μs) | 设备差异 | 调用链 ACLNN/直调 (ms) | 调用链差异 | 额外分配 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A2 | 11264 | BF16/BF16 | 否 | 4543.5/4530.8 | -0.279% | 5.014/5.199 | +3.703% | 16,911,872 |
| A2 | 11264 | BF16/BF16 | 是 | 4552.1/4535.6 | -0.363% | 5.043/5.165 | +2.411% | 1,572,352 |
| A2 | 11264 | BF16/FP32 | 否 | 4364.3/4353.4 | -0.249% | 4.687/4.861 | +3.716% | 16,911,872 |
| A2 | 11264 | BF16/FP32 | 是 | 4361.8/4371.7 | +0.227% | 4.711/4.823 | +2.382% | 1,572,352 |
| A2 | 11264 | FP32/BF16 | 否 | 4522.8/4532.6 | +0.216% | 5.022/5.184 | +3.224% | 16,911,872 |
| A2 | 11264 | FP32/BF16 | 是 | 4546.2/4533.2 | -0.286% | 5.058/5.152 | +1.869% | 18,350,080 |
| A2 | 11264 | FP32/FP32 | 否 | 4365.6/4350.7 | -0.339% | 4.685/4.847 | +3.448% | 16,911,872 |
| A2 | 11264 | FP32/FP32 | 是 | 4359.1/4346.6 | -0.285% | 4.726/4.846 | +2.536% | 18,350,080 |
| A2 | 65536 | BF16/BF16 | 否 | 22974.5/22740.1 | -1.021% | 24.374/24.729 | +1.458% | -252,416 |
| A2 | 65536 | BF16/BF16 | 是 | 22824.5/22837.3 | +0.056% | 24.605/24.489 | -0.471% | -4,063,232 |
| A2 | 65536 | BF16/FP32 | 否 | 21946.0/21992.4 | +0.211% | 23.421/23.760 | +1.448% | 16,394,752 |
| A2 | 65536 | BF16/FP32 | 是 | 21999.8/21942.9 | -0.259% | 23.474/23.536 | +0.263% | 8,388,608 |
| A2 | 65536 | FP32/BF16 | 否 | 22833.9/22776.0 | -0.254% | 25.093/24.883 | -0.838% | 16,394,752 |
| A2 | 65536 | FP32/BF16 | 是 | 23029.8/22786.7 | -1.055% | 24.951/24.979 | +0.113% | -4,063,232 |
| A2 | 65536 | FP32/FP32 | 否 | 21861.1/21850.1 | -0.050% | 23.486/23.456 | -0.131% | -12,834,816 |
| A2 | 65536 | FP32/FP32 | 是 | 21859.6/21845.9 | -0.063% | 23.373/23.537 | +0.702% | 8,388,608 |
| A5 | 11264 | BF16/BF16 | 否 | 2044.8/2020.3 | -1.198% | 2.120/2.145 | +1.220% | 17,317,888 |
| A5 | 11264 | BF16/BF16 | 是 | 2200.6/2205.4 | +0.221% | 2.276/2.302 | +1.113% | 18,756,096 |
| A5 | 11264 | BF16/FP32 | 否 | 2035.3/2015.3 | -0.985% | 2.100/2.129 | +1.376% | 17,317,888 |
| A5 | 11264 | BF16/FP32 | 是 | 2203.6/2208.1 | +0.206% | 2.268/2.290 | +0.957% | 18,756,096 |
| A5 | 11264 | FP32/BF16 | 否 | 2084.4/2060.9 | -1.129% | 2.144/2.155 | +0.494% | 17,317,888 |
| A5 | 11264 | FP32/BF16 | 是 | 2251.1/2256.6 | +0.248% | 2.322/2.339 | +0.740% | 18,756,096 |
| A5 | 11264 | FP32/FP32 | 否 | 2089.4/2070.4 | -0.909% | 2.162/2.184 | +1.002% | 17,317,888 |
| A5 | 11264 | FP32/FP32 | 是 | 2252.0/2259.8 | +0.347% | 2.325/2.344 | +0.815% | 18,756,096 |
| A5 | 65536 | BF16/BF16 | 否 | 11115.8/11215.0 | +0.893% | 11.708/11.899 | +1.632% | 17,317,888 |
| A5 | 65536 | BF16/BF16 | 是 | 12408.2/12612.0 | +1.643% | 12.745/13.026 | +2.200% | 25,702,912 |
| A5 | 65536 | BF16/FP32 | 否 | 11124.8/11202.1 | +0.695% | 11.743/11.525 | -1.849% | 17,317,888 |
| A5 | 65536 | BF16/FP32 | 是 | 12357.4/12487.6 | +1.053% | 12.910/13.221 | +2.410% | 25,702,912 |
| A5 | 65536 | FP32/BF16 | 否 | 11478.4/11497.7 | +0.168% | 11.971/11.875 | -0.802% | 17,317,888 |
| A5 | 65536 | FP32/BF16 | 是 | 12688.8/13018.3 | +2.597% | 12.714/12.996 | +2.214% | 25,702,912 |
| A5 | 65536 | FP32/FP32 | 否 | 11470.3/11485.2 | +0.130% | 12.134/11.470 | -5.477% | 17,317,888 |
| A5 | 65536 | FP32/FP32 | 是 | 12745.6/13087.8 | +2.685% | 12.893/12.708 | -1.432% | 25,702,912 |

本轮两平台重新构建后的 `.aicore_binary` 整段摘要与上一轮完全一致，各包含 8 个设备二进制。
Host context、缓存和资源管理函数体也保持原样，仅合入 KDA 的源文件。以下 32 项内存专项
沿用上一轮对同一设备二进制的真实检查记录，未将其表述为本轮重新运行；本轮 Host 行为由
全部 Python、ATK、独立流、元数据更新和模型任务重新验证。

内存检查使用 fast GM memcheck，并逐用例、逐 kernel 核对真实日志；两端均无 ERROR 或
undetected 记录。以下仅统计目标四个算子的诊断，顺序为“直调 / ACLNN”，不含框架内建任务。

| 平台与诊断 | 用例和内部算子 | 直调 / ACLNN |
| --- | --- | --- |
| A2，GM 归属 WARNING | 融合 0～3 各 4 次，28～29 各 76 次 | 合计 168 / 168 |
| A2，Register WARNING | 融合 0～3、28～31；Prepare/H 4～27；ACLNN Finalize 另每项 20 次 | 合计 4,496 / 4,976 |
| A5，GM 归属 WARNING | 融合 0～3，每项 | 339 / 325 |
| A5，GM 归属 WARNING | Prepare 4～27，每项 | 129,024 / 129,024 |
| A5，GM 归属 WARNING | 融合 28～29，每项 | 661 / 454 |
| A5，GM 归属 WARNING | 融合 30；31 | 66 / 66；64 / 64 |
| A5，GM 归属 WARNING 合计 | 0～31；无 Register WARNING | 3,099,384 / 3,098,914 |

按同一用例和内部算子核对，直调没有新增 WARNING 类别，但 A5 六项融合用例的次数较多，
不能据此认定诊断完全相同或工具误报。缺少 debug-line 限制了源行归属，fast GM 检查也不等于
完整 UB/竞争检查。ATK SUCCESS/内存检测布尔值不能替代上述诊断，不记为无告警通过。

A2 两次长任务分别在用例 9、20 停滞，保留中断日志；对应独立重放均完成。
最终按短批次覆盖全部 32 项，其中尾部四项与原 ACLNN 对照使用另一台同型号 A2，
核对了完整镜像层和配置摘要、相同扩展二进制、CANN/Torch、驱动版本及用例摘要。
长任务停滞的原因尚未确定；迁移前未完成的尾部尝试另行保留，不计入完成数。
原始 MSS、ATK 报告、性能 CSV、源文件和二进制摘要已归档，汇总见
[PR 验证记录](https://github.com/flashserve/flash-linear-attention-npu/pull/1588)。

本次 diff 静态检视为 0 error / 0 warning；Python 语法、JSON 解析和 `git diff --check` 通过。
A3 已通过 KDA 正向及 Prepare/H/Finalize 依赖的 OPP 编译与 ACLNN 头文件一致性检查，
生成 `fla_npu_linux-aarch64.run`；命令为
`bash build.sh --pkg --soc=ascend910_93 --ops=chunk_kda_fwd --vendor_name=fla_npu -j4`。
A3 未执行设备运行，其它 CANN/Torch 版本未实测；仓库正式 NPU CI 另按 PR 当前 head 执行。
