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

当前记录对应 8 个 C++ 实现/头文件的版本，两端均以相同源文件摘要重新构建，下列精度、确定性与性能任务已完整执行。

| 验证 | A2 | A5 |
| --- | --- | --- |
| 独立 example 构建 | 通过 | 通过 |
| 原有 Python 测试 | 378/378，通过，无跳过 | 378/378，通过，无跳过 |
| 新增泛化矩阵 | 328 通过，32 项 ACLNN 基线拒绝，0 失败 | 328 通过，32 项 ACLNN 基线拒绝，0 失败 |
| ATK 精度 | 324/324，通过 | 324/324，通过 |
| ATK performance_device | 16/16，通过 | 16/16，通过 |
| ATK 确定性，32 项 ×50 轮 | 32/32，通过 | 32/32，通过 |
| 模型调用链最大耗时差异 | +3.690% | +1.939% |
| 模型设备耗时最大差异 | +0.817% | +3.030% |
| 模型额外峰值分配最大值 | 25,166,336 字节 | 25,702,912 字节 |
| memcheck，直调与 ACLNN 各 32 项 | 两端各 80 次目标 kernel 完成，0 ERROR，有 WARNING | 两端各 98 次目标 kernel 完成，0 ERROR，有 WARNING |

原有 378 项与新增 360 项分两次执行，分别对应 `-k 'not test_generalization_shapes'` 和
`-k test_generalization_shapes`，两平台各合计 706 项通过、32 项基线拒绝。
32 项均为 HK=32、HV=224/512，原 ACLNN 在 GetWorkspaceSize 返回 161002，
明确要求 HK/HV≤128；这些项保留为支持范围之外的边界对照，不计为直调精度通过。
新增矩阵中其余奇数 head、长序列非整块尾部、TND/NTD 变长和保存选项均完整严格对照通过。

设备采样按前述 32 项检查全部可达模板，并对 16 项模型配置逐项采集两条路径的完整设备耗时。

逐项记录如下。设备耗时单位 μs，调用链耗时单位 ms，额外分配单位字节。
保存表示 `disable_recompute=True`，控制 w/u/qg/kg/v_new 的返回；所有模型均请求最终状态和 h。

| 平台 | T | g/beta | 保存 | 设备 ACLNN/直调 (μs) | 设备差异 | 调用链 ACLNN/直调 (ms) | 调用链差异 | 额外分配 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A2 | 11264 | BF16/BF16 | 否 | 4769.0/4736.2 | -0.689% | 4.799/4.976 | +3.690% | 16,911,872 |
| A2 | 11264 | BF16/BF16 | 是 | 4793.2/4785.6 | -0.159% | 4.852/4.938 | +1.774% | 18,350,080 |
| A2 | 11264 | BF16/FP32 | 否 | 4474.5/4458.5 | -0.359% | 4.585/4.750 | +3.604% | 134,144 |
| A2 | 11264 | BF16/FP32 | 是 | 4461.0/4462.6 | +0.035% | 4.686/4.766 | +1.715% | 18,350,080 |
| A2 | 11264 | FP32/BF16 | 否 | 4786.7/4775.5 | -0.234% | 4.811/4.979 | +3.489% | 16,911,872 |
| A2 | 11264 | FP32/BF16 | 是 | 4801.9/4768.3 | -0.699% | 4.828/4.924 | +1.989% | 18,350,080 |
| A2 | 11264 | FP32/FP32 | 否 | 4472.8/4456.5 | -0.365% | 4.594/4.758 | +3.562% | 16,911,872 |
| A2 | 11264 | FP32/FP32 | 是 | 4464.2/4455.7 | -0.191% | 4.585/4.697 | +2.438% | 18,350,080 |
| A2 | 65536 | BF16/BF16 | 否 | 23684.2/23768.8 | +0.357% | 24.152/23.984 | -0.695% | -12,834,816 |
| A2 | 65536 | BF16/BF16 | 是 | 23878.0/23750.5 | -0.534% | 24.302/23.943 | -1.478% | 8,388,608 |
| A2 | 65536 | BF16/FP32 | 否 | 22465.8/22490.2 | +0.109% | 23.120/23.415 | +1.275% | 16,394,752 |
| A2 | 65536 | BF16/FP32 | 是 | 22673.1/22465.7 | -0.914% | 23.413/23.156 | -1.097% | 8,388,608 |
| A2 | 65536 | FP32/BF16 | 否 | 23805.8/24000.4 | +0.817% | 23.770/24.159 | +1.634% | 16,394,752 |
| A2 | 65536 | FP32/BF16 | 是 | 23672.6/23563.0 | -0.463% | 24.216/23.958 | -1.064% | -4,063,232 |
| A2 | 65536 | FP32/FP32 | 否 | 22387.5/22332.4 | -0.246% | 22.777/22.919 | +0.622% | -382,976 |
| A2 | 65536 | FP32/FP32 | 是 | 22420.4/22369.4 | -0.228% | 22.993/22.985 | -0.034% | 25,166,336 |
| A5 | 11264 | BF16/BF16 | 否 | 2049.8/2017.7 | -1.564% | 2.097/2.138 | +1.914% | 17,317,888 |
| A5 | 11264 | BF16/BF16 | 是 | 2203.9/2204.9 | +0.049% | 2.283/2.303 | +0.885% | 18,756,096 |
| A5 | 11264 | BF16/FP32 | 否 | 2042.9/2021.5 | -1.049% | 2.103/2.126 | +1.098% | 17,317,888 |
| A5 | 11264 | BF16/FP32 | 是 | 2200.8/2202.9 | +0.092% | 2.274/2.299 | +1.086% | 18,756,096 |
| A5 | 11264 | FP32/BF16 | 否 | 2080.5/2064.6 | -0.762% | 2.142/2.184 | +1.939% | 17,317,888 |
| A5 | 11264 | FP32/BF16 | 是 | 2251.3/2251.5 | +0.010% | 2.316/2.343 | +1.186% | 18,756,096 |
| A5 | 11264 | FP32/FP32 | 否 | 2083.6/2068.6 | -0.717% | 2.155/2.187 | +1.509% | 17,317,888 |
| A5 | 11264 | FP32/FP32 | 是 | 2252.3/2249.3 | -0.130% | 2.328/2.350 | +0.929% | 18,756,096 |
| A5 | 65536 | BF16/BF16 | 否 | 11145.2/11207.5 | +0.559% | 11.755/11.752 | -0.025% | 17,317,888 |
| A5 | 65536 | BF16/BF16 | 是 | 12290.1/12612.7 | +2.624% | 12.755/12.555 | -1.567% | 25,702,912 |
| A5 | 65536 | BF16/FP32 | 否 | 11152.4/11236.5 | +0.754% | 11.586/11.594 | +0.074% | 17,317,888 |
| A5 | 65536 | BF16/FP32 | 是 | 12290.6/12659.4 | +3.001% | 12.720/12.518 | -1.586% | 25,702,912 |
| A5 | 65536 | FP32/BF16 | 否 | 11505.8/11490.7 | -0.131% | 11.819/11.771 | -0.410% | 17,317,888 |
| A5 | 65536 | FP32/BF16 | 是 | 12673.4/13057.4 | +3.030% | 13.006/13.105 | +0.762% | 25,702,912 |
| A5 | 65536 | FP32/FP32 | 否 | 11473.0/11559.5 | +0.754% | 11.793/11.831 | +0.326% | 17,317,888 |
| A5 | 65536 | FP32/FP32 | 是 | 12648.4/12964.8 | +2.502% | 13.041/13.252 | +1.616% | 25,702,912 |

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
