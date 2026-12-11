# chunk_kda_fwd Host 直调验证

接口定义见 [api.md](../../csrc/chunk_kda_fwd/docs/api.md)，
调用与 tiling 详设见 [design.md](../../csrc/chunk_kda_fwd/docs/design.md)。
当前新增测试只验证 KDA 正向独立入口，对照为原 `fla_npu.ops.ascendc.npu_chunk_kda_fwd`。

## 构建与运行

按 API 文档开启 `KDA_FWD_USE_HOST_TILING=ON` 构建后，在 example 目录运行：

```bash
python3 -m pytest tests/chunk_kda_fwd/test_chunk_kda_fwd.py -v -s
```

保留的 `test_chunk_kda_fwd_direct.py` 对应默认 OFF 构建的旧版限定示例；旧实现正文与该测试文件均原样保留。
两端另用独立目录构建当前 OFF 分支与起点 `d880638c` 的原始示例，均以相同的
`RunChunkKdaPrepare` 参数不匹配错误退出 2；A5 另报原有 CATLASS AtlasA2 类型不匹配。
已确认旧实现正文逐字一致，这是原示例的既有构建问题，未计为通过；其 4 项旧测试未执行。
预备的旧 case 清单和别名适配只存在于外部测试环境，未进入 PR。
本次新接口使用 ON，其编译、全部功能与性能记录见下文；OFF 检查后逐字节确认 ON 扩展恢复。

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
| metadata_argument_types | cu_seqlens / chunk_indices 各采用 list、tuple、CPU Tensor，交叉共 9 项，逐槽对照 ACLNN |
| argument_conversion_errors | 未知布局、NPU 元数据的 ValueError，共 2 项 |
| metadata_cache_uses_values | 原位更改同一个 CPU 元数据 Tensor 的序列边界，再恢复 |
| multiple_batches、optional_bias | B=2 的两种布局；g 两种 dtype 的 dt_bias=None |
| initial_state_and_stream | 定长/变长、两种状态排列、3 个种子，独立流及初始状态别名，共 12 项 |
| invalid_inputs | chunk、K/V、QKV/g/beta dtype 和 head ratio 的 6 类 Host 拦截 |
| model_cases | 两个原始模型 shape ×4 种 g/beta 类型 ×保存/不保存中间结果，共 16 项；完整精度、调用链计时与峰值分配 |

模型计时先同时预热两条路径，再交错交换采样顺序，20 次同步样本取中位数。
设备计时由 msprof 导出 `Task Duration(us)`：同一进程、同一输入和流内交错交换两条路径的调用顺序，
每条路径 13 次完整调用，去前 3 次后将各调用的全部任务相加，其余 10 次取平均。
16 次成对采样得到 32 份路径记录，两个计时口径分别报告。慢≤5% 视为波动；直调与 ACLNN 的峰值分配差
不得超过 200,000,000 字节。

设备采样入口（在 example 目录执行；分别采两个 token 数、四种类型与两种保存模式）：

```bash
msprof --application="python3 tests/chunk_kda_fwd/profile_chunk_kda_fwd.py --tokens 65536 --route paired" \
  --output=/tmp/kda-fwd-65536-direct --aicpu=off
```

`--gate-dtype`、`--beta-dtype` 分别选择 `bf16`/`fp32`，默认 `fp32`；
`--save-intermediates` 选择 0/1，默认 1。对每项模型配置用 `--route paired` 在同一进程中成对采样；`aclnn` / `direct` 仍支持单独诊断，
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

## 最新结构整理回归

按当前仓上的 `recurrent_gated_delta_rule`、`chunk_bwd_dv_local` 和原 KDA 示例核对
宏、函数、代码结构、文件结构与 namespace：移除 `NativeLaunch`/`detail`，使用按算子
命名的 namespace、`*_npu`/`Launch*`/`Run*Kernel`/`CalcTilingParams`；构建文件按
KDA 命名，临时入口宏在 include 后清理。保留宏的用途与 PRIVATE 范围见详设。
四个 `.cpp` 与整理前逐 token 对照，除命名、namespace、注册位置和宏清理外代码一致；
原默认 OFF 示例正文保持逐字一致，生产 kernel 与 `ascend_ops` Python 目录零 diff。

两端在独立目录核对 19 个源文件摘要，使用 `--clean-first` 重新编译，检查导出符号归属，
再完整运行全部 749 项测试，逐槽对照原 ACLNN，`rtol=0, atol=0`。

| 最新回归 | A2 | A5 |
| --- | --- | --- |
| 干净构建 | 16 个 C++ 对象，成功 | 16 个 C++ 对象，成功 |
| 全量 Python | 717 通过 / 32 个基线限制跳过 | 717 通过 / 32 个基线限制跳过 |
| 设备指令段与整理前比较 | 8/8，相同 | 8/8，相同 |
| 16 项模型调用链耗时，最大变慢 | -0.690% | +3.598% |
| 模型额外峰值分配，最大值 | 25,296,896 B | 25,702,912 B |

本次整理未重复运行 ATK、设备 profiler 或 MSS 专项。以下完整验收保留于整理前提交
`6ef1031d`；复用设备专项的依据是本次 8 个 kernel 的指令段逐一相同，整段设备封装摘要
会因入口符号改名而变化。最新 Host 入口、资源与流管理由上述完整功能和模型回归重新验证。

## 整理前完整验收（6ef1031d）

2026-12-10～11，CANN 9.2.1、ATK 26.11.11；A2 使用 Torch 2.7.1+cpu / torch_npu 2.7.1.post5，
A5 使用 Torch / torch_npu 2.12.0。ACLNN 基线为独立安装的干净 `1a288dc4` wheel；
该基线与本分支起点 `d880638c` 的 KDA、H 和公开适配源码相同。

复用已有的 `chunk_kda_fwd/chunk_kda_fwd_direct.cpp`，新增 Prepare、H、Finalize 三个内部依赖的
独立目录和同名 `.cpp`，另共用 KDA 的一个私有头文件。
完整入口由 C++ 注册为 `torch.ops.ascend_ops.chunk_kda_fwd`，`ascend_ops` Python 目录无变更。
两端均从新目录完整构建，核对源文件摘要后执行以下精度、确定性与性能任务。

| 验证 | A2 | A5 |
| --- | --- | --- |
| 独立 example 构建，ON | 通过 | 通过 |
| 默认 OFF 旧示例，与未修改基线对照 | 两者同样构建失败，旧测试未执行 | 两者同样构建失败，旧测试未执行 |
| 完整 Python 测试，含泛化矩阵 | 717 通过，32 项 ACLNN 基线拒绝，0 失败 | 717 通过，32 项 ACLNN 基线拒绝，0 失败 |
| ATK 精度 | 324/324，通过 | 324/324，通过 |
| ATK performance_device | 16/16，通过 | 16/16，通过 |
| ATK 确定性，32 项 ×50 轮 | 32/32，通过 | 32/32，通过 |
| 模型调用链最大耗时差异 | -0.585% | +2.452% |
| 模型设备耗时最大差异 | +0.131% | +3.851% |
| 模型额外峰值分配最大值 | 25,296,896 字节 | 25,702,912 字节 |
| memcheck，原 kernel 指令相同的上一轮记录，直调与 ACLNN 各 32 项 | 两端各 80 次目标 kernel 完成，0 ERROR，有 WARNING | 两端各 98 次目标 kernel 完成，0 ERROR，有 WARNING |

该轮在新构建上一次性执行全部 749 项，包含原有 378 项、泛化矩阵 360 项及 C++ 入口参数转换 11 项。
两平台各 717 项通过、32 项基线拒绝。
32 项均为 HK=32、HV=224/512，原 ACLNN 在 GetWorkspaceSize 返回 161002，
明确要求 HK/HV≤128；这些项保留为支持范围之外的边界对照，不计为直调精度通过。
新增矩阵中其余奇数 head、长序列非整块尾部、TND/NTD 变长和保存选项均完整严格对照通过。

设备采样按前述 32 项检查全部可达模板，并对 16 项模型配置逐项采集两条路径的完整设备耗时。

A5 首次分进程采样有 1/16 项超过阈值：T=65536、g=BF16、beta=FP32、保存中间量时为 +8.671%。
同进程交错复测该项为 +2.767%；随后两端全部 16 项统一按上述成对方法重新采样，结果见下表。
保留首次失败的原始日志、CSV 和汇总，未将其计为通过，也未改动实现或阈值。

逐项记录如下。设备耗时单位 μs，调用链耗时单位 ms，额外分配单位字节。
保存表示 `disable_recompute=True`，控制 w/u/qg/kg/v_new 的返回；所有模型均请求最终状态和 h。

| 平台 | T | g/beta | 保存 | 设备 ACLNN/直调 (μs) | 设备差异 | 调用链 ACLNN/直调 (ms) | 调用链差异 | 额外分配 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A2 | 11264 | BF16/BF16 | 否 | 4785.2/4696.0 | -1.863% | 4.889/4.826 | -1.288% | 16,909,312 |
| A2 | 11264 | BF16/BF16 | 是 | 4769.5/4712.0 | -1.205% | 4.951/4.851 | -2.033% | 18,350,080 |
| A2 | 11264 | BF16/FP32 | 否 | 4473.1/4478.9 | +0.131% | 4.722/4.668 | -1.149% | 16,909,312 |
| A2 | 11264 | BF16/FP32 | 是 | 4455.6/4453.5 | -0.048% | 4.633/4.574 | -1.265% | 18,350,080 |
| A2 | 11264 | FP32/BF16 | 否 | 4761.7/4662.6 | -2.083% | 4.800/4.772 | -0.585% | 16,909,312 |
| A2 | 11264 | FP32/BF16 | 是 | 4785.1/4685.9 | -2.073% | 4.853/4.772 | -1.656% | 18,350,080 |
| A2 | 11264 | FP32/FP32 | 否 | 4458.4/4461.8 | +0.076% | 4.762/4.660 | -2.137% | 16,909,312 |
| A2 | 11264 | FP32/FP32 | 是 | 4467.8/4455.9 | -0.266% | 4.662/4.583 | -1.701% | 18,350,080 |
| A2 | 65536 | BF16/BF16 | 否 | 23732.9/23286.8 | -1.880% | 24.434/23.664 | -3.149% | 16,522,752 |
| A2 | 65536 | BF16/BF16 | 是 | 23602.0/23210.8 | -1.657% | 24.143/23.451 | -2.866% | 25,296,896 |
| A2 | 65536 | BF16/FP32 | 否 | 22541.6/22470.3 | -0.316% | 23.015/22.361 | -2.841% | 16,392,192 |
| A2 | 65536 | BF16/FP32 | 是 | 22534.4/22484.1 | -0.223% | 22.929/22.328 | -2.625% | 25,166,336 |
| A2 | 65536 | FP32/BF16 | 否 | 23820.0/23146.2 | -2.828% | 23.856/23.135 | -3.022% | 16,392,192 |
| A2 | 65536 | FP32/BF16 | 是 | 23562.6/23181.2 | -1.619% | 23.795/23.233 | -2.361% | 25,166,336 |
| A2 | 65536 | FP32/FP32 | 否 | 22305.0/22268.2 | -0.165% | 22.871/22.152 | -3.143% | 16,392,192 |
| A2 | 65536 | FP32/FP32 | 是 | 22363.6/22300.5 | -0.282% | 23.021/22.345 | -2.937% | 25,166,336 |
| A5 | 11264 | BF16/BF16 | 否 | 2022.3/2011.7 | -0.523% | 2.086/2.072 | -0.664% | 17,315,328 |
| A5 | 11264 | BF16/BF16 | 是 | 2198.1/2199.7 | +0.073% | 2.274/2.262 | -0.529% | 18,756,096 |
| A5 | 11264 | BF16/FP32 | 否 | 2034.1/2012.9 | -1.043% | 2.092/2.062 | -1.419% | 17,315,328 |
| A5 | 11264 | BF16/FP32 | 是 | 2198.3/2196.4 | -0.086% | 2.260/2.243 | -0.749% | 18,756,096 |
| A5 | 11264 | FP32/BF16 | 否 | 2078.2/2070.3 | -0.378% | 2.147/2.128 | -0.901% | 17,315,328 |
| A5 | 11264 | FP32/BF16 | 是 | 2249.3/2256.4 | +0.316% | 2.320/2.304 | -0.704% | 18,756,096 |
| A5 | 11264 | FP32/FP32 | 否 | 2084.9/2081.1 | -0.181% | 2.134/2.125 | -0.419% | 17,315,328 |
| A5 | 11264 | FP32/FP32 | 是 | 2256.1/2260.0 | +0.172% | 2.314/2.307 | -0.305% | 18,756,096 |
| A5 | 65536 | BF16/BF16 | 否 | 11350.6/11640.3 | +2.552% | 11.790/11.358 | -3.661% | 17,315,328 |
| A5 | 65536 | BF16/BF16 | 是 | 12805.6/13298.8 | +3.851% | 12.635/12.944 | +2.452% | 25,702,912 |
| A5 | 65536 | BF16/FP32 | 否 | 11413.2/11550.2 | +1.200% | 11.868/11.660 | -1.752% | 17,315,328 |
| A5 | 65536 | BF16/FP32 | 是 | 12838.7/13271.5 | +3.371% | 12.983/12.910 | -0.565% | 25,702,912 |
| A5 | 65536 | FP32/BF16 | 否 | 11719.4/11779.9 | +0.517% | 12.105/11.919 | -1.540% | 17,315,328 |
| A5 | 65536 | FP32/BF16 | 是 | 13094.2/13150.0 | +0.427% | 13.252/13.036 | -1.634% | 25,702,912 |
| A5 | 65536 | FP32/FP32 | 否 | 11805.2/11767.5 | -0.319% | 11.841/11.692 | -1.259% | 17,315,328 |
| A5 | 65536 | FP32/FP32 | 是 | 12911.6/13059.5 | +1.145% | 13.428/13.208 | -1.642% | 25,702,912 |

该轮两平台各 8 个设备二进制的 `.text` 指令段与上一轮逐一完全一致。
源文件改名使整段封装摘要发生变化，复用诊断的依据仅为逐 kernel 指令段相同。
Host context、缓存和启动资源管理函数体保持不变；公开入口的布局、元数据和组合调度从 Python 移入 C++，
该轮已完整重跑 Python、ATK、独立流、元数据更新和模型任务，并复现默认 OFF 的相同基线构建问题。
两端各核对 19 个源文件摘要；默认 OFF 检查后逐字节确认 ON 扩展恢复。以下 32 项设备内存专项
沿用上一轮的真实记录，未将其表述为该轮重新运行或新 Host 入口的专项检查。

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

该次 diff 静态检视为 0 error / 0 warning；Python 语法、JSON 解析和 `git diff --check` 通过。
A3 已通过 KDA 正向及 Prepare/H/Finalize 依赖的 OPP 编译与 ACLNN 头文件一致性检查，
生成 `fla_npu_linux-aarch64.run`；命令为
`bash build.sh --pkg --soc=ascend910_93 --ops=chunk_kda_fwd --vendor_name=fla_npu -j4`。
A3 未执行设备运行，其它 CANN/Torch 版本未实测；仓库正式 NPU CI 另按 PR 当前 head 执行。
