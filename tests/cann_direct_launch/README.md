# KDA / GDN 调用方式迁移对照

`compare_aclnn.py` 从公开 `fla_npu.ops.ascendc` 入口对比原 ACLNN 与直接启动。
同一份 CPU 输入分别克隆到设备；反向共享一份 ACLNN 前向缓存。
逐项核对输出数量、shape、dtype、None、有限值、完整数值、别名及输入更新，保存输入哈希与全部张量。
双方都 NaN/Inf 不能通过。默认 `rtol=atol=0`；非零容差必须显式指定，不能按观测差异反推。
本套是用户要求的迁移回归；原 ATK JSON、CPU 标杆和值域/混合容差保留。

```bash
export FLA_NPU_DIRECT_LIBRARY_PATH=/absolute/direct-bundle
python tests/cann_direct_launch/make_matrix.py --out /absolute/cases
python tests/cann_direct_launch/compare_aclnn.py \
  --matrix /absolute/cases --out /absolute/results --device 0
# 单例独立进程复现，避免前一个设备错误影响后续：
python tests/cann_direct_launch/compare_aclnn.py \
  --case /absolute/cases/gdn_fwd_dense.json --out /absolute/replay --device 0
```

矩阵含四个函数的 GVA R=1…16（HK=3）、dense/varlen、四种布局、尾块、两种 gate/beta dtype、
保存/重算、norm/sigmoid、初态和状态方向。原接口拒绝的组合也保留，不能计为通过。
每例输出 `comparison.json` 与 `tensors.pt`，批量输出 `summary.json`；任一项未通过则退出 1。
批量执行复用进程以减少导入成本；设备错误或不一致应使用 `--case` 在新进程复现。
命令前需准备匹配的 wheel/OPP、Host tiler 和包含所需实例的 bundle，见
[构建说明](../../fla/ops/ascendc/common/direct_launch/README.md)。

模型形状和探索性性能/内存测量：

```bash
python tests/cann_direct_launch/make_matrix.py --model-shapes --out /absolute/models
python tests/cann_direct_launch/compare_aclnn.py \
  --case /absolute/models/gdn_bwd_V1.json --out /absolute/model-results/gdn_bwd_V1
# 精度通过后，在空闲设备上执行；同一例的两个后端共享参数与输入哈希。
python tests/cann_direct_launch/benchmark_aclnn.py \
  --case /absolute/models/gdn_bwd_V1.json --out /absolute/benchmark/gdn_bwd_V1.json \
  --warmup 3 --repeats 10
```

F1 为 B1/HK16/HV32/T11264；V1 为 packed T65536、64 条长度 1024 的序列，K=V=128、C64。
每例使用独立进程，保存六个可执行模型例的完整精度输出；KDA backward 两例原接口拒绝 R=2，仍保留错误报告。
benchmark 报告 wall/event 各次采样和中位数，不输出性能达标 PASS。
正式性能验收仍须按仓库规则使用 `msprof op_summary` 的 `Task Duration(us)`，固定所有目标 kernel 的聚合方式。
内存统计为 Torch allocated 的调用峰值减调用前分配量，包含公开输出，未计驱动侧分配；
两后端之差单独报告，不能据此宣称完整的 200M 要求已满足。
数值报告中的 `bitwise_equal` 字段使用 `torch.equal`，表示逐元素精确相等，正负零视为相等。

下面的 `*_smoke.py`/`diagnose.py` 是历史独立 stage 开发诊断，记录原始误差，不能当作公开接口验收。
实际结果和未完成项见 [验证记录](../../docs/architecture/direct-launch/validation.md)。

在仓库根运行，使用 CANN 9.2、g++、Python/PyTorch/torch_npu，以及
[launcher 构建说明](../../fla/ops/ascendc/common/direct_launch/README.md) 中的 Catlass 依赖。
所有产物写入自己创建的目录。以下实例选择 A5，实际执行结果见
[validation.md](../../docs/architecture/direct-launch/validation.md)。

```bash
source /usr/local/Ascend/cann/set_env.sh
BUILD_DIR="$PWD/work-direct-smoke"
mkdir -p "$BUILD_DIR"
python fla/ops/ascendc/common/direct_launch/build.py \
  --stage kda_fwd --soc ascend950 --beta fp32 \
  --out "$BUILD_DIR/libkda_fwd_fp32.so"

g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=0 \
  -I. -I"$ASCEND_HOME_PATH/include" \
  fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -ltiling_api -lregister -lplatform \
  -lgraph -lgraph_base -lge_common -lopp_registry -lunified_dlog -lc_sec -lmetadef \
  -o "$BUILD_DIR/libkda_fwd_tiling.so"
g++ -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI=0 \
  -I"$ASCEND_HOME_PATH/include" tests/cann_direct_launch/tiling_smoke.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -ltiling_api -lregister -lplatform \
  -lgraph -lgraph_base -lge_common -lopp_registry -lunified_dlog -lc_sec -lmetadef -ldl \
  -o "$BUILD_DIR/tiling_smoke"

# SOC_INSTANCE 必须是当前设备对应的平台库实例名；此值是本次 A5 验证的实例。
SOC_INSTANCE=Ascend950PR_957c
"$BUILD_DIR/tiling_smoke" "$BUILD_DIR/libkda_fwd_tiling.so" "$SOC_INSTANCE" \
  "$BUILD_DIR/tiling.bin" "$BUILD_DIR/metadata.json"
python tests/cann_direct_launch/smoke.py --device 0 \
  --library "$BUILD_DIR/libkda_fwd_fp32.so" --tiling "$BUILD_DIR/tiling.bin" \
  --metadata "$BUILD_DIR/metadata.json" --save "$BUILD_DIR/smoke.pt"
python tests/cann_direct_launch/diagnose.py --input "$BUILD_DIR/smoke.pt" \
  --report "$BUILD_DIR/numeric-diagnostic.json"
```

Fixture 仅覆盖 B=1、T=64、HK=HV=1、K=V=128、BSND、BF16 QKV、FP32 g/beta、
无初态、无 packed、无 gate/norm/sigmoid 融合。seed=20260810；QKV 均匀分布
`[-0.1, 0.1)`，g=-0.01，beta=0.5，scale=0.125。
这组开发输入不替代或修改正式 ATK 用例。

`diagnose.py` 从现有 KDA forward ATK executor 读取未修改的六个数学函数，复用其
FP64 公式检查已保存输入；不加载 ATK runner，也不执行 `mixed_tolerance_bm`。
报告三个已请求输出的完整数组误差和非有限值数量，不输出精度 PASS/FAIL。

Host fixture 加载并运行原 production tiler，不手写 workspace offsets。其 ContextBuilder
绕过了 L2 校验，且需要按原 tiler 预期保留 double scale 的八字节 payload；它不能用于
生产参数整理。输出为完整序列的原 workspace 规划；小 case 的分配字节数不能证明
目标模型的 200M 峰值要求。

## GDN forward 与 backward

两个 `*_tiling_smoke.cpp` 从同一次源码构建的 `libcust_opmaster_rt2.0.so` 加载原 tiler。
`liboptiling.so` 的兼容 stub 不提供此 registry。先按上文的 g++ 链接参数编译 fixture，
GDN forward 的 fixture 另加 `-I.`；为每组 tiling 单独创建输出目录。

```bash
mkdir -p "$BUILD_DIR/gdn-fwd-tiling" "$BUILD_DIR/gdn-bwd-tiling"
"$BUILD_DIR/gdn_tiling_smoke" "$TILING_LIBRARY" "$SOC_INSTANCE" \
  "$BUILD_DIR/gdn-fwd-tiling/tiling.bin" "$BUILD_DIR/gdn-fwd-tiling/metadata.json"
python tests/cann_direct_launch/gdn_smoke.py --device 0 \
  --library "$BUILD_DIR/libgdn_fwd_arch35.so" \
  --tiling "$BUILD_DIR/gdn-fwd-tiling/tiling.bin" \
  --metadata "$BUILD_DIR/gdn-fwd-tiling/metadata.json" --report "$BUILD_DIR/gdn-fwd.json"
"$BUILD_DIR/gdn_bwd_tiling_smoke" "$TILING_LIBRARY" "$SOC_INSTANCE" \
  "$BUILD_DIR/gdn-bwd-tiling"
python tests/cann_direct_launch/gdn_bwd_smoke.py --device 0 \
  --libraries "$BUILD_DIR" --tiling "$BUILD_DIR/gdn-bwd-tiling" \
  --forward-data "$BUILD_DIR/gdn-fwd.pt" --report "$BUILD_DIR/gdn-bwd.json"
```

`TILING_LIBRARY` 必须指向当前源码正常构建的 tiling registry 库。库名分别为
`libgdn_bwd_intra.so`、`libfwd_h.so`、`libbwd_dhu.so`、
`libgdn_bwd_finalize_arch35.so`。Intra/Dhu 使用默认参数，FwdH 和 Finalize 均以
`--param USE_EXP2=0` 编译，与 fixture 的自然指数约定一致。四段在同一 current stream
依次提交，workspace 分配为各 stage 需求的最大值，tiling 和库保留到流完成。

固定 B=HK=HV=1、T=64、K=V=128、BNSD；forward 的 QKV/beta 为 BF16，g 为 FP32。
seed=20260810；QKV 为 [-0.05,0.05)，g/beta 为 [-1,1)。forward 复用原 FP64
递推标杆；backward 使用相同输入和 seed=20260811 的 BF16 dO，对 FP64 递推自动求导。
所有已请求输出完整比较，保存 `.json` 原始误差及 `.pt` 输入/输出/中间量。
当前只在非有限值或未写入输出时失败，没有自定义精度 PASS 阈值。

GDN forward 的 Host fixture 还可在四个原参数后增加 `HK HV`，例如：

```bash
"$BUILD_DIR/gdn_tiling_smoke" "$TILING_LIBRARY" "$SOC_INSTANCE" \
  "$BUILD_DIR/tiling.bin" "$BUILD_DIR/metadata.json" 3 9
```

省略时仍为 HK=HV=1。metadata 显式记录两个头数，`gdn_smoke.py` 按它们分配 Q/K、V
及全部请求输出，并使用原独立 FP64 GVA 递推完整比较。参数只扩展开发诊断的头映射覆盖，
其余 shape、seed、值域、dtype 和误差记录方法沿用上述设置；没有新增精度通过阈值。
backward fixture 仍固定 HK=HV=1，应使用其原单头 forward 保存值。

### A2 使用方式

A2 必须在原生 Host 架构上重新构建共享库；x86_64 Host 的 DAV_2201 交叉编译产物
不能直接在 aarch64 Host 加载。使用 CANN 9.2.1 和仓库锁定的 Catlass commit
`3a6b66970ea1469fb566eb5f50afa9a469606e92`，并检查健康、空闲的物理卡。

GDN forward 构建改用 `--stage gdn_fwd_arch22 --soc ascend910b --key 1`。
同一个 `gdn_tiling_smoke.cpp` 根据 Host platform 的 `GetCurNpuArch()` 读取对应的
H/O/trailer 结构，并在 metadata 中记录 `npu_arch`；不能套用 A5 的结构偏移。
`SOC_INSTANCE` 使用当前设备对应的平台库实例名。

GDN backward 的 Intra、FwdH、Dhu 均以 `--soc ascend910b` 重建；最后一段使用
`--stage gdn_bwd_finalize_arch22 --soc ascend910b --param USE_EXP2=0`。
FwdH 同样设置 `--param USE_EXP2=0`。运行时增加
`gdn_bwd_smoke.py --finalize-stage gdn_bwd_finalize_arch22`，其余 fixture 输入与
FP64 标杆保持相同。这些命令是开发诊断，实际执行状态见
[validation.md](../../docs/architecture/direct-launch/validation.md)。

本 dense T64 A2 case 的生产 tiler 选择 FwdH `DENSE_T16=1` 和 Finalize
`ENABLE_MHA_OWNER=1`，因此还需分别添加对应 `--param`。以实际 metadata 和
CANN encoder 核对 key，不可将 A5 的默认模板用于 A2 tiling。

## KDA backward

```bash
mkdir -p "$BUILD_DIR/kda-bwd-tiling"
"$BUILD_DIR/kda_bwd_tiling_smoke" "$TILING_LIBRARY" "$SOC_INSTANCE" \
  "$BUILD_DIR/kda-bwd-tiling"
python tests/cann_direct_launch/kda_bwd_smoke.py --device 0 \
  --library "$BUILD_DIR/libkda_bwd.so" --tiling "$BUILD_DIR/kda-bwd-tiling" \
  --report "$BUILD_DIR/kda-bwd.json"
```

此 fixture 为 dense/saved-cache、B=HK=HV=1、T=64，key=1，FP32 beta/raw_g，
safe gate、lower_bound=-0.1。复用既有 `bwd_reference.py` 构造一致的 CPU caches，
并用独立 FP64 递推自动求导产生七项梯度；不调用 NPU forward。
固定 seed=20260812，输入生成与值域完整沿用该开发标杆；这不是正式 ATK profile。
当前未覆盖 GVA、varlen、重算、初态、norm 或 dtype 全组合。

A2 使用生产 L0 的 gate-post 链：编译
`--stage kda_gate_bwd_post --soc ascend910b --key 1 --raw-g fp32`；运行
`kda_bwd_tiling_smoke ... --gate-post`，再向 `kda_bwd_smoke.py` 传入
`--gate-post-library "$BUILD_DIR/libkda_gate_bwd_post.so"`。fixture 从原 registry
分别取得 fused 和 post tiling，按生产属性设置 deferred gate，两个 stage 在相同
current stream 提交并保留所有存储至同步。默认不传该参数的 A5 诊断保持原调度。
