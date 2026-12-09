# KDA / GDN direct launcher 开发诊断

本目录验证独立 KDA/GDN forward/backward stage 的最小启动，并记录完整输出的原始误差。
不运行公开 `fla_npu.ops.ascendc`，不建立精度、性能、显存峰值或确定性验收结论。
正式验收仍须使用已有 ATK 资产和公开入口，不替换其输入值域或精度标准。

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
