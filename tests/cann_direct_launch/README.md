# KDA direct launcher 开发冒烟

本目录只验证独立 KDA forward 原型能够启动，并检查三个输出全部有限。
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
