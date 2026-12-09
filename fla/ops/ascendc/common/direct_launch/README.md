# CANN direct stage launcher 与公开入口适配

## 公开入口与构建 bundle

四个既有 Python 签名和返回值见 [接口定义](../../../../../docs/architecture/direct-launch/01-interface.md)。
`FLA_NPU_KERNEL_LAUNCH=direct` 在这些函数的内部切换提交方式，仍使用原生产 Host tiler；
缺少 stage/arch/key/dtype 的编译实例会报错。默认 `aclnn` 是同输入泛化精度的对照基线。

```bash
source /usr/local/Ascend/cann/set_env.sh
python fla/ops/ascendc/common/direct_launch/build_bundle.py \
  --soc ascend910b \
  --config fla/ops/ascendc/common/direct_launch/smoke-a2.json \
  --tiling-library /absolute/current-build/libcust_opmaster_rt2.0.so \
  --out /absolute/direct-bundle
FLA_NPU_KERNEL_LAUNCH=direct FLA_NPU_DIRECT_LIBRARY_PATH=/absolute/direct-bundle python application.py
```

A5 改用 `--soc ascend950` 和 `smoke-a5.json`。这两份配置仅覆盖小规模 smoke 的实例；
它们不是所有合法 shape/开关的发布配置。泛化时按 Host 报出的实际 key 补充原模板参数。
`regression-a2.json` / `regression-a5.json` 记录本轮泛化和 F1/V1 对照使用的 bundle 实例，
以相应配置替换 smoke 配置可复现这些实例的构建；测试范围与原接口拒绝场景见验证记录。
每次构建使用新的输出目录，构建成功后再切换 `FLA_NPU_DIRECT_LIBRARY_PATH`。
库、Host tiler、OPP 与 Python 必须来自匹配的源码和 CANN 环境。
`manifest.json` 记录完整实例身份及库 SHA256，只有所列实例全部构建成功才发布。
`tiling_api.h/.cpp` 只桥接张量描述符和原属性，不引入 ATen/torch_npu C++ ABI。

公开调用链新增 Prepare/FwdO/KDA Finalize 等实例，见 `generate.py` 中完整 catalog。
以下保留原始独立 stage 的 ABI 说明，不能直接套用成 Python 参数顺序。

## 接口

[`FlaDirectLaunchStage`](stage_api.h) 接收 `block_dim`、TilingKey、设备参数数组、
含 CANN 系统前缀的 workspace、设备 tiling 地址和 stream。envelope 与参数数组为
调用期间有效的 Host 内存；数组中的设备存储必须保留到 stream 执行完成。
返回 0 表示 envelope/key 检查通过且启动表达式已返回；原型没有单独传回 CANN
enqueue 状态，调用方还须检查运行时错误及流/事件完成状态。

`struct_size=sizeof(FlaDirectStage)`、`reserved=0`；workspace、tiling、stream
必须非空。非法 envelope 返回 1，未编译的 key 返回 2。库不分配、不复制、不同步，
不保存全局 device/stream/参数指针。并发调用必须使用独立 scratch。

每份库只包含一个 stage/key/template/dtype 实例，均导出同一 C 符号。
参数数组严格遵循原 device 入口顺序，不含末尾的 workspace 和 tiling：
下表列出历史独立诊断的十项子集；公开链新增 Prepare/Finalize/FwdO 的契约由完整 catalog 提取并核对。

| `--stage` | 参数数量 | key / template | 目标架构 |
| --- | ---: | --- | --- |
| `kda_fwd` | 23 | key=2 | DAV_2201 / DAV_3510 |
| `kda_bwd` | 25 | 显式选择 key=1/2/3/4 | 同上；需按生产 L0 选择 gate-post 链 |
| `kda_gate_bwd_post` | 9 | 显式选择 key=1/3 | DAV_2201 / DAV_3510 |
| `gdn_fwd_arch35` | 20 | key=1 | DAV_3510 |
| `gdn_fwd_arch22` | 20 | 显式选择 key=1/3/100/101/102/103 | DAV_2201 |
| `gdn_bwd_intra` | 12 | STRATEGY/G/MAIN/GATE/BETA | DAV_2201 / DAV_3510 |
| `fwd_h` | 11 | gate dtype、V、GK、exp2、state、final、dense | 同上 |
| `bwd_dhu` | 14 | Q/g dtype、V、GK、dO layout | 同上 |
| `gdn_bwd_finalize_arch35` | 21 | Q/g dtype、norm、sigmoid、exp2 | DAV_3510 |
| `gdn_bwd_finalize_arch22` | 21 | 上述参数及 MHA owner | DAV_2201 |

QKV 固定 BF16、K=V=128。KDA forward 的 `g` 固定 FP32，KDA backward 的 `gk`
也为 FP32；公开入口需要的 BF16 gate 转换不在该 stage 中完成。
KDA 的 `--beta` 选择 BF16/FP32；KDA backward 及 gate-post 的 `--raw-g` 选择 BF16/FP32。
本 catalog 的 GDN forward numeric-key 实例读取 FP32
`beta/raw_g`，其中 beta 为 `[B,HV,T]`；raw_g 在 arch35 key=1 和 arch22 key=1
为 `[B,HV,T]`，在 arch22 key=3/100/101/102/103 为 `[B,T,HV]`。
不能把公开入口的 BF16 beta/g 地址直接传入这些实例；公开 L2 的转换不在此 launcher 中。
GDN backward 的 dtype 由对应 template 参数决定；对 GDN 指定非默认 `--beta`
会报错，不能用一个被忽略的选项表达 dtype。
完整参数顺序和编译参数合法值在 [`generate.py`](generate.py) 的显式 catalog；
[`tests/test_cann_direct_launcher.py`](../../../../../tests/test_cann_direct_launcher.py)
独立核对十项原入口的参数顺序。可选设备指针必须与匹配 tiling 的标志一致。

`arguments` 的完整位置契约如下；`workspace` 和 `tiling` 单独放在 envelope 中：

```text
kda_fwd:
  q,k,v,g,beta,a_log,dt_bias,initial_state,cu_seqlens,chunk_indices,
  attn_out,final_state,gk,aqk,akk,w,u,qg,kg,v_new,h,qg_scaled,u_seed
kda_bwd:
  q,k,v,beta,gk,Aqk,Akk,w,qg,kg,v_new,h,d_o,raw_g,a_log,dt_bias,
  cu_seqlens,chunk_indices,dq,dk,dv,db,dg,dA,dbias
kda_gate_bwd_post:
  dg_act,raw_g,a_log,dt_bias,cu_seqlens,chunk_indices,dg,dA,dbias
gdn_fwd_arch22 / gdn_fwd_arch35:
  q,k,v,beta,a_storage,raw_g,gk,initial_state,cu_seqlens,chunk_indices,
  o,final_state,g_cumsum_bth,A,q_hat,k_hat,q_rstd,k_rstd,h,beta_eff
gdn_bwd_intra:
  q,k,v,g,beta,a,dO,cuSeqlens,chunkIndices,w,u,dvLocal
fwd_h:
  k,w,u,g,gk,initial_state,cu_seqlens,chunk_indices,h,v_new,final_state
bwd_dhu:
  q,k,w,d_o,dv,g,gk,h0,dht,cu_seqlens,chunk_indices,dh,dh0,dv2
gdn_bwd_finalize_arch22 / gdn_bwd_finalize_arch35:
  q,k,v,v_new,dO,du,g,beta,h,dh,A,q_rstd,k_rstd,beta_raw,
  cu_seqlens,chunk_indices,dq,dk,dv,dbeta,dg
```

这些是原 L0 device 参数，不能按同名 Python Tensor 直接套用。尤其原 KDA backward
fused stage 的 `dq/dk/db/dg/dA/dbias` 地址存放 FP32，`dv` 为 BF16；A5 公开 V2 的
dtype/layout 整理由其 L2 组合链完成，不能直接把 BF16 输出地址传给该 fused stage。
KDA forward 的 `qg_scaled/u_seed` 和 GDN forward 的 `a_storage` 属于内部计算存储，
是否可为空及容量必须按原 tiling 对应分支确定；该原型不会自动生成这些缓冲。

KDA backward 在 A2 的 gate 链需复用生产 L0 的两段调度：fused tiling 设置
`use_gate_in_kernel=false,defer_gate_post=true`，随后以相同 stream 提交
`kda_gate_bwd_post`，`input_scanned=false`，dg 原地读写。只启动 fused stage
不能保证 raw-g、A_log、dt_bias 的梯度完整。post stage 使用原 production plain tiling。

这仍是内部启动边界：需要可信且匹配的原 Host tiling，不包含完整 L2 校验、缓冲区
容量检查、完整算子 SDK 或有界 workspace planner。完整提案先读
[`01-interface.md`](../../../../../docs/architecture/direct-launch/01-interface.md)，
再读 [`02-design.md`](../../../../../docs/architecture/direct-launch/02-design.md)。
公开 direct 调度见 `_direct_ops.py` 与 `_direct_kda.py`；平台通过原生 NpuArch 选择。

## 构建

bundle 是显式运行的开发工具；默认 wheel 不捆绑全部模板实例，公开 Python direct 路径按配置加载。需要 CANN 9.2 的
`bisheng -xasc`、g++ 和仓库要求版本的 Catlass headers，依赖获取见
[`catlass.cmake`](../../../../../cmake/third_party/catlass.cmake)。

```bash
source /usr/local/Ascend/cann/set_env.sh
BUILD_DIR="$PWD/work-direct"
mkdir -p "$BUILD_DIR"
python fla/ops/ascendc/common/direct_launch/build.py \
  --stage kda_bwd --soc ascend950 --key 1 --beta fp32 --raw-g fp32 \
  --out "$BUILD_DIR/libkda_bwd.so"
python fla/ops/ascendc/common/direct_launch/build.py \
  --stage fwd_h --soc ascend950 --param USE_EXP2=0 \
  --out "$BUILD_DIR/libfwd_h.so"
python fla/ops/ascendc/common/direct_launch/build.py \
  --stage gdn_fwd_arch22 --soc ascend910b --key 1 \
  --out "$BUILD_DIR/libgdn_fwd_arch22.so"
```

`--soc=ascend910b` 对应 DAV_2201，`--soc=ascend950` 对应 DAV_3510。
numeric-key stage 多 key 时必须显式传 `--key`；template stage 通过安装的 CANN
`GET_TPL_TILING_KEY` 从原模板头编码 key，不复制 CANN 的位布局。可重复传
`--param NAME=INTEGER` 覆盖 catalog 默认值；非法值、重复/未知参数以及未注册的
Intra varlen/G_KEY=5 组合会拒绝。template stage 的可选 `--key` 只用于核对编码结果。

生成器读取原 device 函数体并包含原 helper，不维护算法副本。它仅接受明确登记的入口数量及架构索引，并拒绝非 GM_ADDR 参数。在 CANN 头之前设置 `TILING_KEY_VAR`，原 helper 仅进入 device
编译 pass，避免把 A5 VF intrinsic 交给 Host 编译。保留 `--cce-auto-sync=off`。

KDA fwd 的 scalar wire、FwdH 已有 plain wire（含 32 项数组）均先逐字段对照真实
CANN serializer；其余 stage 复用原 kernel 的 plain struct。未建模的 nested/array
wire 拒绝继续生成。`.cpp`、key encoder、ABI checker 是输出目录中的构建产物。
仅当编译成功，才原子替换目标 `.so`。

## 验证边界

实际编译、设备诊断、公开入口基线与未完成项见
[`validation.md`](../../../../../docs/architecture/direct-launch/validation.md)。
复现脚本见 [`tests/cann_direct_launch`](../../../../../tests/cann_direct_launch/README.md)。
A2 的交叉编译不代表 A2 设备执行通过；最小 stage 诊断不代表四个 issue 验收通过。
正式验收仍需从 `fla_npu.ops.ascendc` 执行全部原用例，并实测目标模型性能、峰值
显存、确定性和 mssanitizer。
