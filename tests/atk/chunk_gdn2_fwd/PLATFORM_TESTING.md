# GDN2 平台构建与正确性复测

2026-11-18：A2/ascend910b、A3/ascend910_93、A5/ascend950 的四工程包均已构建。
A3在myenv的31例/341项CT L1复测已全部通过。
A2/A3共用arch22；A5使用arch35 Cube与共享GDN2 Vector数学。A5尚未在实机运行，
由用户独立测试。当前机器只验证A3，环境按用户要求使用myenv、CANN9.0.0-beta.1。

## 已保存的产物

本机 `runs/platform_builds_20261118/` 保存：

| 路径 | 内容 |
| --- | --- |
| `a2/fla_npu_linux-aarch64.run` | A2四工程OPP包，不能在A3上当作A2实机验证 |
| `a5/fla_npu_linux-aarch64.run` | A5四工程OPP包 |
| `a3-current/fla_npu_linux-aarch64.run` | 本轮A3包 |
| 各平台 `package_audit.json`、`build.log` | 包/内核SHA256与完整构建日志 |
| `gdn2_fixed_fla_inputs_20261118.tar.gz` | 14组固定输入及FLA参考输出，约26 MiB |
| `reference_bundle_manifest.json` | 输入/参考文件与压缩包SHA256 |

以上 `runs/` 产物被git忽略，需要复制到测试机。参考包来自固定FLA commit
`b0de6fc886300ef99b019591cd67abca3f77527b` 在A3上的真实执行；可用于A5数值复测，
不构成A5性能基线。独立CPU FP64标杆在测试机按相同输入重新计算，不从DUT生成。
若需A5当地FLA参考，按[RUNS.md](RUNS.md)用相同版本重新采集并保留原参考。

## 安装与执行

测试环境需要当前版本的Stable wrapper/适配库，以及CT0.6.1。
旧fla_npu 1.0.0不包含新入口；只安装OPP不会更新Python和Stable代码。
新建环境/需要更新适配时按仓库[开发者指南](../../../docs/开发者指南.md)构建目标平台完整wheel，
使用四个工程过滤：

```bash
source /home/liufujiang/miniconda3/etc/profile.d/conda.sh
conda activate myenv
source /usr/local/Ascend/cann/set_env.sh

FLA_NPU_SOC=ascend950 \
FLA_NPU_OPS=chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize \
python -m pip wheel --no-build-isolation --no-deps . -w dist
```

安装对应的新wheel后，普通kernel迭代用 `bash build.sh --soc=ascend950 --pkg
--vendor_name=fla_npu --ops=chunk_gdn2_fwd,chunk_gdn2_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize`，
再执行标准run包 `--install`。也可安装上表已交叉编译的A5包。仅安装匹配本机的SoC包。
按 `scripts/verify_libcust_opapi_md5.py` 核对opapi及本轮6个内核文件，不使用旧进程继续测试。

source当前安装环境中 `fla_npu/opp/vendors/fla_npu_transformer/bin/set_env.bash`。
在仓库根目录解包参考数据，并选择一个新输出目录：

```bash
mkdir -p tests/atk/chunk_gdn2_fwd/runs/replay_refs

tar -xzf tests/atk/chunk_gdn2_fwd/runs/platform_builds_20261118/gdn2_fixed_fla_inputs_20261118.tar.gz \
  -C tests/atk/chunk_gdn2_fwd/runs/replay_refs

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python \
  tests/atk/chunk_gdn2_fwd/dev/run_platform_matrix.py \
  --reference-root tests/atk/chunk_gdn2_fwd/runs/replay_refs \
  --output-dir tests/atk/chunk_gdn2_fwd/runs/a5_smoke \
  --device 0 --matrix smoke
```

smoke为6例；通过后以新输出目录运行 `--matrix representative`，共31例/341项输出CT L1。
矩阵覆盖BF16/FP16、D64/D128、四布局、非连续输入、softplus/safe raw-g、无初始状态及
BF16/D128三算子分支。最后一例在关闭norm时令epsilon=2e-6，只触发三算子选路，数学输入值不变；
脚本明确记录这一属性差异。model13使用其shape，但打开保存输出用于精度检查，不是性能验收。

脚本串行发射NPU任务，每个小用例子进程65秒超时即停止；不在同卡并行运行其它GDN2测试。
每例保存NPU日志、输入manifest、DUT输出、11项完整CT报告，汇总为 `summary.json`。
失败后保留整个输出目录，先定位最早差异Stage，不放宽CT阈值。

这是开发正确性复测，不能替代正式ATK、全部27个模型case、A2/A5物理平台结论或性能验收。
需要逐Prepare Stage定位时，沿用[RUNS.md](RUNS.md)中的C++ probe与S0→S7截止采数入口；
A5使用同一FP32 relay/trace合同，不能再按旧arch35低精度slot解码。

当前工作树最后一次 `build_out/` 构建为A5。当前A3机器已安装并验证的包保留在
`runs/platform_builds_20261118/a3-current/`；A3安装请选择该目录中的包。
