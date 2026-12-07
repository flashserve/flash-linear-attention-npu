# CANN direct stage launcher 原型

## 接口

当前可构建的接口只有 [`FlaDirectLaunchStage`](stage_api.h)。它接收明确的
`block_dim`、TilingKey、设备参数数组、含 CANN 系统前缀的 workspace、设备 tiling
地址和 `aclrtStream`。所有设备存储属于调用者，必须在该 stream 完成前保持有效。
返回 `0` 只表示已提交调用；异步设备错误由调用者通过 CANN 的流/事件接口获取。

当前唯一实例为 `kda_fwd`，q/k/v 固定 BF16，beta 在编译时选择 BF16 或 FP32，
g 的类型由原 tiling 的 `gateDataType` 指定。只接受原 kernel 的 TilingKey `2`。
调用者必须先使用匹配版本的原 host tiler 生成并校验 metadata；本原型没有完整的
L2 参数校验、内存容量校验或 workspace planner，不能把任意字节当作合法 tiling。

参数数组严格依照原 device 入口，不包含最后的 workspace 和 tiling：

```text
q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens, chunk_indices,
attn_out, final_state, gk, aqk, akk, w, u, qg, kg, v_new, h, qg_scaled, u_seed
```

可选指针是否为空必须与 tiling 中的对应标志一致。`struct_size` 必须等于
`sizeof(FlaDirectStage)`，`reserved=0`；参数数量为 23。非法 envelope 返回 `1`，
未编译的 TilingKey 返回 `2`。参数数组本身只需在调用期间有效；其中的设备存储则需
保持到执行完成。每个并发执行使用独立 workspace。

完整四算子的拟定接口与详设从
[`01-interface.md`](../../../../../docs/architecture/direct-launch/01-interface.md)
开始，随后为
[`02-design.md`](../../../../../docs/architecture/direct-launch/02-design.md)。
其中的 `launch_backend` 和四项完整 SDK 是提案，尚未实现。

## 构建

这是显式运行的开发原型，当前不进入 wheel，也没有接入公开 Python/Stable 路径。
需要 CANN 9.2 的 `bisheng -xasc`、g++ 及仓库要求版本的 Catlass headers。
Catlass 的版本与获取方式以 [`catlass.cmake`](../../../../../cmake/third_party/catlass.cmake)
为准；正常仓库 CMake 配置会准备该依赖。

```bash
source /usr/local/Ascend/cann/set_env.sh
python fla/ops/ascendc/common/direct_launch/build.py \
  --stage kda_fwd --soc ascend950 --beta fp32 \
  --out /absolute/build-directory/libkda_fwd_fp32.so
```

`--soc=ascend910b` 选择 DAV_2201，`--soc=ascend950` 选择 DAV_3510；A2 的设备
验证尚未完成。`--beta=bf16` 选择另一个独立动态库。构建先用已安装 CANN 的真实
serializer 检查全部 tiling 字段及大小，再编译 kernel。检查失败就停止，避免继续
使用有歧义的 wire layout。生成的 `.cpp`、ABI 检查程序与动态库都留在输出目录。

生成器复用原 device 文件中的函数体，拒绝多个 device 入口、非 GM_ADDR 参数和
尚未建模的数组/嵌套 tiling。生成文件不是独立维护的算法副本。launcher 没有
ATen、c10、torch_npu C++ 或 CPython 依赖，也没有显式张量分配、转换和同步。
编译保留原 kernel 的 `--cce-auto-sync=off` 同步约定。
编译前固定 `TILING_KEY_VAR=2`，避免 bisheng 的默认 key 选择空的 A5 分支。
只有编译成功才原子替换目标动态库。

## 验证状态

开发期结果、实际失败与未完成验收项见
[`validation.md`](../../../../../docs/architecture/direct-launch/validation.md)。
可复现的单 case 开发冒烟见
[`tests/cann_direct_launch`](../../../../../tests/cann_direct_launch/README.md)。
这不是四个 issue 的完成声明。正式验收必须从 `fla_npu.ops.ascendc` 运行全部
精度用例，并完成两组目标模型的性能、显存和确定性测试。
