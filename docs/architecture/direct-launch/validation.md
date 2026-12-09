# 开发验证记录：四项 issue 尚未完成验收

接口/实现依据：`da487f99bcdcc73a65ffb61773eb45d41d2a91c2`。
2026-12-08 同步查询的 upstream main 为 `1358c20accd3abf6104938bb1e40c4fa0ddc7a61`，
相对该依据仅增加 CI 变更，未合并到当前分支。
2026-12-09 再次查询为 `b5397b52ed36c643166ebc69a8ff5a954e1bca9d`，新增 CI/模型回归基础设施变更，
没有修改这四个算子的生产实现；当前分支仍以固定源码依据开发。

当前补充已接入四个公开 Python 入口的 direct 调度，复用生产 Host tiler，并以原 ACLNN
作同输入迁移对照。接口先读 `01-interface.md`；最新结果见第 8 节。下面保留早期独立
stage 诊断和默认 ACLNN 回归的历史证据，不能将其混作公开 direct 通过数。

## 1. 构建与 Host 检查

| 检查 | 实际结果 | 边界 |
| --- | --- | --- |
| 四函数签名与固定基线 AST 比较 | 4/4 一致 | 公开函数未改动 |
| `python tests/test_cann_direct_launcher.py` | 10/10 通过 | 解析、key/参数拒绝、十项 device 参数顺序 |
| `python tests/test_gdn_atk_summary.py` | 5/5 通过 | 完整 ID 集合不能掩盖失败的 ATK、summary 或缺失/错配角色审计 |
| 新增/修改 Python 文件语法检查 | 通过 | 不替代设备运行 |
| C11/C++17 header 编译 | 通过 | stage envelope 56 字节；不是完整 SDK 实现 |
| CANN serializer 全字段对照 | KDA fwd 328 字节、FwdH 400 字节通过 | FwdH 包括 32 项数组；其他 stage 直接复用原 plain struct |
| A5 新增六个 stage 编译 | 6/6 成功 | CANN 9.2.1、DAV_3510；仅下述选择的 key/template |
| A5 gate-post / Host fixture 补验 | 4/4 stage 编译、2/2 fixture 编译及 tiling 成功 | 当前代码；key=1/3 × FP32/BF16 raw_g；此项没有新增 A5 设备执行 |
| A2 七个 stage 交叉编译 | 7/7 成功 | 在 A5 Host 上以 DAV_2201 编译；没有 A2 设备执行结论 |
| A2 实机基础运算（2026-12-09） | 成功 | Ascend910B3 / aarch64 / CANN 9.2.1；验证 Tensor 运算、设备同步与 Host 回读；四算子诊断另列于第 3 节 |
| A2 原生四算子 wheel 构建 | 构建成功、隔离安装成功 | 构建汇总 wheel=0、stages=0；首轮 Catlass revision 失败记录保留 |
| A2 原生独立 stage 编译 | 11/11 编译实例成功 | 8 个 A2 相关 stage，包含 gate-post、生产 A2 模板及修复后 Finalize；不覆盖全部模板 |
| A2 benchmark 依赖 / Finalize 正常包 | 构建成功、正常 overlay 安装成功 | 与四算子 base wheel 分层安装；公开入口原 ATK 结果单列 |
| GDN GVA Host fixture | A2/A5 编译和 tiling 成功 | 支持显式 HK/HV；A5 补验 HK=3/HV=9，未新增 A5 数值执行 |
| A5 原基线四大算子及依赖的 wheel | 构建成功、隔离安装和四公开导入成功 | CANN 9.2.1；不包含 direct SDK，GDN O 仍为修复前源码 |
| A5 GDN O 修复后的四大算子及依赖 wheel | 构建成功，隔离安装成功 | CANN 9.2.1；公开路由仍为 ACLNN |

A5 编译选择：`kda_bwd(key=1)`、`gdn_fwd_arch35(key=1)`、`gdn_bwd_intra`、
`fwd_h`、`bwd_dhu`、`gdn_bwd_finalize_arch35`。KDA fwd/key=2 的独立编译和设备冒烟
此前在 CANN 9.2.0-beta.2 完成。GDN 自然指数 backward 另外编译了 USE_EXP2=0 的
FwdH 和 Finalize；其余使用 catalog 默认参数。

A2 编译选择：`kda_fwd(key=2)`、`kda_bwd(key=1)`、`gdn_fwd_arch22(key=1)`、
Intra、FwdH、Dhu、Finalize arch22。不能从这七份构建外推其他 key/template 已覆盖；
特别是生产 A2 KDA backward 还有 L2 组合路径，单个 fused 源文件编译不等于该完整路径。
第一次 A2 GDN 构建缺少显式 key，随后缺 solve_tri include，修正后重编成功；保留原失败记录。

构建使用原 CANN template encoder，不手写 key 位布局，保留 `--cce-auto-sync=off`。
standalone 仍有现有 Catlass duplicate inline、GM_ADDR Host cast 等 warning，未声明 warning 门禁通过。

原基线 wheel SHA-256：
`9d0e41e74c3c3e68299fe96d07a3b572b1e2fe89df02900ebaf8198029afb22a`。
三项小算子 benchmark 依赖另行构建成功，SHA-256：
`401719cf90f7fd055100db1f9456b602d38ebbe08eddfaaa72fdb0e54271d3e4`。
GDN O 修复后 wheel SHA-256：
`0f04901c51e87bf84521f671516c787e727dd691eee5d3d59adb975ebf370b5a`。
20 份设备构建/诊断相关源文件，以及修复 wheel 使用的两个 O epilogue 头文件，
与 A5 已验证提交 `393fa361531dd21ec30dec8c55ed96bc949d7f2e` 的源码按 LF 归一化后 SHA-256 逐项一致。
本轮新增 arch22 专用修复与 gate-post 诊断在 A2 验证，不把此前 A5 结果冒充为本轮全部源码的验证。
当前 gate-post 的 A5 四个编译组合及更新后的两份 Host fixture，使用
`06a6a28938af82a331303c883fbe88f501a4fd60` 的源码归档补验成功。
GDN fixture 得到 DAV_3510/wire=944；KDA fused/post 分别得到 wire=276/40。
该项仅验证 CANN 编译与 Host tiling；A5 四条数值诊断仍对应此前所列的实际执行源码。

## 2. A5 最小 direct 设备诊断

四组均为 B=HK=HV=1、T=64、K=V=128、C=64。输出预填 NaN，在同一 current stream
提交后同步；完整比较请求的输出。以下只有原始误差，没有自定义精度 PASS/FAIL 阈值，
不能计为公开 Python direct ATK 验收。输入生成器、正式值域、阈值和比较区域未修改。

### KDA forward

BSND，BF16 QKV、FP32 g/beta，seed=20260810；QKV 为 [-0.1,0.1)，g=-0.01，
beta=0.5，scale=0.125；无初态、packed、gate/norm/sigmoid 融合。使用原 ATK executor
的六个未修改 FP64 数学函数。blockDim=28、key=2、wire=328、workspace=34,112,512 bytes。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| o | 8192 | 0 | 1.313855e-5 | 1.767122e-6 | 0.003726777 |
| Aqk | 4096 | 0 | 4.713907e-5 | 4.342339e-6 | 0.002831054 |
| Akk | 4096 | 0 | 2.018088e-4 | 1.641884e-5 | 0.000239864 |

### KDA backward

Saved-cache，BF16 QKV、FP32 beta/raw_g，safe gate、lower_bound=-0.1、use_exp2=true，
seed=20260812。复用原 `bwd_reference.py` 的 CPU cache 和独立 FP64 递推自动求导。
没有 NPU forward 参与 golden。blockDim=28、key=1、wire=276、workspace=69,402,624 bytes。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dq | 8192 | 0 | 6.623981e-06 | 1.1034737e-06 | 0.0023785844 |
| dk | 8192 | 0 | 8.1111288e-06 | 1.0893207e-06 | 0.0023986477 |
| dv | 8192 | 0 | 1.5436303e-05 | 1.2493896e-06 | 0.0028952901 |
| db | 64 | 0 | 2.1011645e-05 | 6.1319467e-06 | 0.0026837257 |
| dg | 8192 | 0 | 1.6623599e-08 | 2.6480171e-09 | 0.0024710128 |
| dA | 1 | 0 | 4.9080808e-07 | 4.9080808e-07 | 0.024801483 |
| dbias | 128 | 0 | 3.0109009e-07 | 9.604172e-08 | 0.0024617533 |

### GDN forward：定位并修复正 gate 差值截断

BNSD、BF16 QKV/beta、FP32 g，seed=20260810；QKV 为 [-0.05,0.05)，g/beta 为 [-1,1)。
原 FP64 逐 token 递推为标杆。blockDim=28、key=1、wire=944、workspace=97,959,424 bytes。

修复前 O relative L2 为 **0.91418788**。W/U/v_new 分阶段诊断与 CPU 一致；把 CPU 的
O 指数改为 `exp(min(g_i-g_j,0))` 后，CPU 与设备 relative L2 变为 0.00338，定位到原
O epilogue 错误截断了合法正 gate 差值。修复仅对因果区域外先置零、取指数后再 mask，
因果区域保留完整差值；A5 VF 和 generic epilogue 同步处理。
同一输入、同一标杆重新编译后，结果如下：

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| o | 8192 | 0 | 1.5258789e-05 | 2.2580444e-07 | 0.0037334307 |
| g_cumsum | 64 | 0 | 9.5367432e-07 | 1.359731e-07 | 6.5248197e-08 |
| A | 4096 | 0 | 0.00390625 | 3.5467021e-06 | 0.0006963677 |

这组设备诊断只覆盖 A5 私有融合 O 的 C64 路径。后续公开矩阵已包含 C128 和尾块，
结果单独记录在第 4 节。2026-12-09 检查发现 arch22 使用单独的私有 epilogue 副本，
此前 generic 文件的修改没有覆盖该副本。本轮补齐两处分支并完成 A2 原生编译和设备诊断；
同一保存输入的前后对比见第 3 节，不能据此推断完整公开回归已通过。

### GDN backward 四段链

使用上述修复后 forward 的相同输入及 A，dO 为 seed=20260811 的 BF16 [-1,1)。
对独立 FP64 递推自动求导产生 dq/dk/dv/dbeta/dg。四段在同一流依次提交，无阶段间 Host
同步；库和设备 tiling 持有至最终同步。自然指数参数一致。

| stage | blockDim | CANN key | tiling 字节 | workspace 字节 |
| --- | ---: | ---: | ---: | ---: |
| Intra | 1 | 98 | 144 | 16,777,216 |
| FwdH | 1 | 2078 | 400 | 51,052,544 |
| Dhu | 1 | 7690 | 320 | 18,087,936 |
| Finalize arch35 | 1 | 7690 | 144 | 17,694,720 |

scratch 复用最大容量 **51,052,544 bytes**，不把四个互不并发阶段的需求相加。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dq | 8192 | 0 | 0.0001928313 | 5.9660383e-06 | 0.0035777241 |
| dk | 8192 | 0 | 0.00014430723 | 6.313212e-06 | 0.0038846118 |
| dv | 8192 | 0 | 0.00028443734 | 4.9714235e-06 | 0.0035540768 |
| dbeta | 64 | 0 | 4.7170048e-05 | 3.917885e-06 | 0.0041711166 |
| dg | 64 | 0 | 3.242133e-05 | 1.8346575e-05 | 0.0067875786 |

上表所有 workspace 值均为小 case 的分配容量，**不是峰值显存实测**，更不能代表 F1/V1。
四组诊断尚未覆盖完整 GVA 1…16、packed、初态、dtype/norm/sigmoid 组合、并发或 capture。
完整复现命令见 [开发诊断 README](../../../tests/cann_direct_launch/README.md)。

## 3. A2 原生构建与四条开发诊断（2026-12-09）

Ascend910B3 / DAV_2201，aarch64 Host，CANN 9.2.1，PyTorch 2.7.1 / torch_npu 2.7.1.post5。
原生构建使用锁定的 Catlass `3a6b66970ea1469fb566eb5f50afa9a469606e92`，没有绕过 revision 检查。
先前 x86_64 Host 的交叉编译结果没有作为本轮加载产物。

原生独立编译包括七项初始 stage、gate-post、匹配 A2 生产 tiler 的 FwdH/Finalize 模板，
以及本轮数值修复后的 Finalize，共 **11/11 编译实例成功、8 个不同 stage**。
实际模板是 FwdH `USE_EXP2=0,DENSE_T16=1` 和 Finalize arch22
`USE_EXP2=0,ENABLE_MHA_OWNER=1`；不能把 A5 的默认模板强用于 A2。

四条诊断沿用第 2 节的开发输入、种子和独立 FP64 标杆，B=HK=HV=1、T=C=64、K=V=128。
所有已请求输出完整比较并保存数组；只对非有限值/未写入输出设失败条件，没有精度 PASS 阈值。
这不是公开 Python direct ATK，也不覆盖 GVA、模型 shape 或显存验收。

### A2 KDA forward

原生产 tiler：blockDim=20、key=2、wire=328、workspace=29,262,848 bytes。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| o | 8192 | 0 | 1.31385506e-05 | 1.76712198e-06 | 0.00372677656 |
| aqk | 4096 | 0 | 4.71390662e-05 | 4.34233882e-06 | 0.00283105406 |
| akk | 4096 | 0 | 0.000201808807 | 1.64188426e-05 | 0.000239863581 |

### A2 KDA backward：补齐生产 gate-post 链

首轮只启动 fused stage 时，dA/dbias 仍为预填 NaN，dg relative L2 为 125.6；该轮没有通过。
生产 A2 L0 会将 gate 导数后处理推迟到 `KdaGateBwdPost`。诊断 fixture 现从原 tiling registry
同时取得两个 stage 的 tiling，将 fused 设为 `use_gate_in_kernel=false,defer_gate_post=true`，
再以 `input_scanned=false` 在同一 current stream 启动 post。dg 原位后处理，tiling、库和
缓冲均保留至最终同步；没有用 CPU 计算填补设备输出。

fused：blockDim=20、key=1、wire=276、workspace=54,722,560 bytes；
post：blockDim=1、key=1、wire=40、workspace=16,777,216 bytes。
生成器增加生产 post 入口（9 个地址参数、key=1/3、FP32/BF16 raw_g）；本次设备只验证 key=1/FP32。
七项输出均有限，**dA relative L2 为 0.02490945**，不能只报告其他六项较小误差。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dq | 8192 | 0 | 6.62401231e-06 | 1.10141325e-06 | 0.00237476878 |
| dk | 8192 | 0 | 8.11366072e-06 | 1.08685273e-06 | 0.00239602132 |
| dv | 8192 | 0 | 1.54368994e-05 | 1.24708684e-06 | 0.00289174487 |
| db | 64 | 0 | 2.11288708e-05 | 6.18132038e-06 | 0.00269558478 |
| dg | 8192 | 0 | 1.66305728e-08 | 2.64364509e-09 | 0.00246848073 |
| dA | 1 | 0 | 4.92847767e-07 | 4.92847767e-07 | 0.024909451 |
| dbias | 128 | 0 | 3.00672934e-07 | 9.60357427e-08 | 0.00246073315 |

### A2 GDN forward：修复独立 arch22 O epilogue

原生产 tiler：blockDim=20、key=1、wire=1040、workspace=77,044,736 bytes。
arch22 有独立私有 epilogue，本轮修复其两处 `Mins(0)`，只在 Exp 前清理非因果列，
保留合法正 gate 差值，并保留现有事件和 MTE3 drain 协议。
修复前后使用相同 CPU 种子构造并保存输入；O relative L2 为 **0.91418788 → 0.00373343**。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| o | 8192 | 0 | 1.52587891e-05 | 2.25804436e-07 | 0.00373343069 |
| g_cumsum | 64 | 0 | 9.53674316e-07 | 1.35973096e-07 | 6.52481973e-08 |
| A | 4096 | 0 | 0.00390625 | 3.54670209e-06 | 0.000696367698 |

### A2 GDN backward：修复 Finalize 的合法正 gate 差值

首轮 FwdH key 与生产 tiler 不匹配，launcher 返回 2，未形成完整链；按生产模板重编后，
输出虽然有限，但 dq/dk/dg relative L2 分别为 0.88453/0.88536/0.82545，不能算精度通过。
进一步定位到 arch22 Finalize 的 dq 和 WY 分支仍将合法 `g_i-g_j` 截到零。
dq 在 Exp 前按行仅清理未来列，Exp 后继续使用原来含 scale 的三角 mask；WY 使用与
原结果相同的 upper-triangle Select 在 Exp 前清理无效项。没有提前乘入 scale 或改变公式。

四段在同一流运行并复用最大 workspace **64,749,568 bytes**：

| stage | blockDim | CANN key | tiling 字节 | workspace 字节 |
| --- | ---: | ---: | ---: | ---: |
| Intra | 1 | 98 | 144 | 16,973,824 |
| FwdH | 20 | 18462 | 400 | 64,749,568 |
| Dhu | 1 | 7690 | 320 | 18,087,936 |
| Finalize arch22 | 1 | 531978 | 144 | 17,483,264 |

修复后五项梯度完整比较如下；其中 dq/dk/dg relative L2 降为 0.00306/0.00343/0.00497。
修复前后 dO、forward 保存值和 FP64 标杆相同，原始失败与新结果均保留。

| 输出 | 元素数 | 非有限值 | 最大绝对误差 | 平均绝对误差 | relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dq | 8192 | 0 | 0.000110134302 | 5.57931283e-06 | 0.00305868045 |
| dk | 8192 | 0 | 0.000147899831 | 5.82502639e-06 | 0.00342709866 |
| dv | 8192 | 0 | 0.000432148415 | 5.96886309e-06 | 0.00460577038 |
| dbeta | 64 | 0 | 6.35904876e-05 | 5.08827217e-06 | 0.00574988703 |
| dg | 64 | 0 | 5.48496815e-05 | 7.5999508e-06 | 0.00497127882 |

以上 workspace 是这组小 case 的容量，不是峰值显存实测。
正常四算子 wheel、三项 benchmark 依赖及修复后的 Finalize 正常包均已构建成功，
按正常 wheel overlay 机制隔离安装。实际运行组合为四算子 base wheel 加两层正常 `.run`，
不是一份包含全部最新源码的单体 wheel；实际载入次序与产物哈希已保存。

| A2 运行产物 | SHA-256 |
| --- | --- |
| 四算子 base wheel | `f8b338a149cd12495e72a9ed04e94b860e83737a8ef9f24459214583fdc3b1c1` |
| 三项 benchmark 依赖 .run | `1a5d3fbe41f876bbac7909d92e4852a8e7ab868bff50a8b7654b923a3ea75498` |
| 修复后的 Finalize .run | `5bfdc54ddb166b2fb2a519460ceee191730cc410b12ab299ca8960e4b71eb50b` |

### A2 GDN forward：GVA 开发诊断

Host fixture 可显式指定 HK/HV，其他 shape、seed、值域、dtype 和数学函数沿用本节单头诊断。
在 B=1、T=C=64、K=V=128 下执行 HK=1/HV=1…16，并补充 HK=3/HV=9，共 17 组，
实际均为 arch22/key=1。完整比较每组 o、g_cumsum、A，共 51 份输出，均有限；
最大 relative L2 分别为 0.00396672、1.74115e-7、0.00403895。
默认单头输入和输出与此前诊断逐元素一致。
这仍只有原始误差，没有自定义精度 PASS 阈值，也没有覆盖 packed、state、BF16 gate
或所有 dtype 组合；不能等同于全部 GVA 路径或公开 direct 验收。

首次脚本搬移缺少 reference 模块搜索路径而失败；修正后，逐进程运行到 R=8 时，设备初始化
报 507033 / AICPU package 加载失败，该次尚未进入算子。设备健康检查为 OK；保留原日志，
改为在一个进程复用设备上下文后，17 组全部执行完成。没有重置设备或把初始化失败计作精度失败。

### A2 公开入口原 ATK 回归

以下均为 `fla_npu.ops.ascendc` 的默认 ACLNN 路径。JSON、值域、CPU 标杆、比较器、阈值
及比较区域未修改。KDA fwd/bwd 和 GDN bwd 使用隔离的 ATK 26.9.8；GDN fwd 使用
原生三路的 ATK 26.11.11。各整体阶段均返回非零，不能报告四项验收通过。

| 算子 | 原用例 / 实际执行 | 正式通过 | 精度失败 | 执行错误 |
| --- | ---: | ---: | ---: | ---: |
| KDA forward | 92 / 92 | 48 | 0 | 44 |
| KDA backward | 1 / 1 | 0 | 1 | 0 |
| GDN forward | 500 / 500 | 365 | 1 | 134 |
| GDN backward | 12 / 12 | 11 | 1 | 0 |

KDA forward 的 44 条错误均为原矩阵中的 chunk_size=32，被现有 A2 平台限制拒绝；
其余 48 条通过。KDA backward 的原 CPU 仍为全零占位，该条失败不能用作可靠数学精度结论。
GDN forward 逐项核对 ID=0…499，无重复、遗漏或跳过；134 条错误均为 FP16 NaN/Inf。
唯一精度失败为 BF16 case 311，B=3、HK=1/HV=16、T=385、C=128。
原矩阵中 BF16、C=64、V=128 的 68 条全部执行且通过；整体 500 条仍未通过。

GDN backward 的 case 11 为 TND、HK=1/HV=4、T=131、seqlens=[1,65,65]、初态和
state_v_first 组合。六个有效输出中仅 d_g 未通过，原混合容差的元素匹配率为
0.967557251，低于 0.99。冻结相同输入，公开大融合与四个公开 stage 的六份输出逐元素一致；
不是两条调用链之间的布局差异。d_g 对原 CPU 标杆 relative L2 为 0.00285414，最大绝对误差
0.000115727；现有 A2 CPU 数值模型对原标杆也有接近的偏差（relative L2=0.00266019），
但这不足以证明失败只来自舍入。该精度问题尚未修复，原失败报告继续保留。

第三个 GDN forward 分片曾因覆盖采集脚本假定“首个错误之后没有其他 case”而停止；
实际 ATK 已生成完整 XLSX。修正采集后复用前三个正式报告，再执行后续分片，最终全部有报告。
仓内三路入口现会在角色检查失败后继续采集 XLSX，分别记录 ATK、角色和报告退出码；
矩阵聚合也检查这些状态与角色 ID，避免完整覆盖被误判为通过。
真实设备验证：原 case 0 返回 0，三项检查均通过；原 case 64 返回 1，同时保存角色失败和
精度失败报告。5 个 Host 单元测试覆盖失败状态及缺失/错配角色证据的聚合拒绝。

A5 的正式基线结果在下一节单列，不算作 A2 结果。

## 4. 公开入口原 ATK 基线（A5）

运行正常 wheel 的 `fla_npu.ops.ascendc`，执行后端仍为默认 ACLNN。
KDA forward 使用 ATK 26.9.8 和原始 92 条用例，从公开入口执行完整精度阶段，
结果 **total=92、executed=92、pass=92、fail=0**，脚本 exit 0。
运行中检查 `KDA_ATK_VISIBLE_OUTPUTS`、`KDA_ATK_ALLOW_NONFINITE_OUTPUT`、
`CASE_START/END` 和 `ACCURACY_START/END` 均未设置，未筛选输出或限制 case。
ATK 26.11.11 虽满足脚本的最低版本检查，但没有 `mixed_tolerance_bm` 比较器；GDN backward
12 条后处理均报 KeyError，不能算数值失败或通过。使用镜像自带的 ATK 26.9.8 隔离安装后，
保留原 JSON、输入、比较器和阈值，重跑结果为 **total=12、pass=12、fail=0**。
这证明当前公开基线可以运行，不能替代新增 direct 后端的验收。

GDN forward 原生三路测试必须含真实六 ACLNN 小算子 benchmark。首次构建的四大算子
wheel 缺少 ChunkLocalCumsum/ChunkScaledDotKkt/SolveTri，故首条测试在 benchmark 处报缺符号，
未形成有效精度报告；已另外构建这三项依赖并按正常 overlay 流程补入隔离环境。
修正 benchmark 对公开 `solve_tri` 的布局拼写 `bhtd` → `bnsd` 后，原 case 0 三路均执行成功，
报告 `expected_cases=1`、`case_ids=[0]`、`passed=true`，脚本 exit 0。使用 ATK 26.11.11 的
`cv_fused_double_benchmark`，沿用最大/平均/RMS 比值阈值 5/1.5/1.5；输入 JSON、值域、
CPU 标杆和阈值未修改。该首条使用修复前 wheel，只验证测试入口及 benchmark 链可用。
本次指数修复位于大融合内部的 O epilogue；六小算子 benchmark 使用的公开
`chunk_fwd_o` epilogue 源码仍保留 `Mins(0)`。因此 CV 通过只代表相对现存 benchmark
的既定比值检查，不证明该 benchmark 在正 gate 上已独立校准；不能用它替代独立
FP64 数学对齐。该公开小算子的数值代码未在本次原型中修改。
修复后 wheel 执行原 500 条矩阵时，`0:25` 和 `25:50` 两个分片均通过，
随后 `50:75` 在 case 64 因 DUT 和六 ACLNN benchmark 的输出含 NaN/Inf 终止，
角色合同检查也因此失败；不是 500/500 通过。首次并发测试还曾在 driver 初始化时
报 Resource_Busy；其未形成有效比较，改为设备任务串行后才得到上述数值结果。

case 64 的原始保存输入为 FP16 QKV/beta、FP32 g，B=1、HK=4、HV=16、T=129、
K=V=128、C=128、zero initial state 和 final state 输出；CPU golden 的四个输出
均有限。复用这份输入逐阶段采数，首个非有限值出现在六小算子的
`recompute_w_u_fwd.w`（13,825 个）；u 尚有限。后续 h、v_new、final_state 和 o
受其传播影响。融合 DUT 的 o 有 16,512 个非有限值，final_state 有 16,384 个。
修复前 wheel 对同一输入重放也出现相同数量的非有限值；该问题尚未修复。
不能通过收窄 g/beta 值域、过滤 FP16、改阈值或允许非有限值形成通过结论。

进一步用相同设备 A/cumsum 和冻结输入重放 W 的 FP64 数学式（仅用于定位，
不作为 golden）：264,192 个元素均有限，最大绝对值为 126,325.36，转 FP16 后
166 个元素非有限。设备 W 有 13,825 个非有限值；两个数量不同，
仍需进一步定位中间计算，尚未完成 W kernel 的修复。

后续失败也包含 public dtype 可表示范围问题：相同保存输入的 case 160，CPU FP64
o 最大绝对值为 106,738,791.41，全部 FP64 元素有限，但按既定 FP16 输出契约转换后
有 12,945 个非有限值；case 176 的 FP64 o 最大值为 310,529.00，A 最大值为
115,027.93，转 FP16 后分别有 311 和 1 个非有限值。故不能把所有失败归为
同一处 kernel bug，也不能声称仅修改启动方式即可令这批原始 FP16 用例全部通过。
该诊断复用未修改的 CPU 数学函数，只另行采数，未改正式 golden 的 dtype 或计算。

补充覆盖采集继续使用原三路 harness，未修改 JSON、标杆、阈值或比较区域；
遇到已记录的非有限值错误后，以 fresh 进程执行后续原始 case。
最终逐项核对 **500/500 均已尝试**，ID 恰好为 0…499，无重复或遗漏：

| 分类 | 数量 | 计数依据 |
| --- | ---: | --- |
| 有完整正式 summary 且通过 | 75 | 原 harness 生成的 summary 与 case ID |
| 有完整正式 summary 的精度失败 | 0 | 原 harness 生成的逐 case 精度状态 |
| 执行错误 | 134 | 原 executor 拒绝 NaN/Inf；均为 FP16 QKV 用例 |
| 已尝试但未形成完整分片 summary | 291 | DUT/benchmark/golden 三角色均有执行记录；不计为正式通过 |
| 未尝试 | 0 | 原 500 个 ID 全集核对 |

原 `run_matrix.sh` 因执行错误退出 1，**完整精度矩阵未通过**。
补充覆盖采集脚本的 exit 0 只表示所有 case 均已尝试，不表示精度通过。
同一错误分片中先完成的比较，没有因日志出现成功行便提升为正式 PASS。
原始报告、逐 case 覆盖清单及三份冻结输入随本次任务的验证附件保存。

KDA backward 原 ATK 工程仍标注为 Phase A 形状占位，CPU 返回全零，不能作为数学精度标杆。
其唯一归档 case 固定 `implementation="legacy"`；本次在 A5 公开入口执行时，提交前报
`A5/A6 single-layout backward supports auto/optimized; legacy is not supported`。
因此记录为 **1 条尝试、0 条有效数值比较、1 条入口错误**，不记为通过。
独立 CPU recurrent/autograd 的开发比较见第 2 节，但尚未替代或校准正式 ATK 工程。

## 5. 四层检视

按仓内 operator-review skill 检查功能、工程、DFX 和文档；完整 SDK 不在已实现范围内。

- 功能：生成器逐项核对十个原 device 入口的参数顺序；scalar/array wire 均与真实 CANN
  serializer 全字段核对。GDN O 因果区保持完整 gate 差值，非因果区在 Exp 前后清零。
  只覆盖已列出的最小设备诊断，不能推断全部 key、tail、GVA 或产品已通过。
- 工程：复用原 helper 与函数体，不维护算法副本；CANN-only 动态库不含 ATen、torch_npu
  C++ ABI 或 CPython。四个已发布 Python 签名与基线一致，默认 wheel 路由保持既有实现。
- DFX：内部 stage envelope 校验大小、reserved、参数数量、非空 workspace/tiling/stream
  与编译 key；它不提供完整 tensor/L2 校验，不接受据此声称完整 SDK 参数检查已实现。
- 文档：区分提案、内部 stage、开发误差统计与公开入口 ATK；明确剩余范围。

Issue corpus 检查为 188 个 completed issue / 21 条规则，覆盖检查通过。对当前 production
目录运行静态脚本得到 **45 errors / 0 warnings**；逐项与 `upstream/main` 核对，45 项均为
基线中已存在的通用日志/目录资产问题，本次扫描范围没有新增项。整体静态门禁仍不记通过。

## 6. 环境与历史失败

- 当前 A5 验证：Ascend950PR_957c / DAV_3510，Docker 镜像内实际 CANN **9.2.1**，
  PyTorch **2.12.0+cpu**、torch_npu **2.12.0**。隔离构建和安装，不修改共享环境。
- 早期 native CANN **9.2.0-beta.2**、PyTorch 2.9.0+cpu / torch_npu 2.9.0.post9：
  独立 KDA forward 成功，但四大算子 wheel 的 ChunkKdaFwdFused 报 VF stack
  `14368 > 6144`。该构建失败不外推到 9.2.1；后者原基线 wheel 已成功。
- 早期 KDA standalone 的 507015 和未写入输出分别定位到 workspace/key 问题，
  key 在 CANN 头前固定后，干净构建的设备诊断完成。原失败未计入通过数。
- 2026-12-08 的 A2 节点尝试：直接连接和经 A5 连接均完成密钥认证，但打开命令 session 超时；
  按用户要求再次执行 hostname，20 秒内没有输出，PTY 重试仍报服务器无响应；
  另一次延长 session 等待的密钥重试约 179 秒后仍报服务器无响应，hostname 未执行成功。
  旧 A2 地址也在 22 秒总超时内没有完成命令。该轮未执行任何 A2 设备用例。
- 2026-12-09 新增十节点检查：六台通过密码认证并能执行 hostname，两台认证后 session 超时，
  两台密码被拒绝。选定的 Ascend910B3 卡健康、无错误码；隔离容器只映射这一张卡。
  CANN 9.2.1、PyTorch 2.7.1、torch_npu 2.7.1.post5 环境成功执行 arange/add、
  CPU 回读和 stream 同步，输出为 `[0,2,4,6,8,10,12,14]`。
  本机构建发现镜像 Catlass revision 为 `41bf90da655bba3c66d0acd7e00abe33960ecfd6`，
  与仓库锁定的 `3a6b66970ea1469fb566eb5f50afa9a469606e92` 不匹配；原生 wheel 构建因此失败。
  传输期间曾因机房网络中断而停止；用户确认网络恢复后，头文件传输及原生重建已恢复。
  七项初始 stage、后续生产模板/post 和修复后 Finalize 的独立编译均成功；四条设备诊断见第 3 节。
  正常 wheel 与公开回归的实际状态单列，不将独立编译等同于全部产品验收。
- 其他用户任务占用设备，未进行可据以判断“不劣化”的性能测试，未重置设备或中断他人任务。

## 7. 仍需完成的验收条件

1. 完成所有支持场景的公开 direct / 原 ACLNN 同输入对照，补齐所需编译实例。
2. 补齐 KDA backward 的 HK/HV 分离与确定序归约；原 ACLNN 拒绝的 R>1 不能计为迁移对照通过。
3. 对 F1/V1 同功能、同保存策略实测 warmup 后性能及额外显存，核对额外 200M 要求。
4. 回归原 ATK，报告 total/executed/pass/fail/error/skip；原有失败仍须闭环。
5. 完成 A2/A5 全路径、异步/确定性与 Example/ST。完整 C SDK 和图捕获不作为本次调用语法整改的前置条件。

**四项 issue 的 direct 正式验收均未完成。** 没有通过缩窄正式输入、放宽阈值、跳过用例
或屏蔽比较区域形成通过结论。

## 8. 公开入口 direct / 原 ACLNN 同输入对照（2026-12-09）

本轮从四个公开 `fla_npu.ops.ascendc` 函数进入。`FLA_NPU_KERNEL_LAUNCH=aclnn/direct`
只改变后端；完整现有签名放在 [接口定义](01-interface.md) 最前，调度链和内存生命周期见
[详设](02-design.md)。移除了未实施的完整 SDK 接口提案，保留已实现的内部 stage/tiling C ABI。

泛化基准按用户要求采用**原公开 ACLNN**。输入由固定 seed 生成后冻结，分别克隆；
两个 backward 使用同一次 ACLNN forward 生成的缓存。默认 `rtol=atol=0`，比较所有返回槽的
shape、dtype、None、有限值、完整数值、别名，以及输入更新。所有 PASS 的最大绝对误差、
relative L2 均为 0；报告 `bitwise_equal` 实际使用 `torch.equal`，正负零视为相等。
双方均有 NaN/Inf 仍判失败。原 ATK/CPU 资产与阈值未修改，历史结果保留在前文。

### 8.1 构建及覆盖

两平台均为原生 CANN 9.2.1。A2 为 Ascend910B3/DAV2201、aarch64、Python 3.12、
PyTorch 2.7.1 / torch_npu 2.7.1.post5；A5 为 Ascend950PR_957c/DAV3510、Python 3.12、
PyTorch / torch_npu 2.12.0。只使用各自空闲设备 6，隔离 site/OPP 与构建目录。
Catlass 使用仓库锁定的 `3a6b66970ea1469fb566eb5f50afa9a469606e92`。

泛化矩阵 108 例：四函数 R=1…16（HK=3，HV=3R）；dense/packed、四布局、B2/T131 尾块、
BF16/FP32 gate/beta、norm/sigmoid、保存/重算、exp2 开关及前向初态和状态方向。
两个平台分别核对 108 个 ID 全集，没有遗漏或重复。

| 平台 | 已尝试 | PASS | BASELINE_ERROR | PREPARE_ERROR | MISMATCH | DIRECT_ERROR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | 108 | 89 | 18 | 1 | 0 | 0 |
| A5 | 108 | 89 | 19 | 0 | 0 | 0 |

两个平台各有 89 个原 ACLNN 可执行例，direct 均通过全输出精确对照。
批量命令仍因错误例 exit 1，不能将“可执行例全部一致”写成“108/108 PASS”。

| 算子 | A2 PASS / 尝试 | A5 PASS / 尝试 |
| --- | ---: | ---: |
| kda_fwd | 29 / 29 | 29 / 29 |
| kda_bwd | 10 / 27 | 8 / 27 |
| gdn_fwd | 26 / 27 | 27 / 27 |
| gdn_bwd | 24 / 25 | 25 / 25 |

错误保持真实分类：

- 两平台 KDA backward 的 R=2…16 共 15 例均被原接口等头数约束拒绝；R=1 已对照通过。
- A2 另有 GDN forward exp2 原入口错误、GDN backward exp2 的 ACLNN 前向缓存准备错误，
  KDA backward 的 exp2=false 与 unsafe gate 组合原入口错误。
- A5 另有 KDA backward 的 norm/sigmoid 组合、重算 H1、exp2=false 和 unsafe gate 原入口错误。
- 早期发现的缺少实例及 KDA BSND/占位输出差异已修复：保留原 dense 布局、head-major beta，
  按生产 optional 输出使用 `(1,)` 占位，再编译实际 Host key 后重跑全集；没有放宽容差。

bundle 配置分别为 `regression-a2.json` / `regression-a5.json`；`smoke-*.json` 只覆盖最小例。
配置从实际 artifact/生成源码恢复，不手写 template key。完整构建命令见
[launcher README](../../../fla/ops/ascendc/common/direct_launch/README.md)，对照命令见
[测试 README](../../../tests/cann_direct_launch/README.md)。

### 8.2 模型形状

均为 BF16 QKV、FP32 g/beta、K=V128、C64、B1/HK16/HV32，保存中间量和 h、无初态、
不请求最终状态。F1：T11264；V1：TND/T65536，cu 为 0,1024,…,65536（64 条序列）。

| 平台 | KDA fwd F1/V1 | GDN fwd F1/V1 | GDN bwd F1/V1 | KDA bwd F1/V1 |
| --- | --- | --- | --- | --- |
| A2 | 2/2 精确相等 | 2/2 精确相等 | 2/2 精确相等 | 原接口拒绝 R=2 |
| A5 | 2/2 精确相等 | 2/2 精确相等 | 2/2 精确相等 | 原接口拒绝 R=2 |

最终八例均在独立进程执行：每平台六例 PASS/exit 0，两例 BASELINE_ERROR/exit 1。
早期 A2 批量进程写出八份报告后退出 139；该失败记录保留，未仅根据报告文件判进程通过。
随后独立进程复验及内存生命周期修改后的再次独立复验均正常退出，没有重置卡或终止其他用户进程。

### 8.3 性能与内存观察

对已通过的六例使用同一参数和输入 SHA256，warmup 3 次、采样 10 次，记录全部采样和中位数。
wall 包括调用及结束 event 等待，event 覆盖整个公开调用链；均只作探索性观察。
正式性能须补 `msprof op_summary` 的 `Task Duration(us)` 及固定 kernel 聚合，当前未作达标宣称。

内存为 `max_memory_allocated - memory_allocated_before`，包含公开输出和 Torch 管理的内部存储，
不包含驱动分配。delta 是 direct 减原 ACLNN；负数表示 direct 在此口径下更少。
KDA 已删除未消费的 head-major 副本；GDN 已在最后消费后释放 u/w/dvLocal，但仍有回退。

| 平台 / 模型 | ACLNN wall ms | direct wall ms | direct / ACLNN | ACLNN 峰值增量 MiB | direct 峰值增量 MiB | delta MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 / gdn_bwd_F1 | 7.337 | 8.609 | 1.173 | 1080.0 | 945.8 | -134.2 |
| A2 / gdn_bwd_V1 | 37.062 | 41.646 | 1.124 | 6850.0 | 6704.0 | -146.0 |
| A2 / gdn_fwd_F1 | 2.869 | 4.187 | 1.459 | 758.5 | 719.9 | -38.6 |
| A2 / gdn_fwd_V1 | 16.304 | 17.331 | 1.063 | 5114.3 | 4955.8 | -158.6 |
| A2 / kda_fwd_F1 | 5.618 | 7.151 | 1.273 | 1232.3 | 1206.4 | -25.9 |
| A2 / kda_fwd_V1 | 28.088 | 30.954 | 1.102 | 6754.0 | 6733.8 | -20.2 |
| A5 / gdn_bwd_F1 | 3.815 | 4.088 | 1.072 | 1073.0 | 941.8 | -131.3 |
| A5 / gdn_bwd_V1 | 19.592 | 23.374 | 1.193 | 5782.3 | 6720.3 | +938.0 |
| A5 / gdn_fwd_F1 | 1.776 | 2.147 | 1.209 | 744.3 | 684.6 | -59.6 |
| A5 / gdn_fwd_V1 | 10.866 | 11.147 | 1.026 | 5110.0 | 4928.0 | -182.0 |
| A5 / kda_fwd_F1 | 2.320 | 2.794 | 1.204 | 1232.0 | 1205.8 | -26.2 |
| A5 / kda_fwd_V1 | 12.641 | 13.879 | 1.098 | 6758.7 | 6739.3 | -19.5 |

以上结果**不能宣称性能不劣化或额外显存 ≤200M**，也没有将 M_temp 与 M_total 混为一个绝对门槛。
KDA backward 两个模型例原接口不支持，未进行伪造性能比较。

### 8.4 Host 检查与证据

- 生成器 12/12、比较分类 4/4、ATK 聚合 5/5、Stable runtime 22/22；Stable gates 53 PASS/1 skip。
- 四公开函数的 AST 参数与固定基线逐项比较 4/4 一致；修改 Python 文件通过语法检查。
- 本轮 adapter/launcher/接口与设计文档的定向静态检视为 0 errors / 0 warnings；
  第 5 节 production 存量扫描的 45 项基线问题仍单独保留。
- A2/A5 原生 Host 负向检查各 4/4：拒绝 FP16/FP32 主输入、C32、零 tiling 容量；
  C/Python wire 为 TensorDesc88B、Attr40B、TilingInfo32B，stage envelope56B。
- Windows 本地完整 CI 契约集受缺少 Bash/Linux executable 限制，27 ERROR/73 SKIP；不记通过。
  当前提交的 GitHub 检查状态单独读回，旧 head 成功不外推到新 head。

本次任务附件 `outputs/evidence/direct-public-r5/summary.json` 保存覆盖及哈希核验统计；
可直接在 PR 检视的 [regression-results.json](regression-results.json) 保存逐例参数、全部输出误差、分类及模型采样。
`a2/`、`a5/` 保存逐例 JSON、构建日志、退出码、bundle manifest 和证据清单。
原始 `tensors.pt` 保留在各机器任务目录 `public-direct-r5` 下，附件仅记录其 SHA256/大小，未下载完整模型张量。
源模块按 LF 归一化核对本地与实际测试 site，库 SHA256 与 manifest 逐项核对。
A2 首次核验发现 Host 负向 guard 重编后 manifest 仍记录旧桥接库 SHA；
保留 `manifest-before-host-guard-refresh.json` 后刷新实际 SHA 并重新核对全部 direct 库。
此次只更新清单，张量数量、大小与修改时间未变，复用首次完整读取取得的张量 SHA；原证据包另存。

A2：核验 618 份报告/日志，42 份 direct 二进制哈希；记录 504 份远端张量哈希。证据包 SHA256：`ecbe8abd1d6108304194422c9fbe8e6cc9a384fc60d8e3072e6a3a6b3356f9b3`。

A5：核验 404 份报告/日志，36 份 direct 二进制哈希；记录 336 份远端张量哈希。证据包 SHA256：`768befc64724d300eba7cd7e3a862c1a89a1c66e7fb45941c9f21f175f134644`。


本节完成的是调用方式迁移的公开同输入对照。KDA backward GVA、性能/额外显存、
正式 profiling、确定性/多 stream、原 ATK 历史失败及 Example/ST 仍需闭环；四项 issue 保持未验收。
