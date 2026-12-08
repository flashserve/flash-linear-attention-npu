# 开发验证记录：四项 issue 尚未完成验收

接口/实现依据：`da487f99bcdcc73a65ffb61773eb45d41d2a91c2`。
2026-12-08 同步查询的 upstream main 为 `1358c20accd3abf6104938bb1e40c4fa0ddc7a61`，
相对该依据仅增加 CI 变更，未合并到当前分支。

现有代码为独立 stage launcher。完整 C SDK、共享 Host planner、Stable direct bridge、
公开 Python direct 后端、有界 workspace 和完整 GVA 尚未交付。
下列开发诊断和默认 ACLNN 公开入口基线必须分别解释。

## 1. 构建与 Host 检查

| 检查 | 实际结果 | 边界 |
| --- | --- | --- |
| 四函数签名与固定基线 AST 比较 | 4/4 一致 | 公开函数未改动 |
| `python tests/test_cann_direct_launcher.py` | 10/10 通过 | 解析、key/参数拒绝、九项 device 参数顺序 |
| 新增/修改 Python 文件语法检查 | 通过 | 不替代设备运行 |
| C11/C++17 header 编译 | 通过 | stage envelope 56 字节；不是完整 SDK 实现 |
| CANN serializer 全字段对照 | KDA fwd 328 字节、FwdH 400 字节通过 | FwdH 包括 32 项数组；其他 stage 直接复用原 plain struct |
| A5 新增六个 stage 编译 | 6/6 成功 | CANN 9.2.1、DAV_3510；仅下述选择的 key/template |
| A2 七个 stage 交叉编译 | 7/7 成功 | 在 A5 Host 上以 DAV_2201 编译；没有 A2 设备执行结论 |
| A5 原基线四大算子及依赖的 wheel | 构建成功、隔离安装和四公开导入成功 | CANN 9.2.1；不包含 direct SDK，GDN O 仍为修复前源码 |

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

当前设备诊断只覆盖 A5 私有融合 O 的 C64 路径。generic epilogue 对应其他产品/分支的
运行、C128 和尾块，以及完整公开入口回归仍需补齐，不能从这个小 case 推断已通过。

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

## 3. 公开入口原 ATK 基线

运行正常 wheel 的 `fla_npu.ops.ascendc`，执行后端仍为默认 ACLNN。
ATK 26.11.11 虽满足脚本的最低版本检查，但没有 `mixed_tolerance_bm` 比较器；GDN backward
12 条后处理均报 KeyError，不能算数值失败或通过。使用镜像自带的 ATK 26.9.8 隔离安装后，
保留原 JSON、输入、比较器和阈值，重跑结果为 **total=12、pass=12、fail=0**。
这证明当前公开基线可以运行，不能替代新增 direct 后端的验收。

GDN forward 原生三路测试必须含真实六 ACLNN 小算子 benchmark。首次构建的四大算子
wheel 缺少 ChunkLocalCumsum/ChunkScaledDotKkt/SolveTri，故首条测试在 benchmark 处报缺符号，
未形成有效精度报告；已另外构建这三项依赖并按正常 overlay 流程补入隔离环境。
后续实际结果应与初次失败分别记录。

## 4. 环境与历史失败

- 当前 A5 验证：Ascend950PR_957c / DAV_3510，Docker 镜像内实际 CANN **9.2.1**，
  PyTorch **2.12.0+cpu**、torch_npu **2.12.0**。隔离构建和安装，不修改共享环境。
- 早期 native CANN **9.2.0-beta.2**、PyTorch 2.9.0+cpu / torch_npu 2.9.0.post9：
  独立 KDA forward 成功，但四大算子 wheel 的 ChunkKdaFwdFused 报 VF stack
  `14368 > 6144`。该构建失败不外推到 9.2.1；后者原基线 wheel 已成功。
- 早期 KDA standalone 的 507015 和未写入输出分别定位到 workspace/key 问题，
  key 在 CANN 头前固定后，干净构建的设备诊断完成。原失败未计入通过数。
- A2 新节点：直接连接和经 A5 连接均完成密钥认证，但打开命令 session 超时；
  按用户要求再次执行 hostname，20 秒内没有输出。未执行任何 A2 设备用例。
- 其他用户任务占用设备，未进行可据以判断“不劣化”的性能测试，未重置设备或中断他人任务。

## 5. 仍需完成的验收条件

1. 实现完整 C SDK、共享 Host 校验/tiling、常量准备和异步/图捕获所有权。
2. 接入 Stable 和公开 Python direct 路由；显式 direct 不得静默回退 ACLNN。
3. 补齐 KDA HK/HV 分离、Q/K 唯一写入及确定序归约，覆盖 GVA 1…16。
4. 实现有界 workspace，实测 F1/V1 临时峰值 ≤200,000,000 bytes，并报告相对基线增量。
5. 从公开 direct 入口运行全部原 ATK，报告 total/executed/pass/fail/error/skip。
6. 完成 A2/A5 全路径运行、目标模型 profiling、确定性、mssanitizer 和示例回归。

**四项 issue 的 direct 正式验收均未完成。** 没有通过缩窄正式输入、放宽阈值、跳过用例
或屏蔽比较区域形成通过结论。
