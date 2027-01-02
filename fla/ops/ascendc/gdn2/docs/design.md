# GDN2 前向：基于 KDA 的实现设计

验收清单扩展设计见[第 3 节](#3-验收清单前向扩展设计2026-12-09)。

> 方案设计规则版本：V2。日期：2026-11-18。
> 接口唯一依据为 [api.md](api.md)，数学标杆与固定 FLA 的实际记录见 [validation.md](validation.md)。
> 用户本轮明确允许保留 KDA 的完整 head/AIV 分工，作为 R01 的例外；不重构成两个 AIV 横切同一 head。
> 用户要求当前先保证昇腾上的精度与正确性，H200 基线和性能选型暂缓，不能用本轮数据声明性能达标。

## 1. 目标

公开前向沿用 KDA 的按能力和工作量分派：组合路径为 GDN2 Prepare → ChunkFwdH → KDA Finalize，
另一路为具有 GDN2 两向量门数学的私有融合实现。两路不得转调未修改门控数学的 KDA Prepare。
本轮首先按阶段验证 Prepare，再接状态递推和输出；完整支持目标仍以 api.md 为准，不把某个阶段通过
解释为完整前向通过。原 KDA 的公开入口和 ABI 不变。

实现采用 CHUNK_DEPENDENT/V1 开发参考：Prepare 内各 chunk 独立；FwdH 在同一 sequence/head
内依次推进 chunk；Finalize 各 chunk 独立。复用的 ChunkFwdH 与 Finalize 保留自身源码和工程边界，
GDN2 的新计算、Host 和公开 L2 位于本目录；Stable 接入放在现有适配层。不增加 ctypes 路径。

组合能力边界沿 KDA 为 BF16、K=V=128、C=64、无空序列；其余 K/V/dtype 由新融合实现承接。
非默认 Q/K L2Norm、epsilon、use_exp2 等开关按 KDA 的组合能力校验，不把支持维度和开关宣称为任意
笛卡尔积。公开 Stable 沿 KDA 拒绝空序列；私有融合/CPU 标杆中的空序列逻辑不等于公开支持。
公开 caller-provided 归一化输出只在可产出的路径接受；未具备对应实现的分支在 Host 报错，不静默忽略。

组合路径的原始输入由 GDN2 L2 分别校验并规范化：qkv 按公开 layout 解析，g/b/w 按 cu 有无解析；
必要时连续化、独立转置为内部 head-major。内部 Prepare 因而不需要新增公开 gate_layout。
这些辅助 kernel、内部输出回写最终纳入完整前向调用。公开 attn rank/顺序仍从原 qkv rank 推导。

首轮组合 Prepare 沿用一个 AIC/两个 AIV 的完整 head 任务模式，但组宽由 4 缩为 2：每个 AIV 只激活
一个计算 bank、负责一个完整 head。原第二 bank 的空间用于两向量门，避免把 32 KiB 的门塞入行标量区。
这减少了单组在途量；当前为正确性优先的空间决策，不声明性能最优，也不声称已经实现双 bank overlap。

## 2. Stage 0–13 完整详设

### 平台增量：A2 共用 arch22；A5 采用 FP32 relay 路径（2026-11-18）

用户确认当前机器只做 A3 测试，A5 由用户独立实机测试；后续构建/运行环境改为 myenv，
默认 CANN 为 /usr/local/Ascend/cann → cann-9.0.0-beta.1。A2 对应 ascend910b，
与 A3/ascend910_93 使用相同 arch22 源码，分别生成 SoC 产物。

A5 本轮采用与已验证 arch22 相同的 S0–S7 数学、两 head 任务映射和 GM relay 合同，
替换此前尚未实现的四 head/BF16 score/direct-UB 设想。Vector 共用 GDN2 前端，CANN
DAV_C310 的基础向量 API 下沉为 MicroAPI VF；不能使用旧 KDA 的 scalar-beta 路径。
UB 继续为184 KiB（小于 Ascend950 可用248 KiB），L1峰值0x7C000，L0A/B/C各64 KiB。
workspace 每核2*0x45400；score、inverse、RHS 均为FP32，公开低精度保存量按DataT舍入。
不采用旧 arch35 框架的0x2C400 slot，避免FP32载荷越界。

A5 Cube 使用 LoadData2DParamsV2：L0A 为zN、L0B为nZ，区别于arch22的zZ/Zn。
C2 的 Qplus/Kplus 各16行交错装入32行L0A，Kminus作为转置右操作数；C4/C5/C7
的普通右矩阵按zN→nZ转置搬运，FP32 kStep按偶数分形约束处理。MMAD使用FP32并关闭HF32，
Fixpipe通过GM relay向Vector交接；T中间量保持FP32 NZ回搬，与既有slot生命周期一致。
A5的NZ dstStride按元素计，FP32 channel-split的32行tile设置32*8，不能沿用arch22的32个32B块。
ready/free、MTE事件及两次整核屏障不缩减。S6输出全部完成MTE3读取后才允许下一任务Vector
复用UB，D64高列清零也必须遵守这一生命周期。

融合后端按编译架构选KDA现有arch35 Finalize与GDN CATLASS arch35 FwdH，保持内部head-major
和KV状态布局；L2的组合/融合分派条件不变。A5仅交叉编译不能证明同步或精度，通过状态必须以
用户实机运行同一套逐Stage和CT双标杆脚本为准；当前先完成代码与构建，不声明A5已通过。



### 开发增量：融合路径复用的 FP16 Prepare（2026-11-18）

先将 arch22 Prepare 的输入、归一化保存量、公开矩阵和 W/U 写回类型统一参数化为
`DataT=BF16/FP16`；两者均为 2 字节，现有 UB、L1、GM slot 的容量和生命周期不变。
S1/C2 的 score 操作数、点积、S3–S5 solve 和 S6/C7 RHS/GEMM 仍使用 FP32，不能通过
将 FP16 输入转为 BF16 复用旧模板。Vector 的 FP32→DataT 使用 RINT，Cube Fixpipe
按 DataT 选择 F322BF16/F322F16；qg_scaled 从已经舍入的 DataT qg 计算。

私有 Prepare 新增 dtype 模板轴，12 个原模板扩为 24 个，Host、InferDataType 和
全部 9 个低精度输出同步选择输入 dtype。公开三算子链仍限 BF16/D128：现有独立
KDA Finalize 不支持 FP16；公开 FP16 使用新融合入口的通用后端。当前 D64/D128 均已接入并通过 A3 代表用例。

验证从 S0 开始，依次覆盖 S1、S2、S3、S4/5、S6、S7；同一批输入跨 Stage 保持
哈希一致，检查正常执行与完整 trace 的一致性。最终 7 项 Prepare 输出另与固定 FLA
设备参考及独立 CPU FP64 比较。FP16 开发混合容差预先固定为 rtol=1e-3、atol=5e-5；
FP32 gk 保持 1e-5/1e-6；CT0.6.1 L1 采用 float16/float32 默认规则，不修改阈值。

### 开发增量：arch22 融合路径接入（D128）

新增私有 `ChunkGdn2Fwd`，在一次 MIX_AIC_1_2 launch 内按顺序执行已验证的 GDN2
Prepare S0–7、KDA 同源 CATLASS keywise FwdH、KDA 通用 Finalize。两处全核屏障
分别保护 Prepare→FwdH、FwdH→Finalize 的 GM 数据依赖，各阶段 TPipe 在阶段结束后
销毁，再由下一阶段重新初始化；资源按生命周期复用，不能把三个阶段同时驻留。
该路径保留 KDA 的融合边界和后端数学，但前端复用新的 FP32 GDN2 Prepare，避免再维护
一份已经证明不满足 score L1 的 BF16 因子实现。新 op 位于 GDN2，不改 KDA 源码/ABI。

每组 AIC/2AIV 仍处理两个 HV，Prepare 的 core 数作为全 launch 的 blockDim；FwdH
按实际 core 数调度 sequence/head，Finalize 按相同 core 数调度 chunk/head。调度模式 1，
blockDim 不超过物理 AIC 数，所有参与核必须到达屏障，不允许提前返回未完成阶段。
默认 BF16/D128 的逻辑工作量 B*chunks_per_batch*HV（变长用全局 chunks*HV）达到
4096 时走三算子，否则走融合；非默认归一化/epsilon/use_exp2 按 KDA 的组合能力限制。
FP16/D128 以及两种 dtype 的 D64 均走融合，已通过 A3 代表用例。

融合 workspace 分三区且按 512B 对齐：Prepare 为 cores*2*0x45400；FwdH 为每核
双槽 Vwork/Vupdate/Kdecay 各 [64,128] FP32 与 Hwork [128,128] FP32，并追加
两份 sequence/chunk int64 元数据；Finalize 为 2*B*HV*S*128*sizeof(float)。阶段间
不覆盖仍有消费者的 W/U/KG/gk/QGscaled/Aqk/v_new/h。公开保存量维持原输出 allocation。
后端状态一律 KV；state_v_first=true 时由 L2 对初始/最终状态和 H 做独立末两轴转置，
这些辅助 kernel 纳入完整调用链，不转置矩阵 W/U 等输入。

开发截止点 9=Prepare 完成、10=FwdH 完成、11=完整前向，限私有 op 属性；公开签名不增加
调试参数。先核对截止点 9 与独立 Prepare 相同输入的 12 项输出，再验证截止点 10 的
v_new/h/final_state，最后验证完整 11 项输出与 CPU FP64/固定 FLA。融合切换前后还须回归
BF16 三算子场景；工作量阈值先沿 KDA，只作为功能分派，不宣称性能最优。

### 开发增量：D64 的原生 GM 布局与 128 列计算 tile

新增运行时 headDim=64/128。原始 GM 输入和公开/跨算子输出始终保留真实 D，不能把
64 列 tensor 当作 128 列读取。Prepare 的 UB/context/score/RHS/L1 仍用 128 列 tile：
S0 对 q/k/g/b 的逐行 DMA 搬入真实 D 列，D64 时将 UB 行距补到 128 并清零高 64 列；
可选 dt_bias 只读取 D 列，高列清零。norm 归约包括零补齐列，结果等同 D 维归约。
g 的非线性作用在内部高列上不影响结果，因为对应 q/k/b 均为零；gk 只写回真实 D 列。

S1/C2 继续按 FP32 的 K=128 tile 求 dot，补齐列为零；score/solve 的 [64,64] 形状不变。
S6 从 GM gk 的 D 列恢复 128 列 UB，V/w 同样逐行补零，RHS 高列明确为零；Qg/Kg/
QgScaled 只写回 D 列。C7 保持 128 列 MMAD，Fixpipe 只写回有效 D 列，源矩阵 stride
仍遵循其 NZ/L0C 计算布局，目标行距为 D。所有 DMA 的 GM offset 使用真实 headDim。
这只扩展片内 tile，不增加输入/状态的 GM padding tensor，也不增加任何辅助 padding kernel。

FwdH 和通用 Finalize 直接使用真实 D=64/128；两者共享 KDA 的 128 上限 tile 与实际
tail extent。融合 workspace 的 V/K/H 预算按真实 D 计算。Prepare 峰值资源按 D128
上限保持不变，不增加模板轴；D64 的计算冗余暂作为正确性实现保留，性能未验收。
公开 D64 仍仅走融合，非默认 norm/epsilon/use_exp2 按 KDA 组合限制拒绝。先以 BF16
完成 S0→S7、固定 FLA Prepare 与完整前向检查，再开放 Stable；FP16 整链路容差另行处理。

D64 同步补充：S1 开发 trace 使用 sharedG，下一任务的 gate 补零属于 Vector 写。
trace 的 MTE3 读取完成后执行 MTE3→Vector set/wait，再允许复用 sharedG；单独的
MTE3→MTE2 事件不能保护该 Vector 写。正常 stop=7 不生成 trace，不执行此 trace 专用等待。
[同输入修复证据](evidence/d64_trace_reuse_fix_20261118.json)保留原失败记录与修复后60条任务记录。

### 2.1 符号、任务与公共约定

M 是当前 chunk 的有效 token 数，0<M<=64；D=K=V；R=HV/HK，hk=floor(hv/R)。
自然域累计量记 G，保存域 gk 为 use_exp2 ? G/ln(2) : G。E 对应保存域的指数。
以下矩阵 shape 以一个 head/chunk 计，所有 byte 地址均为半开区间并以 32 B 对齐。
组合 Prepare 固定 D=128，矩阵输入为 BF16、门控驻留 FP32，Cube 累加 FP32。

组合工作项 Nbase 为全调用的 chunk 数，dense 为 B*ceil(S/64)，packed 为 sum ceil(Li/64)。
CG=2，Nwork=Nbase*ceil(HV/2)，blockDim=min(可用 AIC 数,Nwork)，grid-stride 按 work=core+n*blockDim。
work 对应 (global_chunk,head_group)；hv=2*head_group+aiv，超出 HV 的 AIV 不读写数据，仍参加
arch22 集合旗同步。cu 对应的 chunk 起点按 sequence/local_chunk 解码，不能以总 T 重分 chunk。

代入留存模型 case 1：B=64,S=1024,HV=8，Nbase=64*16=1024，CG=2，Nwork=4096。
若可用 AIC=24，blockDim=24，170 个完整 wave 加 16 个 work，核 0–15 各 171 个 work、其余各 170；
S 是 64 的整倍数，无 token tail。实际可用核数以平台查询为准；开发日志打印真实 Nbase/HV/CG/Nwork/blockDim。
开发最小例 B=1,S=65,HV=2：Nbase=2,Nwork=2；可用核数>=2 时每核 1 work，第二 chunk M=1。
连续任务测试使用 Nwork>blockDim 的同一 kernel 调用，不能靠多次 launch 代替 slot 复用。

Cube 矩阵乘统一 @；跨 Vector→Cube 的操作数先写 GM、MTE3 完成后发布 ready；AIC 等待后搬到 L1。
Cube→Vector 默认使用 FP32 GM relay。A5 三算子 Forward 正常执行时，满 chunk 的 C2 使用
FP32 直写 UB，地址和同步见本章末的 A5 说明。
新增门不进入 Cube 的原始 GM 参数，只通过 Kplus 和 W/U RHS 影响数学。

| Stage | 单元 | 结果及用途 | 主要空间 |
| --- | --- | --- | --- |
| 0 | Vector | q_hat/k_hat、rstd、gk；加载擦除门 | Q/K/G、门驻留区 |
| 1 | Vector | Qplus、带擦除门 Kplus、未带门 Kminus | score payload |
| 2 | Cube | raw Aqk/raw Lkk | L1 head lane、L0C、raw relay/UB |
| 3 | Vector | mask、32 阶叶子逆 X0/X1、跨块 B | 私有 UB、GM payload |
| 4 | Cube | T=B@X0 | 独立 L1 resident |
| 5 | Cube | Akk10=-X1@T，拼成 Akk | L1 Akk、公开/内部 Akk |
| 6 | Vector | qg/kg/qg_scaled、b*k*E(G)、w_gate*v | B/W 门驻留、RHS relay |
| 7 | Cube | W=Akk@X，U=Akk@Y | 专用 RHS L1 lane |
| 8 | Cube | P=W@H_prev | 复用 ChunkFwdH 的状态工作区 |
| 9 | Vector | v_new=U-P | FwdH UB/GM |
| 10 | Cube | delta_H=KG.T@v_new | FwdH L1/L0 |
| 11 | Vector | H_next=E(G_last)*H_prev+delta_H | FP32 状态驻留 |
| 12 | Cube | qg_scaled@H_prev，Aqk@v_new | Finalize 的两个乘积 |
| 13 | Vector | 求和并按 BSND/TND 导出 attn | Finalize UB、公开输出 |

### 2.2 Prepare 的统一地址与生命周期

每个 AIV 激活一个私有 bank；下列 B 是擦除门 tensor 的内部简称，不是 Stage 3 的跨块 B 矩阵。
KDA 私有行标量 beta 的激活/广播和公开保存输出删除。过渡 helper 的单位系数若仍被签名要求，
只作为内部常数 1，不读取 b_gate 冒充行标量，不导出 beta_eff。

Arch22 每 AIV：

```text
UB[0x00000,0x12000) 私有计算 bank；72 KiB；各 Stage 内复用，结束 MTE3 后可重用
UB[0x12000,0x1A000) FP32 G[64,128]；32 KiB；S0 写、S1 末次读；S6 重载后原位压缩 qg_scaled
UB[0x1A000,0x1C000) Vector scratch；8 KiB；S0/S1/S6 分时复用
UB[0x1C000,0x24000) FP32 b_gate[64,128]；32 KiB；S0 搬入、S1 和 S6 使用，S6 末次读后释放
UB[0x24000,0x2C000) FP32 w_gate[64,128]；32 KiB；S6 搬入并消费
UB[0x2C000,0x2E000) 空闲；8 KiB；没有有效驻留量
UB[0x2E000,0x30000) 系统保留；8 KiB；不得分配
```

Arch35 每 AIV 使用上面同一地址表；分配184 KiB，可用容量248 KiB，剩余空间不激活第二 bank。
这里的 Arch22Ub 名称是共享实现的历史名称，不代表 A5 使用 arch22 指令。

两平台 gate 的 tail 行先清零，再只搬 M 行。b/w 的 Host 内部输入均为 FP32；BF16→FP32 提升
是精确转换，不提前把两门量化为 q dtype。擦除门从 S0 到 S6 保持原地址，不与 inverse/raw score 重叠。

每个 AIC 的 L1 保留 KDA 地址划分，但只激活前两个 head lane：

```text
L1[0x00000,0x24000) head0 FP32 score payload；144 KiB；S2读完后S4复用B与inverse区域
L1[0x24000,0x48000) head1 FP32 score payload；144 KiB；同上
L1[0x48000,0x4C000) X0，各 head 4 KiB；S4 首次搬入→S4 末次读
L1[0x4C000,0x50000) -X1，各 head 4 KiB；S4 首次搬入→S5 末次读
L1[0x50000,0x54000) T，各 head 4 KiB；S4 Fixpipe 写→S5 MTE1 末次读
L1[0x54000,0x5C000) 旧低精度Akk区；当前不使用
L1[0x5C000,0x7C000) 专用FP32 RHS：head0 [0x5C000,0x6C000)，head1 [0x6C000,0x7C000)
L1[0x7C000,0x80000) 空闲；16 KiB
```

两平台 FP32 Akk 额外常驻 head lane 的 [lane+0x4000,lane+0x8000)，S2 对它的读已完成，
S5 首次写、S7 末次读后释放。两 RHS lane 的复用由 MTE1_MTE2 单独保护，不通过 workspace free
推断 L1 已释放。两平台均复用固定L0A/L0B/L0C，各分配64 KiB，等待M/FIX完成再覆盖；
A5只替换L0A/B物理布局和对应LoadData2Dv2参数，不能沿用arch22的手工zZ搬运。


GM slot 中保留规范 q_hat、k_hat、144 KiB FP32 score payload，以及各平台已有 raw score/RHS/FP32 inverse
区域。slot=(core*CG+localHead)，CG=2；slot stride 必须由本算子 policy 和 Host 同时计算，按 512 B 对齐。
原始门不加 GM relay：b 驻留 UB、w 只在 S6 使用。所有 chunk 的最终 Prepare 输出另有公开/内部 tensor，
不混用当前 core 的可复用 slot。raw FP32 relay 为 [0,0x5000) 紧凑 band，Aqk/Akk 的有效区域按 M mask。

### 2.3 Stage 0：Vector，归一化和衰减

q/k 的 [64,128] DataT（BF16/FP16） 分别放在私有 bank 的 [0,0x4000)、[0x4000,0x8000)。
两平台G均位于共享[0x12000,0x1A000)，A_log/dt_bias/rstd等使用私有bank尾部的policy字段。
b 门保留 2.2 节地址，MTE2 与 q/k/g 同次输入提交，MTE2_V 后一次 Vector 调用处理当前 head。

CPU 的 q/sqrt(sum(q²)+epsilon) 对应 FP32 square/reduce/rsqrt/multiply，再 cast DataT q_hat。
未启用时 rstd=1。raw-g 使用 FP32 稳定 softplus 或安全 sigmoid；A_log exp 和 g 变换的输入范围、
有限值在标杆用例中固定，不为了掩盖异常而加 epsilon 或修改两门值。未启用 raw-g 不重新激活 g。
按 token 顺序累计，保存 log2/natural gk；q/k owner 写 q_hat/k_hat/rstd，所有 HV 各写 gk。
最后 MTE3_V 等待后 S1 才能原位改写 Q/K。S0 不使用 Cube，测试版可在这里截止，只采其有效输出。

### 2.4 Stage 1：Vector，score 操作数

四个 16 行 band 的 midpoint Gref 沿 KDA。对 band s：
Qplus=q_hat*E(G-Gref_s)，Kplus=b_gate*k_hat*E(G-Gref_s)，Kminus_s=k_hat*E(Gref_s-G)。
Kminus 只保存前缀 16/32/48/64 行，先全部生成，再原位改写 k_hat 为 Kplus，避免覆盖源。
Qplus 不乘擦除门，Kminus 不乘擦除门。b_gate在FP32乘入，score操作数保持FP32，不再cast回DataT。

两平台Q/K仍驻留原DataT地址[0,0x4000)、[0x4000,0x8000)，G驻留共享区。
复用UB[0x8000,0x10000)的32 KiB FP32临时tile依次生成各Kminus前缀及Qplus/Kplus，
每份写入独立GM payload后等待MTE3读完再复用。G的最后消费者为本Stage，
b 门继续驻留不释放。S0/S1 原始 q/k/g/b 每 head 各搬一次，GVA 的 Q/K 跨 head 由 L2 cache 复用。

### 2.5 Stage 2：Cube，因果 score

每 band 使用 stacked M=32、N=16/32/48/64、K=128 的
`raw = concat(Qplus_s,Kplus_s) @ Kminus_s.T`。
输入 ND→L1 NZ；A 为 stacked 32x128、B 物理前缀 Nx128 并按转置解释，L0 FP32 累加。
raw 的上半为 Aqk 未缩放结果，下半为已经包含 b 的 Lkk。按当前路径写 FP32 GM relay
或直接写 AIV UB，供 S3 消费。Fixpipe 完成后发布 score_ready，L1 head 输入可由 S4 复用。
原 g/b/w 不在这个 Stage 读取；不会把擦除门重复施加到右侧 K 或 Q 分支。

### 2.6 Stage 3：Vector，mask 与叶子逆

用 Select 明确写零 future/无效区：Aqk 保留下三角含对角并乘 scale；Lkk 只保留严格下三角。
不再逐行乘 beta。FP32 叶子解得到两个 32 阶 X0/X1 和跨块 B=Lkk[32:, :32]，
部分 chunk 的无效行补成单位对角，使消元、后继 Cube 和可见输出一致。

两平台私有 bank：Aqk[0,0x2000)，Lkk[0x2000,0x6000)，leaf0/1[0x6000,0x8000)，
B/X0/X1/-X1[0x8000,0xC000)，raw[0xD000,0x12000)。Arch35使用同一地址表。旧 raw 末次读取后才覆盖；b 驻留区不参与复用。
将 B/X0/-X1/对角 Akk 写 GM payload；由 C4 搬入，发布 ready 后只等真实消费者。

### 2.7 Stage 4：Cube，跨块右乘

`T=B @ X0`，两操作数 32x32，ND/NZ 转置按 KDA helper，FP32 累加。
X0/-X1/Akk常驻L1的2.2节地址；T以FP32 NZ写GM relay再搬入对应L1 resident。
读完 GM payload 后发布 repurpose 给 S6；不提前释放仍被 MTE1 使用的 L1 区。

### 2.8 Stage 5：Cube，拼完整逆

`Akk10=(-X1) @ T`；对角块是 X0/X1、右上块为零。M<=32 时不提交无效跨块乘积。
L1 Akk 的地址保持 2.2 节不变，一直有效到 S7。公开Akk为q dtype；两平台S7均消费FP32 inverse。公开输出 tail 列明确为零，不能把单位 padding 导出为有效数据。

### 2.9 Stage 6：Vector，独立写入与擦除 RHS

读取 S0 的 q_hat/k_hat/gk context，加载 w_gate；b 仍在 UB[0x1C000,0x24000)。
计算 X=b_gate*k_hat*E(G)，Y=w_gate*v，QG=q_hat*E(G)，KG=k_hat*E(G_last-G)。
b/w 均逐通道，不进行 sigmoid、广播或标量 beta 变换。qg_scaled 按 KDA 先保存 qg 再乘 scale。
X 中 b 必须在最终 cast 前乘入，避免 A5 旧 K_positive 的额外舍入。

两平台QG/KG/V临时/K临时位于私有 [0,0x10000)，G 为共享 [0x12000,0x1A000)，
小 scratch[0x1A000,0x1C000)，FP32 X/Y 分 tile 写入独立 GM RHS；写出完成前不重用 scratch。
b/w位置保持不变；QGscaled复用共享G地址。MTE3_V在QGscaled/QG/KG全部搬出后发布并等待，
防止下一D64任务的Vector清零覆盖私有Q/K。
各有效行完成后，X/Y 供 Cube 实际读取的 32/64 行范围内的 tail 显式清零。
S6 MTE3 后 RHS_ready；b/w 在本 Stage 末次读后释放，下 work 的 S0 才可覆盖。

### 2.10 Stage 7：Cube，WY

`W=Akk @ X`、`U=Akk @ Y`，shape (64,64)@(64,128)，FP32 累加。
两平台RHS和inverse均使用FP32 Cube operands并关闭HF32。
L1 RHS 是 2.2 节独立 lane，MTE1 完成后归还 rhs_free；GM slot 的 free 与 L1 free 分开维护。
W/U cast为DataT后写规范 head-major tensor，kernel launch 完成后供 FwdH 使用。
C7 是当前 GM slot 的最后消费者，只有它发布 free，下一 work 才能覆盖 context/payload。

### 2.11 Stage 8–11：复用状态传播

四个 Stage 依次为 `P=W@H_prev`、`v_new=U-P`、`delta_H=KG.T@v_new`、
`H_next=E(G_last)*H_prev+delta_H`。矩阵维度、dtype、状态工作区、tail 和同步直接沿用
共享 ChunkFwdH 的现有设计及实现；GDN2 不改变它们，也不向其增加 b/w 参数。
传入的 KG/W/U/gk 已包含全部 GDN2 差异。FP32 状态延续，公开 h 保存每 chunk 入口状态并按
state_v_first 排列。initial_state 为只读输入，第十二槽是 wrapper 保留的原对象引用。

同一sequence的下一chunk必须等S11完成；不同sequence/head无依赖。公开Stable拒绝空序列，
私有后端与CPU参考中的空序列代码不构成公开支持承诺。
采用现有组件的资源和 ready/free 方案，不额外分配另一套状态窗口或改变其地址。

### 2.12 Stage 12–13：复用输出合成

Cube 两个乘积为 `(64,K)@(K,V)` 与 `(64,64)@(64,V)`，Vector 求和写输出。
输入固定为 qg_scaled、Aqk、v_new、h；没有原始 qkv/g/b/w。Prepare 消化原布局后，
这两个 Stage 的核心参数和地址不受门控原始 rank 影响。原始 qkv rank 只决定 L2 输出 descriptor
为 BSND 或 TND。沿用 Finalize 的 L1/L0/UB、MTE 和 ready/free 组件，不复制数学实现。

### 2.13 原融合路径中的对应改动

沿用 KDA 私有 L0 的 gate/prepare/post-WU/FwdH/finalize 生命周期以及 A5 按需拆 launch 的边界。
所有 score 左 K 操作数在 dot 前乘向量 b，所有旧 Lkk 行 beta 缩放删除；A5 的 SCALE_SCORE_W
分支和非 fast/tail 分支必须一并修改。普通 W seed 乘 b，U seed 乘 w，KG 和 Aqk 不乘门。

此路径不新增常驻 UB：exp buffer[0,0x600)，Vector arena[0x600,0x20600)，
gate pipeline 从 0x20600 开始，按现有 tile-row 公式确保总量不超过平台 UB。
score tile 在 Q 的最后一次 V 读取后复用 qFp32 的区间加载 b，分配独立 MTE2_V 和 V_MTE2 事件，
不抢占下一 tile 的 input_ready。普通 W/U seed 的门 tile 使用 arena 相对 [0x10000,0x14000)，
矩阵 FP32 临时位于相对 [0x900,0x4900)，typed 临时相对 [0x14000,0x16000)，互不重叠。

A5 direct-seed 分支的 gate input slot 明确包含 q/k/v/g/b/w，b/w 均 FP32，并按全部输入重新计算
GateInputSlotBytes、GatePipelineRows 和深度，不能沿用 rows*sizeof(beta) 的标量大小。
Direct Q/W/V 继续使用 Vector arena 已有区域，betaFloat 改为 full tile 的 FP32 b 视图；
w 使用独立 tile。新 input+output slot 为每元素 20 B，深度 2、tile rows=16；固定 UB 132608 B，合计 214528 B，小于 248 KiB。
arch22 D=128 的原 pipeline 仍为 rows=16、合计194048 B，小于192 KiB；门 tile 复用 arena，不另加容量。
只读 b 因融合 arena 无法跨 score/seed 阶段驻留，允许按 R14 从其规范 GM 存储再读；记录这一次
额外读取，不虚称全算子原始门只读一次。没有为此复制整份 tensor 或增加不必要写回。

Cube/CATLASS 的形状、L1/L0 operand 次序和状态/Finalize 组件均不改变；新增资源只在 Vector
原有 arena 内换义。A5 没有设备验证时只能记录待验证，不能凭 A3 的测试声称 A5 正确。

### 2.14 数据搬运与同步汇总

组合 Prepare 每 head/chunk 原始 q/k/v 各读 64*128*2 B，g/b/w 各读 64*128*4 B，tail 只读 M 行。
Q/K 的 HV 复用按 source head 由 L2 cache 承担。q/k/gk context 供 S6 再读，score payload 写一次读一次；
两平台raw score relay写一次读一次，RHS FP32写一次读一次。
W/U/KG/qg_scaled 写一次，由后继 kernel 各读一次；公开保存输出按输出策略另外写回。
内部 context/RHS/payload 保持默认缓存策略，流式 V/g 和一次性 b/w 可使用原 KDA cache hint。

Arch22 保留 mode 0x2 集合 ready/free：两 AIV 在单 bank 上各执行一 head，tail AIV 仍发布 ready。
AIC 初始化 free，V0/V1→ready→C2→free→V3→ready→C4→free→V6→ready→C7→free，退出时消费
末次 free。所有本地 MTE2_V、V_MTE3、MTE3_MTE2、MTE3_V 事件按 bank0 闭环，未激活 bank 无 set/wait。
Arch35 mode 0x4 每 owner 独立 ready=0（AIC 看 AIV1 为16）、slot_free=4/20、score_ready=2/18、
repurpose=6/22；只激活 localSlot0，保留每类事件的物理编号，不将 AIC 的 +16 写到 AIV 本地编号。

```text
AIC: 初始化 GM slot_free（仅首次）
每个 grid-stride work，按相同 chunk/head 顺序：
  AIV: wait slot_free → S0 → S1 → MTE3 ready
  AIC: wait ready → S2 → Fixpipe score_ready
  AIV: wait score_ready → S3 → MTE3 ready
  AIC: wait ready → S4 读完 GM payload → repurpose；S5
  AIV: wait repurpose → S6 → MTE3 RHS_ready
  AIC: wait RHS_ready；wait RHS L1_free → S7 → L1_free、GM slot_free
尾 work：收回最终 slot_free，释放本地事件；无效 head 不读写 GM。
Stage 截止探针：双方统一截止，不发出后继 Stage 才能消费的通知，不等待被裁掉的消费者。
kernel 结束后：FwdH 依次 S8→S9→S10→S11，随后 Finalize S12→S13。
```

### 2.15 开发与检查闭环

按 Stage0、1、2、3、4/5、6、7 顺序，每轮只加入当前阶段及必要同步；通过已评审的有效区域
比较后才加入下一阶段。开发期 Stage 截止属性只供 C++ probe，不加入 Python 产品接口。
probe 保存实际 workspace/输出，与同一输入的 CPU golden 比较；完整接入后使用 CT dual：
test=真实 AscendC 输出、gt=独立 CPU FP64、bench=固定 FLA Triton 输出。不得将 CPU 或 FLA 冒充 DUT。
对关键 Stage 采用 CPU 相同计算顺序与有效区检查，最终输出/状态另做 CT L1 和混合容差；
正式 ATK、确定性、内存检查和各平台覆盖继续按 05 执行，尚未执行不能写 PASS。

技术检查项：R01 以用户明确允许的 KDA 分工例外执行；R02–R21 的数学依赖、GM交接、地址、
容量、最后消费者、tail 和 ready/free 如上。当前采用单 bank，不宣称 ping/pong；
组合 UB 峰值不超 arch22 184 KiB/arch35 248 KiB，L1 最高0x7C000不超512KiB。
原融合直接 seed 的新 slot 容量检查属于进入该分支实现前的强制校验；失败必须修改此设计再编码。
设备精度与正式性能不属于静态检查结论，实际状态统一写入 validation.md。

静态地址与容量自检记录：[design_resources_20261118.json](evidence/design_resources_20261118.json)。
整体技术自检按上述固定边界完成，采用用户批准的 R01 例外；开始逐 Stage 编码与设备验证。
任何实现偏离这些地址、group/bank 数或同步顺序时，先修改本设计并重新核对。


### 开发期 Stage0 采数细化（2026-11-18）

Stage0 的 norm/raw-g/rstd 使用独立 CPU FP64 truth 与按 FP32 次序的 CPU stage bench 检查，
用于逐阶段定位；完整前向仍以固定 FLA 真实输出作为 bench。preactivated-g 另用已保存的固定 FLA
同输入 gk 作 CT 检查。两种 bench 的来源在报告中分开标记，不混作完整前向验收。
开发期 stop_stage<7 另在所有数据 slot 之后分配任务追踪区：每 work 两份256B记录，按 work/AIV 唯一写入。
UB 暂存使用 bank0 的旧 scalar-beta strided 临时区[0x10000,0x10100)，V0末次计算后才能写，
每字段占8个uint32以保持32B对齐。八字段为magic、blockDim、workgroup、AIV、work、globalChunk、
slot使用次数、Stage完成码。用Vector Duplicate填值，沿用V0已有V_MTE3/MTE3_V，追踪不增加同步。
stop_stage=7正常路径关闭记录；开发脚本验证覆盖任务且同核slot发生复用。容量增加仅在GM，UB峰值不变。


### 开发期 Stage1 采数细化（2026-11-18）

Stage0五例及同核复用记录通过后才启用Stage1。stop_stage=1执行S0→S1，Cube仍不启动；
S1消费MTE3_V后生成含擦除门的Kplus，原始Kminus/Qplus保持原语义。
开发workspace在trace区之后另按每work/AIV保留72KiB的score payload快照；正常stop_stage=7关闭。
拷贝沿用S1的V_MTE3、MTE3_MTE2，不增加事件。S1最终trace使用刚结束G生命周期的shared G前256B，
避免覆写仍待MTE3读取的Kminus，完成码0xF；同一core下次V0先消费ioFree，保证trace搬出后才复用shared G。


### 开发期 Stage2 采数细化（2026-11-18）

Stage1通过后启用C2。两个AIV都参与mode0x2的ready=0/free=2，尾部无head的AIV也参加：
AIC初始发free，AIV每轮先wait free再S0→S1→set ready；AIC wait ready后依次消费两head的C2，
FIX完成点发free；AIV退出前消费最后一次free。两侧使用相同grid-stride任务顺序。
CG=2对应的fixToMte2/tReady/fixToMte1各只分配两份，消除旧CG=4的数组写越界。
stop_stage=2在S1快照之后另保留每work/AIV 20KiB的FP32 raw score快照；同一次FIX写到常规relay和采数区，
共享原M_FIX/FIX_M，不新增同步。仅比较有效行列，分别以实际S1舍入操作数作CPU FP64/FP32点积，定位Cube。
Stage0/1的检查同时回归；完整score的mask/scale和inverse在Stage3继续验证。


### 开发期 Stage3 采数细化（2026-11-18）

C2通过后才加入V3。C2 free使AIV可读raw relay；V3的MTE3 ready通知AIC，AIC只归还下一work的free，
stop_stage=3尚不运行C4/5。V3直接复制已在K维归约前乘擦除门的raw Akk；删去行标量beta装载、广播和缩放。
保持Aqk因果mask/scale及两个32阶叶逆。debug区在C2快照之后新增每work/AIV 0x7000字节，
前0x3000按X0/negX1/B保存，后0x4000为内部FP32叶逆块对角Akk；沿用V3已有的两次MTE3搬出事件。
Stage3只检查已生成的Akk块对角部分，完整下左块由C4/C5生成后再检查。


### 开发期 Stage4/5 采数细化（2026-11-18）

Stage3通过后按原设计成对启用C4/C5（stop_stage=5；不开放单独4）。V3 ready后C4读取FP32叶逆/B，
计算T=B@X0，C5补下左块=-X1@T；数学与KDA的block solve相同，只是B源于GDN2擦除门score。
截止C5时消费其为C7发布的tReady，避免未消费事件进入下一work。free在C4/C5完成后通知AIV下一work。
debug在S3区后新增每work/AIV 0x1000的ND T快照，C4沿用FIX事件写出；C5用同一FIX将下左块
补到S3的FP32 Akk快照。正常Stage7关闭这些采数。先按实际叶块作CPU FP64/FP32局部GEMM核对T/下左块，
再将公开完整Akk与CPU全三角逆核对，不以BF16输出替代内部FP32检查。


### 开发期 Stage6 采数细化（2026-11-18）

C4/C5通过后启用V6。w_gate在UB[0x24000,0x2C000)独立装入；b_gate从S0驻留到这里。
两RHS分别为(b_gate*k_hat)*E(G)与w_gate*v，全程FP32后交给C7；不使用beta标量、Brcb或row-scalar helper。
Qg/Kg和qgScaled沿用已确认的exp域/输出舍入语义；尾RHS补零至32/64行。
stop_stage=6的Cube在V6 ready后归还free，不执行C7。原StoreRhsFp32的MTE3_V闭环内镜像写入debug，
每work/AIV新增0x10000字节（k RHS32KiB/v RHS32KiB），不增加同步。正常Stage7关闭debug镜像。


### Stage7 与跨work L1生命周期复核（2026-11-18）

Stage6通过后启用C7，W=Akk@erase_rhs，U=Akk@write_rhs，FP32 Cube计算后BF16写出。
保留RHS独占L1 lane及其rhsLaneFree(MTE1_MTE2 ID0)。另明确score/inverse lane复用依赖：
C7的FP32 Akk位于head lane+0x4000，与下work的C2 Kplus存储重叠，因此新增scoreLaneFree
（MTE1_MTE2 ID1）：初始set；每work C2搬入前wait；C7末次MTE1读取下发后set；退出消费最后许可并release。
该事件属于计算正确性同步，不是采数同步，不修改现有KDA。保持AIC/AIV分工和单bank，新增事件不增加UB/L1容量。
C7仍在RHS离开GM后发free，让AIV可准备下work；AIC同一task的C7完整下发后才接收下一C2。

stop_stage=7为正常完整Prepare，关闭所有trace/快照；开发stop_stage=8为完整Prepare带采数的别名，
不加入公开前向接口。后者执行相同S0–7计算及ready/free，仅额外写原采数区；用它验证W/U并回归前序。
正常7与采数8的所有有效输出必须一致，再接入组合前向。


### 精度修订：Stage1/2 score 操作数采用FP32（2026-11-18）

固定FLA双标杆证明，沿KDA在S1将三类指数操作数舍入BF16，不能满足GDN2公开Aqk/Akk的L1。
保留q_hat/k_hat和公开输出的BF16语义，但Qplus/Kplus/Kminus改FP32、C2用完整FP32 MMAD并关闭HF32。
数学不变，去掉这些内部低精度cast；Aqk/Akk仍最后cast BF16。

UB不增加：S1复用已死亡的gate/Kminus区[0x8000,0x10000)作单份32KiB FP32输出矩阵。
q_hat[0,0x4000)、k_hat[0x4000,0x8000)保持不动，G与b_gate保持原驻留。
按四份Kminus前缀→Qplus→Kplus生成，每份用现有7行scratch计算并写入同一暂存，
经现有V_MTE3→MTE3_V搬出闭环后才换义，最后发布ready。没有新增UB副本或采数专属同步。
S1的FP32操作数检查采用预设rtol=1e-5/atol=1e-6；CT作为局部指数舍入诊断，不能替代公开输出的FLA L1验收。

GM每slot：context[0,0x8400)、FP32 score payload[0x8400,0x2C400)144KiB、
raw C2 relay[0x2C400,0x31400)20KiB、独立RHS[0x31400,0x41400)64KiB、
FP32 Akk[0x41400,0x45400)16KiB；总slot0x45400，每workgroup两slot。
score payload的相对地址为Qplus0、Kplus0x8000、Kminus{0x10000,0x12000,0x16000,0x1C000}。
L1每head score lane144KiB，head0/1起点0/0x24000，结束0x48000，恰好衔接原X0区；
X0/negX1/T/Akk/RHS的固定高地址区域不变，峰值仍0x7C000<=512KiB。
C4/C7内部FP32 Akk仍位于head lane+0x4000，在C2结束后换义；scoreLaneFree保护下work写入。
C2 L0A[32,128]FP32=16KiB，L0B[128,64]FP32=32KiB，L0C[32,64]FP32=8KiB，均不超过各64KiB。
FP32 GM ND→L1 NZ，L0A按16x8分形装载；右操作数以Load3D的转置配置装入，先在C2最小用例验证方向。
从最早受影响S1开始重做设备闭环，S0回归；S2通过前Host不放行后续阶段。
A5同样需要该精度修订，当前A5仍由Host拒绝，不能把A3结果宣称A5通过。


FP32 S1局部采数修正：norm_varlen的S0 q_hat有1个BF16相邻值差异（0.05078125/0.051025390625），
k_hat对FP64理论值有2个相邻值差异、对CPU FP32舍入值完全一致。S0仍单独按原精度标准验收。
S1 oracle改用真实采集的S0 q_hat/k_hat/gk，分别执行CPU FP64/FP32指数及乘法，
与S2/S6的局部检查原则相同；不改输入、kernel或混合容差。修正前报告保留，完整FLA双标杆不变。


FP32 S1五例15项混合容差全部通过，S0和复用trace回归通过，证据evidence/stage1_fp32_20261118。
开始FP32 C2：实际调用仓内CATLASS AtlasA2 CopyL1ToL0B<float,zN>，
源zN[n,128]、目标nZ[128,n]，由Load3D kExtension=n/mExtension=128实现右矩阵打包。
L0A按16x8 FP32分形堆叠Qplus/Kplus，MMAD关闭HF32，保持原raw relay/FIX写回。
Host当前只放行至S2，后续阶段待本轮重新验证。


C2最小用例暴露右矩阵装载方向错误，尚未运行后续阶段；失败报告stage2_fp32_load_direction_failure_20261118.json留存。
ND[n,128]经Nd2Nz后物理zN[n,128]，等价于数学转置后的nZ[128,n]（逐元素offset一致）。
不能对zN helper传交换后的目标维度企图转置；正确做法是按nZ[128,n] view使用CATLASS
CopyL1ToL0B<float,nZ,A1>的无转置Load2D路径，完整搬入16*(n/16)个FP32 16x8分形。
其他资源/同步不变。以同一最小输入重查，再扩展原五例。


FP32 C2五例混合容差及CT L1均通过，S0/S1和同槽复用回归通过；证据evidence/stage2_fp32_20261118。
后续S3–S7的GDN2数学实现此前已逐Stage验证，本轮不改其计算/同步，只验证新的score值和GM偏移。
私有开发入口放行已实现的stop=0/1/2/3/5/6/7/8（不开放4），按3→5→6→8逐轮执行，
每轮前序回归通过才进入下一轮；正常7与debug8最后逐位检查。此举不声明后续阶段本轮已通过。

### 调用层首轮接入：三算子完整链路（2026-11-18）

FP32 Prepare逐Stage回归通过后，首轮调用层接入只放行已实现的A2/A3内部BF16/D128组合能力，
其他配置明确报错，不静默调用KDA融合数学。完整目标仍包含双路径、D64/FP16/A5，未完成部分继续记录。
完整公开ACLNN按api.md的单layout和两门签名接入；Stable只进行一次FLA_STABLE_EXEC，
未来的组合/融合选择放在GDN2 L2内部，避免两套ABI漂移。首次接入阶段通过同一接口直接验证组合链路，
在融合实现完成前不能把这视为已交付KDA全部选路策略。

L2顺序：检查所有原始shape/dtype/layout/cu/规范chunk_indices及公开输出→分别Contiguous→
qkv按BSND/BNSD/TND/NTD转为[1或B,HK/HV,S,128]→门按cu判BSND/TND独立转置并Cast FP32→
NormalizeTensorMeta→分配/复用Prepare规范输出→Prepare(stop=7)→ChunkFwdH→Finalize→必要ViewCopy。
不把某组stride用于另一组，不以reshape代替实际轴交换。rank3公开保存量仅补B=1的view，内部仍rank4。
公开attn rank按qkv rank；门TND不改变输出rank。输入initial_state若非连续则独立连续化，FP32状态保留。

全部内部矩阵均从executor分配；固定dense的H为[B,ceil(S/64),HV,128,128]，varlen为
[1,sum ceil(Li/64),HV,128,128]，BF16；v_new为[B,HV,S,128]，BF16；final_state为[Nseq,HV,128,128]，FP32。
state_v_first由FwdH/Finalize直接解释。公开保存量若同dtype、连续且规范shape可直接复用；否则
内部结果通过同元素顺序的ViewCopy回写，不新增原始gate布局分支。当前Prepare固定Save内部档，
12个内部输出均分配，是否公开返回仍由KDA开关决定；减少内部输出写回留到正确性通过后评估。

packed Finalize要求qgScaled/Aqk为[HV,T,D]，因此仅对这两个连续规范中间量去掉B=1 view；
v_new可保留FwdH输出的[1,HV,T,128]，H维度/顺序保持不变。调用原始L0而非三个L2，
让连续化、转置、子算子和回写进入一个executor/一次完整前向调用；子算子launch数仍为三段加必要辅助操作。
验证必须先跑C++真实ACLNN全链路，随后通过Stable公开入口回归相同输入；独立CPU FP64和固定FLA
比较o、final_state及所有实际导出槽，并保存initial_state调用前后值来确认副作用。


完整C++ ACLNN四种qkv layout使用相同固定FLA变长输入，11个输出的混合容差/CT L1全部通过，初始状态未修改。
Stable首轮在GetWorkspace（进入kernel前）被L2的ND格式校验拒绝。定位plog发现通用tensor holder按rank4
推断NCHW；C++ runner显式ND所以通过。GDN2适配改用已有nd_tensor/nd_optional_tensor/nd_logical_out_tensor，
保留每tensor真实stride并使用已存在的ND描述符契约，不删除格式检查、不改公共helper。
失败日志stable_descriptor_format_failure_20261118.log保留，重建完整wheel后用相同输入重跑Stable。


Stable第二轮已通过格式校验，但Prepare tiling拒绝chunk_indices：Python与KDA L0使用规范扁平int64数组，
新的私有tiling却只接受[NT,2]。C++ runner之前省略ci，未覆盖此差异。修正私有tiling同时接受
[2*NT]和[NT,2]两种等价描述，仍逐项严格检查规范pair顺序；不删除ci或规避其校验。
失败日志stable_flat_chunk_indices_failure_20261118.log保留，按host/tiling改动构建安装run包后同输入重试。

### A5 构建兼容增量

当前 CANN9.0.0-beta.1 的DAV_C310编译宏为 __NPU_ARCH__=3101，固定CATLASS的
UB Fixpipe常量却仅对3510声明，导致现有ChunkFwdH与新融合入口解析失败。新增
`common/kernel_utils/compat/ascend950_fixpipe.h`，仅在3101下补同义ROW_MAJOR+UB配置；
在ChunkFwdH入口及GDN2融合后端的CATLASS include之前引入。3510由CATLASS自身定义，
arch22不生成该常量。不修改CANN或third_party源码，不改变公共ABI；受影响调用为
ChunkFwdH独立算子和GDN2组合/融合后端，需重新构建两平台并回归A3组合路径。

### A5 dense 整块输出的 launch 边界修复（2026-11-25）

A5 实机 sow_13、sow_18 原始参数走融合路径时挂起。stopStage=9/10
分别证明 Prepare、Prepare+FwdH 可完成，完整执行在 Output/Finalize 阶段挂起；
独立三阶段诊断可完成。限制核数未消除故障。具体底层阻塞事件尚未确认。

L2 对 Ascend950 的 BF16 D128、无 cu_seqlens、S%64==0 且满足组合能力的输入，
统一选择已有的 Prepare → ChunkFwdH → ChunkKdaFwdFinalize 链路，通过独立 launch
建立阶段边界。输入、epsilon、use_exp2、输出契约和 CT 阈值均保持原值。
其他 SoC、FP16/D64、tail/varlen 的分派保留；本修复不声明底层融合 Finalize 已修复。
验收使用原 sow_01–sow_27，先复测失败两例，再回归该集合。

### A5 三算子 Prepare 的输出档位

组合入口在 A5 上检查 qg、q_hat、k_hat、q_rstd、k_rstd 五个输出槽。五槽均未请求时，
私有 Prepare 使用 Forward 档并传入五个零元素 ND 描述符。CANN launcher 的输出位置与
原 ABI 对齐。Prepare tiling 将档位转换为 `forwardOnly`，V0 与 V6 据此跳过对应 GM
buffer 的绑定和写回。Forward 保留公开 Aqk/Akk、内部 gk/kg/w/u/qg_scaled，以及
S1/S6 所需的私有 qhat/khat workspace。请求任一保存槽的调用和独立 Prepare 采数入口
使用 Save 档。

### 三算子 Prepare 的输入布局和 A5 C2 交接

- A3/A5 组合调用的连续 BSND/TND 输入带 FP32 门时，Prepare 直接读 token-major 数据。TND
  补一个长度为 1 的 batch 维。tiling 的 `inputSequenceMajor` 同时约束 q/k、v 与三张门，
  仍以 cu 确定变长 chunk 的起点。S0 的 q/k 用 HK 作行距，g/b_gate 和 S6 的 v/w_gate
  用 HV，字节间隙为 `(heads-1)*D*sizeof(T)`。gk 保持 head-major，由 S6 连续读。
  A3 入口用运行时 SoC 前缀 `Ascend910_93` 识别，Prepare 使用原 arch22 分块读取和 Save 档。
  其他组合沿用 canonical 输入转换。
- A5 三算子 BF16 D128 的 Forward 档对满 chunk 用 C310 Fixpipe 直接写对应 AIV。CG=2，
  每个 AIV 的第一个 TPipe UB buffer 起始地址为 0，目的区为其私有 bank 的
  `[0xD000,0x12000)`。四段仍按 `[rawAqk, rawLkk]` 存储，每段行数为 32，列数依次为
  16、32、48、64，合计 20 KiB，写出和消费均为 FP32。S1 最后一次 MTE3 读取结束后
  发布 C2 的进入信号，C2 在 PIPE_FIX 发 ready，S3 保留 MTE2→V 等待后就地消费 raw。
  S3 完成后走原 S4/S5/S6/C7 握手，下一 work item 复用前一个 work item 的 UB。
  尾块、Save、采数和非 A5 路径继续通过 GM relay。relay 也用于后续 C4 区域复用，
  本轮沿用原 workspace 布局。
- Forward 的 S1 将尚未载入写入门的 32 KiB UB 用作 Kplus 缓冲，与原 Qplus 缓冲同时
  驻留。每个 tile 共用一次 `exp(G[row] - G[mid])` 计算。Kplus 先做 FP32 `k*b_gate`，
  再乘指数因子。S1 的 MTE3 读完成后释放缓冲，S6 才载入 `w_gate`。
- A5 BF16 Forward 满块的 V3 使用寄存器指令解包 FP32 raw score、生成 Aqk 并求两个
  单位下三角叶逆。每行按原 source 顺序做独立 FP32 乘法和减法。上一行从寄存器转发，
  更早的行从 UB 读回。Akk 的 BF16 打包写入与 FP32 内部逆矩阵写入沿用原布局。
- A5 Forward 满块使用顺序 FP32 寄存器前缀和。V1 和 V3 跨阶段保留 G，V6 直接读取
  UB 中的 G。BF16 满块的 V1 参考 KDA 按 128 维行进行 VF 计算，向 C2 提交 FP32 操作数。
  V6 保留 qg 的 BF16 舍入后再乘 scale，并用已消费的两个向量门 UB 区保留 FP32 RHS，
  各整块写回一次。
- A5 D128 Forward 组合路径沿用 KDA 的逐 head 就绪和回收。每个 AIV 使用本地的 0、2、
  4、6 分别表示 payload ready、score ready、slot free、V3 已消费。AIC 对第二个 AIV
  把编号加 16。C2 每完成一个 head 就唤醒其 V3。V6 与 C4/C5 重叠，V6 在 MTE3 上
  消费 C4 的确认后才复用 payload ready 信号。C7 将 RHS 搬入 L1 后归还各 head 的槽，
  下一工作项的 V0 等到回收才首次写私有 workspace，之前可以装载和计算。
- 逐 head 调度保持每组 2 head 和每 AIV 1 个私有槽。满块走 FP32 raw score 直写 UB，尾块
  通过 GM 接收 raw score。Save 和采数使用原组级同步和对应数学路径。

## 3. 验收清单前向扩展设计（2026-12-09）

方案设计规则 V2。基点 `826e48f3`。本节记录阶段 03 的实现候选，已实测与待验证项在
[validation.md](validation.md#2026-12-09-前向扩展设计验证计划) 区分。公开范围按
[接口契约](api.md)及本轮[扩展范围](full_chunk_contract_proposal.md)。
CANNBot 采用 `ascendc-tiling-design` 的分核与 Buffer 分析、`ascendc-sync-audit` 的生产与消费检查点、
`ascendc-st-design` 的用例因子。A2/A3 共用 arch22，A5 使用 arch35 的加载、MMAD、Fixpipe 和同步实现。

### 3.1 路径与源码修改点

既有 BF16/FP16、D64/D128 的调用继续复用已验证模板。对旧模板未覆盖的维度、dtype、raw gate 模式、
序列边界或归一化组合，由现有 GDN2 融合 L0 选择新增通用模板。通用模板的 workspace 按核复用，
同一核组在一个 kernel 内完成当前序列和 head 的 Prepare、FwdH 及 Output。保留先前确认的 27 例选路和
性能目标。初版通用模板的性能结论以 profiling 为准。

门值范围不能单靠 shape/dtype 在 Host 判定。原性能实验也包含预激活 g，因此不能把所有该模式调用转到
通用模板来处理 reset。旧模板的 [V1 指数因子](../chunk_gdn2_fwd_prepare/op_kernel/arch22/chunk_gdn2_fwd_prepare_vec.h#L423)
按 band 计算重标定值，并对两侧输入限幅。对该路径增加设备侧检查作为候选：在 V0 扫描有效增量时估计
当前 head/chunk 的前缀跨度与限幅风险，正常范围用现有流水，风险块重算相对区间的 score 和端点衰减。
检查结果随 workspace 槽交接，AIC/AIV 对同一 head 使用同一阶段协议。风险区间阈值、旧槽能否容纳临时量、
以及对原 27 例的代价需用逐 Stage 数值和 profiling 决定，不能依赖调用端同步扫描门值。

| 层级 | 基点代码 | 方案 |
| --- | --- | --- |
| Python | [Stable wrapper](../../../../../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1276) · [KDA CPU 镜像](../../../../../torch_custom/fla_npu/fla_npu/adapters/triton_ascend_kda.py#L178) | 有 CPU 镜像时只读镜像，沿同一边界产生 Host cu/ci。缺省 scale 用逻辑 K。raw safe gate 的 None 沿 KDA 解析为 -5，并校验有效下界。实现推理 h 的参数校验。 |
| C++ Stable | [形状与区间](../../../../../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L88) · [输出分配](../../../../../torch_custom/fla_npu/csrc/src/stable_chunk_gdn2_fwd.cpp#L138) | 分开推导 K/V、容量、有效 token 和总 chunk。返回槽保持现有形状规则，h 按总有效 chunk 分配，ht 按逻辑序列数分配，tensor 行按容量分配。 |
| aclnn / 组合选路 | [参数与选路](../chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L90) · [旧调用链](../chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp#L229) | 提取旧快速路径的完整匹配谓词，通用路径单独规范化 descriptor。旧组合路径的 BF16/D128、无空段等约束继续有效。三门各按自身 dtype 读取或提升到 FP32。 |
| tiling 和地址 | [数组与 workspace](../chunk_gdn2_fwd/op_host/chunk_gdn2_fwd_tiling.cpp#L57) · [序列索引](../chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_utils.h#L143) · [地址助手](../chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_utils.h#L250) | 新模板用独立 `logicalK/logicalV`、`tokenCapacity/validTokens` 和 `totalChunks`。tile 的补齐列只存在于内部缓冲。Host 与设备共用一份记录偏移定义。 |
| kernel | [融合入口](../chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd.cpp#L65) · [旧融合后端](../chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd_backend.h#L50) | 保留旧模板代码；通用模板共享数学习惯，单独处理 K/V channel 分块、状态 tile 和输出。公共 FwdH 通用入口当前仍校验 K/V=128，独立 Finalize 仍限 BF16，不用它们承接新规格。 |

`safe_gate=True` 时，None 与显式 -5 等价，底层收到相同值即可。待解决的编码仅涉及
`safe_gate=False` 的 raw g。下界为 None 时是 softplus，显式传下界时是 bounded，两者仍需区分。
当前 Python 会把这两个调用都转成浮点下界，旧 aclnn 也用 `safeGate` 选择激活。
扩展实现将 `use_bounded_gate` 从 Python 作为末尾可选 Stable 参数独立传到 aclnn V2。
V2 与原 aclnn 路径共用 L2 编排。V2 仅承接 raw g、safe 关闭、显式下界的分支。
在两个现有 L0 增加末尾默认关的属性。tiling 按 `safe_gate || use_bounded_gate` 选择现有
sigmoid 模板，按 `safe_gate` 校验安全范围。旧 TilingKey 枚举和公开 aclnn 原型继续使用。
bounded 缺省 A_log 时复用 Vector 代码中的系数 1。

### 3.2 工作项、范围和地址

`C=64`，`Kp=align_up(K,64)`，`Vp=align_up(V,64)`。K/V 以 64 通道为主 tile，
矩阵行以 32 为最大基本子块。GVA 映射仍为 `hk=hv/(HV/HK)` 向下取整；
归一化保存槽由组内最小 hv 独占写出，其他工作项只计算自己的输入，不重写同一地址。
定长取 `begin=0,end=S`，变长取 `begin=cu[seq],end=cu[seq+1]`。
`global_chunk = sum_{i<seq} ceil(L_i/64) + local_chunk`（packed）。
定长 h 写 `[batch,local_chunk,hv]`，packed h 写 `[global_chunk,hv]`。
状态索引总用逻辑序列号；有效行 `min(64,end-start)`。原始 GM 行距按容量、layout 和逻辑 K/V，
尾区的 q/k/v/g/b/w 都须在搬入前以有效行 mask 截断。总 chunk 为 0 时，Host 或轻量初始化分支
只将 h0/零写到请求的 ht；h 的 chunk 维为 0。

通用模板先核算 `CG=1`。`work=seq*HV+hv`，核组按 `blockId+n*blockDim` 处理，
`blockDim=min(AIC,Nseq*HV)`。一个 work 内 chunk 按时间顺序串行，两个 AIV 按行或连续通道分半，
一方没有有效元素时仍参与同一交接。以固定 `sow_01` 的几何为例，Nseq=64、HV=8；
若用通用模板且 AIC=24，512 个工作项分 21 个满 wave 和 8 个尾工作项。实际 `sow_01`
继续走旧路径，Prepare 工作项 4096。对小 Nseq/HV 通用路径可能只有少量核活跃。
CG=2 在相同几何下为 256 个工作项，但两个在途 head 需要独立 state 和中转记录。首轮先串行复用，
再用 profiling 决定是否增加在途 head 数。新模板按 R01 的双 AIV 分片，旧模板按已有例外运行。

### 3.3 Stage 与数值控制

以下每个工作项处理一个序列和一个 value head。所有数学量在通用路径暂定使用 FP32。
Q/K norm 使用实际 K，状态的跨 chunk 累加始终 FP32。可见 o/h/W/U 等在各自公开写出点转换；
若 CT 对照显示上游某处需要低精度舍入，应固定同输入找出第一个发生差异的中间量。

| Stage | 执行单元与公式 | 缓冲生命周期 |
| --- | --- | --- |
| S0 | Vector。读 h0 或初始化 H，输出本 chunk 的入口 h。按 token 行分半计算 q̂/k̂ 的 norm。按连续 K 通道分半执行 raw g 激活及前后缀和。 | h 在写入 H 或上一轮完成之后导出。g 保留自然对数增量，G 为自然前缀；`gk` 输出根据 use_exp2 单独转换。 |
| S1 | Vector。在 chunk 的 16 行块上分别构造严格下方矩形的 Q/K score 因子。同一对行块的两侧使用同一相对锚点，通过相反方向的局部扫描求衰减。对角块按有效下三角直接按列积累，不计算被遮盖项的指数。 | score 因子走 tile 中转。同一对行块跨 Kp 的所有 tile 累加完成后才写对应位置。对角块只由一方写其行区间。 |
| S2 | Cube。对跨行块做 `Aqk_raw=Qplus@Kminus.T` 和 `L_raw=Kplus@Kminus.T`。左侧 Kplus 含 b，右侧 Kminus 无 b。 | FP32 MMAD 累加至完整 K，Fixpipe 写对应 score/L 矩形。计算与 S1 按 tile 完成标志交接。 |
| S3 | Vector。Aqk 乘 scale 保留对角线，L 取严格下三角；两 AIV 分别求 32 阶单位下三角的叶逆。 | Aqk 从此可导出。叶逆可复用 A 的目标对角区，L 的下左块留到 S4。 |
| S4/S5 | Cube。`T=L10@A00`，`A10=−A11@T`。 | T 优先保存在 L1，L1→L0 的布局和负号入口需按两代指令核验；A 保存至 S7。 |
| S6 | Vector。`X=b*k̂*exp(G)`，`Y=w*v`，`Qg=q̂*exp(G)`，`Kg=k̂*exp(reverse_exclusive_sum(g))`。 | 完成后一部分输入记录可原位变为 X/Qg/Kg。g 的逆序和独立计算，避免两个大负前缀相减。 |
| S7 | Cube。`W=A@X`，`U=A@Y`，内维为 64。 | W/U 按 Kp/Vp 的列块分别写出，保留到 S8/S9，A 在两次使用完后释放。 |
| S8 | Cube。`P=W@H`，内维 K。 | H 要再用于输出，当前阶段只读。以 32×64 tile 分步累加，P 临时写到 delta 组。 |
| S9 | Vector。`delta=U−P`。 | 与 P 同位置覆盖，写完后交给两个 Cube 消费者。 |
| S10 | Cube。`O=scale*(Qg@H)+Aqk@delta`，随后 `DeltaH=Kg.T@delta`。 | 先完成 H 的所有输出读，随后允许覆盖 H。O 两项先在 L0C 合并或先写工作区再求和，按 tile 保持 FP32。DeltaH 以状态 tile 向下一阶段交接。 |
| S11 | Vector。`H=exp(G_last)*H+DeltaH`，回写 o 和可选状态。 | H 更新完毕才能进入本序列下一 chunk。已输出的 O、delta 和状态增量记录回收。 |

R21 的特殊值按两条数据流控制。对非正 g 的跨块有效位置，选两行块之间的边界，
相对扫描令两侧的指数入参都非正，避免 `exp(+1000)*exp(-1000)`。对角块直接对有效
`(j,i]` 做区间扫描，避免从跨 reset 的长前缀相减。预激活输入若区间含正增量，跨块因子只有在
两侧指数都可表示时才使用；超出时切到局部直接累积，并单独对照 FP64。有效结果本身超出 FP32 的
行为需以参考结果确认。求逆仍有门值与 K 范数引发溢出的风险，需用量程验证初版工作域。
mask 从载入时限制 token 行和 channel，补齐位置在乘法前置零。scale 0 时 O 必须为 0，状态仍按原式更新。

### 3.4 资源预算与交接

以下是首个通用模板的设计预算，偏移从各自存储区起点算。GM 每核单槽按 512 B 对齐。
`pK=64*Kp*4,pV=64*Vp*4,pH=Kp*Vp*4`。K/V 最大 256 时，
`9*pK+4*pV+pH+96 KiB=1,212,416 B` 每核；24 核为 27.75 MiB，另计运行时 workspace 和必要的序列元数据。
公开 o/gk/Aqk/Akk 以及请求的保存槽由 Stable 独立分配，不计入这个内部临时容量。

| 区域 | 地址或容量 | 使用与释放 |
| --- | --- | --- |
| GM K 组 | `[0,9*pK)`。槽依次 q̂、k̂、g、G、b、Qg、Kg、X、W | FP32 ND，行距 Kp。当前 chunk 内读写，W/Qg/Kg 最晚到 S10，G 到 S11。 |
| GM V 组 | `[9*pK,9*pK+4*pV)`。槽依次 Y、U、P/delta、O | FP32 ND，行距 Vp。S11 末回收。 |
| GM H | 上一组末尾起 `pH` | 行距 Vp。一个 work 内跨 chunk 保留，S10 拿到最后一份只读数据后才允许 S11 覆盖。 |
| GM 矩阵和中转 | H 后连续 96 KiB。前 4×16 KiB 为 Aqk/L/A/求解备用，后 2×8 KiB 为操作数 tile，最后 16 KiB 为 Cube 结果或状态增量 | 中转 tile 最大 32×64。A/L 以 64 列组织。每个前向依赖和反向回收完成后才复用。 |
| 每 AIV UB | `[0,0x8000)`、`[0x8000,0x10000)`、`[0x10000,0x18000)` 共三个 32 KiB 矩阵区；`[0x18000,0x1c000)` 为 16 KiB 临时；`[0x1c000,0x20000)` 为 16 KiB 搬运与 mask 区 | q/k norm 最大 32 行 × 256 通道，gate 扫描最大 64 行 × 128 通道。S3 使用一个 32 阶叶块和求解 scratch；S6、S9/S11 按 tile 复用。占用上限 128 KiB，arch22 连续余 64 KiB，arch35 余 120 KiB。 |
| L1 | `[0,0x4000)`、`[0x4000,0x8000)` 为左右操作数 staging，各 16 KiB；`[0x8000,0xc000)` 为叶逆或 T 驻留 | 峰值 48 KiB，实际 zZ/Zn 或 zN/nZ 与 staging 写入格式按 SoC 核验。持有 T 时保留驻留块，左右 staging 只在 MTE1 完成后回收。 |
| L0A/B/C | 各自起点单槽，单操作数或结果有效数据 ≤16 KiB | 按 32×64×64 上界，留余量给 fractal 对齐。累加完成才 Fixpipe。 |

首轮共享区只有一份，禁止跨 tile 写同一槽。Vector→Cube 的一次中转最多写 16 KiB、读 16 KiB；
Cube→Vector 一次最多写 16 KiB、读 16 KiB。S4/S5 优先在 L1 复用 T，避免把该项额外写回 GM。
GM K/V 组重复读写量按实际 tile 次数计入 profiling，此预算仅约束峰值容量。L2 先沿既有默认。

统一的 tile 交接顺序如下。跨核 ready/free 的 ID 从通用模板私有域分配，以下列事件方向为逻辑契约，
实际硬件 ID、Fixpipe→GM 可见性和 L1 复用需在最小样例编译后逐项追踪。

```text
初始化：本核唯一 GM 槽为空，两个 AIV 和 AIC 进入同一工作项
V→C：AIV0/1 读有效输入，等 MTE2→V，产生各自切片
     V→MTE3，写 GM 不相交区间，MTE3 完成以后，各发 operand_ready
     AIC 等两个 ready，MTE2→MTE1→MMAD；最后一次读结束再回 operand_free
C→V：AIC 等 MMAD→Fixpipe，发布写完的结果，再发 result_ready
     AIV0/1 等 ready，各消费切片，最后读/写完成，各发 result_free
复用：下一次生产前等齐上一次的 free；尾行无效方按相同顺序发空分片通知
退出：所有已生产消息均已消费，结束当前 work 后才复用该核的 GM/H 槽
```

S10 的两个 Cube 消费者都完成后，才归还 delta。只有 H 更新完成事件才允许下一 chunk 读取 H。
两个 AIV 在空序列统一走状态复制逻辑，跳过本序列的 tile 通信。通用模板是核组本地依赖，
无需沿旧通用后端插入全核屏障。首轮评审需核实两代的真实事件编号、带尾块的合法 DMA 及 GM 中转代价。

### 3.5 通用模板实际落地与旧模板 reset 修正（2026-12-10）

通用正确性模板使用同一个 `ChunkGdn2Fwd` L0 的 AIV-only TilingKey，平台复用 Vector 基础指令。
此路径每个 AIV 独占一个 `(sequence, hv)`，没有 AIC 或混合核交接。用 FP32 行级乘加和归约
实现 3.3 节的 WY 数学。先实现此路径验证独立 K/V、FP32 及序列边界，3.3 节的 Cube 分片保留作为
后续性能实现方案。旧混合核模板沿用原来的 TilingKey、核型和选路条件。

| 顺序 | 计算 | 数据驻留和交接 |
| --- | --- | --- |
| S0–S3 | 加载 K/G 门，归一化，激活、前缀/后缀扫描。按有效 `(j,i]` 从后向前累加门增量并算 Aqk/L。通过单位下三角的逐行前代得到 Akk。 | K 和门增量各占一个 chunk 区，Aqk、Akk 分别驻留 UB。每个 AIV 只处理自己的 hv，Q/K 保存量由组内首个 hv 写出。X、Qg、Kg 写到本核的 GM 槽。 |
| S6–S9 | 用释放后的 K/G 区装载 X 和 Y，逐行计算 `W=Akk@X`、`U=Akk@Y` 及 `delta=U−W@H`。 | W/U 逐行导出。delta 写入本核 GM 槽。输入的 W 门只在生成 Y 时读取。跨 chunk 的 H 是本核私有的 FP32 矩阵。 |
| S10–S11 | 计算 `O=scale*(Qg@H)+Aqk@delta` 并写出。收齐 O 对旧 H 的读取后，逐 K 行更新 `H=exp(sum(g))*H+Kg.T@delta`。 | UB 复用为 Kg/delta。每个 GM 槽的消费者均在同一 AIV 内，使用 MTE2→V、V→MTE3、MTE3→MTE2 的核内事件。H 在下一 chunk 的入口可选导出。 |

最大 K=V=256 时，每 AIV 的 UB 为 172 KiB，含两个 64 KiB chunk 区、两个 16 KiB
矩阵区和 12 KiB 行缓冲。GM 每核为 `(3*64*K+64*V+K*V)*4`，最大 512 KiB。
48 个 AIV 时为 24 MiB，运行时前缀和公开输出另计。Host 使用逻辑边界计算每条序列的
chunk 起始编号，通过现有 L0 的私有元数据槽传入。此路径的 workspace 不随 T 增长。

旧模板的 V0 在可能出现大步长增量时检测 `abs(g)>8`，有风险就保留本 chunk 的 FP32
门增量，正常的 safe sigmoid 下界在 [-5,0) 可跳过检测。V1 用实际区间重新算有效三角的两个
raw score，并用逆序累加算后缀；分别借用 V6 尚未使用的 K/V RHS relay 存放。
V3 从修正后的 compact score 进入原求逆，V6 按 tile 读取修正后的后缀，再在最后一次读取之后
覆盖 relay。AIC 与 AIV 仍遵守原 ready/free 顺序。一个 AIV 在末次 slot 回收后才能开始下一工作项
的写回。A5 的风险块沿用相同的 relay 和 mask 逻辑。该修正的重点是强衰减和 reset，耗时与
CT 残差需实测。
