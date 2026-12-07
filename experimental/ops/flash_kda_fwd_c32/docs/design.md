# FlashKdaFwdC32：已验完整前向的独立实验接口迁移

动态metadata扩展：L2接收有限double `lower_bound in [-5,0)`，转FP32后经L0属性、Host packet传入所有gate路径。实际零、正数、非有限或小于-5的double拒绝；极小负double可能按FP32语义舍入为负零。内部状态仍为BF16。

除原14个专用配置外，增加H4/H8通用控制，接受Host INT64严格递增`[0,...,T]`的任意正长度分段。SDK将cu物化为GM输入；AIV在同一MIX内DMA相邻边界，生成每序列256B的不可变frame，位于NS1 dense-tail工作区之后，初末态缓存之前。额外空间为`Nseq*256`，最大32MiB。根packet保留实际Nseq；frame中的局部`[0,L]`只是复用现有数值body的视图，不限制公开cu段数。

全gang先join seed/metadata写入，再按原序列顺序复用dense-tail完整Prepare/score/solve/state/output。所有actor读取frame前失效scalar数据缓存。每轮分别平移token和状态基址，最后统一SyncAll，之后才允许下一Initialize/slot复用；原FIX、LOAD、MTE3真等待及发布/FREE不变。dense-tail也处理整块，beta使用支持非对齐起点的DataCopyPad；末尾由TailMemory按真实rows搬运q/k/v/g/beta并补零，不越过真实输入范围。末态VK转置在所有序列结束后处理全Nseq。

通用路径保持一个MIX，不在Python逐seq循环，不引入C64或额外数学launch。它按序列串行复用gang，大量短序列增加同步成本；原八项倍率不能外推至任意cu。原dense/满足并行比例的三段路线保持原选路。动态版本的实际验证范围及raw结果由对应交付记录给出，历史成绩不替代新packet验证。

方案设计规则版本：V2。公开契约只在 [api.md](api.md) 定义；CPU标杆、输入工厂及精度规则沿已验版本，验证资产单独归档。本设计迁移已验的数学实现，
不重新选择融合、数值断点、slot 或物理分工。

## 1. 目标

精确生产底座9011ac0b，交付工具底座69da4eb6；S2协调接纳回执已绑定。
完整调用链为：实验Python真签名 → 实验Stable dispatcher → 新42参数
GetWorkspaceSize / Launch → 共享能力/metadata判断 → SDK模板key → 完整C32
Prepare/score/solve/state/output/原生tail。旧正式包只作为外部对照。

原S2已验14个whole/tail family和20/24模板配置逐项保留；本轮默认仍选已验20。
24模板保留编译和容量合法性，实际策略及设备验收待后续，不新增客户核数参数。
新算子不读取正式KDA的选路环境变量。Host从描述符和实际平台推导唯一family。

### 1.1 工程与kernel身份选择

现有实验框架`experimental/scripts/experimental_manifest.py:create_manifest`
要求每个算子一个OpDef文件、一个OP_ADD、同名kernel入口，并核对真实打包对象和
源文件。采用单一公开OpType `FlashKdaFwdC32`、16个内部family模板值（14个原策略、2个通用控制）及20/24
两个ACTIVE_AIC实例；共32个编译key，不要求32个运行可达key。

七个主配置及其tail配置集中在`arch22/flash_kda_fwd_c32/flash_kda_fwd_c32.h`。
主控按各策略的原编译常量实例化common/matmul/vec中的共享实现，实例化结束后清除
私有配置宏；没有独立的配置文件或按配置复制的实现。Host与Kernel共用的布局和
CorePlan契约集中在common的纯C++部分，设备定义只在内部策略实例化时可见。
数值语句、地址和同步操作保留，通过真实重编及设备验证与原已验对象对照。

公共入口以模板常量选择一个family，实际一次调用仍一个MIX。不存在逐family运行、
重复Prepare或预制数学因子。改名/合并SDK注册可能改变codegen，不能宣称新旧.o
SHA相同；必须做旧S2/新实验实际输出字节及完整性能控制。

替代方案评审：把14个内部OpType直接塞入现有单OpDef审计会破坏包身份约束；
放开审计却不补闭合不采用。改写全部数学宏为运行时配置会引入数值/流水变量，
本轮不采用。新的注册方式属于工程迁移变量，不是算法收益。

### 1.2 阶段与规则适用范围

本轮是已验实现的接口迁移，Stage数学、内存、同步和任务域继承S2独立接纳。
按01确认新接口、02绑定原CPU参考、03记录迁移设计、04迁移/接入、05验证实际
公开入口。用户已明确授权自审和执行，无额外逐helper确认步骤。

原实现采用独立producer/consumer角色队列。用户要求保持其调度，故不按通用
R01/R20把它改成固定AIC及其两个AIV的head-half组，也不把小T的blockDim改为head
工作项数；这些改变将需要另一个算法阶段。A2/A3使用既有Vector API序列，R12的
单VF规则不用于把本轮迁成A5 VF实现。R03/R08/R11/R13/R17/R21仍逐项保留和核验，
不能因新接口绕过容量、最后读或数值保护。

## 2. Stage 0–N完整详设

### 2.1 符号、任务和资源

字节为地址单位；C=32，K=V=128，h为head，s为sequence，c为该seq的local chunk，
L_s为真实span长度，n_s=ceil(L_s/32)，n=sum(n_s)。真实token起点为cu[s]+32c。
tail的虚拟块不会拼接相邻sequence，输出只写有效行。

物理N/P/Cs/Vp/Vc与逻辑task/slot分离；下表为唯一继承政策。

| family | N | score AIC P | state AIC Cs | Prepare AIV Vp | consumer AIV Vc | tasks | slots | V bands |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H4 dense |20/24|12/16|8|40/48|0|4|8|2|
| H8 dense |20/24|4/8|16|40/48|0|8|8|2|
| H4 cu |20/24|12/16|8|24/32|16|12|4|1|
| H8 cu |20/24|4/8|16|40/48|0|24|4|1|

例：H8/T131072、cu=[0,16384,49152,131072]，n_s=[512,1024,2560]，
n=4096，逻辑head-chunk job32768。4个score各8192job；8个long state各2560、
8个combined-short state各1536；40个AIV前8各820、其余各819。它是20/40常驻
协作pipeline，不是按总job发起多个kernel wave。尾部不同actor独立drain，首个
初始化SyncAll包含整个已选gang；零job actor也参加初始化同步。

Host实际查询arch/AIC/AIV/UB/L1/L0A/L0B/L0C；共享Select/Fits保留S2数学无关的
能力判断。最低峰值UB192640B、L1200KiB、L0A64KiB、L0B56KiB、L0C128KiB，
均来自已验分配；未知/不足拒绝。实际A3回执196352/524032/65536/65536/131072B
不变。ABI packet232B，前80B及cu偏移48B不变，之后Plan88B、State32B，以及lowerBits/roundsOffset/metadataVersion/tokenBegin各8B。StateIOVersion=2防止旧packet混装；CorePlan版本不变。

### 状态端点

可选初态为FP32接口。启动时AIV将KV/VK初态转换到workspace中的canonical KV BF16缓存，全部MTE3退休后参加原有初始化SyncAll；Cube按seq/head/V band加载真实seed，三段切换重载对应seq。H4 cu原有Vector状态通路也按seq/head/band/lane读取该缓存。没有新增数学launch或更改热循环递推精度。

末态从每个sequence最后chunk的真实BF16快照导出FP32。KV直接写输出；VK先写canonical FP32缓存，所有writer退休并统一SyncAll后由AIV转置到独立输出。初态只读，输入/输出/workspace范围相互校验。新增空间仅为初态缓存`Nseq*H*32768`字节及VK导出缓存`Nseq*H*65536`字节，端点独立UB峰值145KiB，小于原有192640字节峰值。S00跳过端点搬运与额外导出同步。FP32是接口dtype，不是FP32主状态精度保证。

原生尾块把实际有效行数传入gate准备：在激活之后、prefix扫描之前将补齐行的log-decay置零。这样末态停在最后一个有效token，补齐行不会额外衰减状态。whole路径默认32行；无额外launch或workspace。该修订会改变部分尾块attention的舍入，必须使用原CPU FP64标杆复核，不能继承旧尾块的输出字节证明。

### 2.2 Stage总览及实现边界

| Stage | 执行单元 | 既有功能 | 主要空间与后继 |
|---|---|---|---|
| S0 | Vector | norm、raw gate/beta、prefix/factor输入、Gamma及tail Pack | UB双work bank → GM record；score/state读取 |
| S1 | Cube | 两类32×32 score | L1/L0 → GM score；Solve读取 |
| S2 | Vector | 保留原三角solve和M/A舍入 | UB → GM解后记录；consumer读取 |
| S3 | Cube | Corr、state递推和attention；dense V64两个band | L1/L0、GM scratch、最终output |
| S4（H4 cu） | Vector | 原consumer Vector部分与释放 | 独立UB/GM；不强行归入Prepare |
| ST | Vector | 原tail Pack/Finish和有效区处理 | 固定tail区域；包含在同一次完整调用 |

各阶段的完整公式/计算顺序和buffer地址以四个实现头文件为准，编译配置在主头文件列出。BF16断点保留；公共数学语义见api.md。开发溯源与验证原始材料单独归档，不随算子目录交付。

S1是BF16矩阵输入、FP32累加的32×128 @ 128×32形式，操作数实际投影和scale已
由S0生产，沿用原各配置的score顺序。S3包括32×128 @ 128×Vband及128阶state
相关MMAD；具体转置、NZ物理布局、独立L0C槽和Fixpipe出口沿原source保留，不
额外应用分配律。Vband是dense64、cu128，不能复算一份factor给两个dense band。

### 2.3 片上/GM地址与生命周期继承

以下为共有arena索引，具体family的实际激活子区间及局部重用保留在私有源映射中。
它不是把所有arena内不同生命周期对象同时视为活跃的新分配。

| 空间/半开区间 | 原对象与份数 | 生产/最后消费/复用条件 |
|---|---|---|
| UB[0,32KiB) | StateUb，BF16/FP32依原阶段重用 | 原Prepare/Solve/consumer局部事件后复用 |
| UB[32,40KiB) | VUb | 当前job搬入，原stage最后消费后复用 |
| UB[40,44KiB) | MetadataUb | gate/beta metadata，关联work bank最后读 |
| UB[44,112KiB) | Work bank0，68KiB | 当前job计算/发布退休后复用 |
| UB[112,180KiB) | Work bank1，68KiB | 下一job预取，不能覆盖尚未消费bank |
| UB[180,188KiB) | packed Gamma/indices扩展 | 沿配置激活；原本地事件保护 |
| UB[188KiB,188KiB+128B) | dense gate-preindex峰值扩展 | 仅原配置使用，不增加新生命周期 |
| L1[0,96KiB) | 六类P-field，各2×8KiB | 原MTE2/LOAD最后读保护；不跨FIX保护搬运 |
| L1[96,104KiB) | M/A两块4KiB | 原score/solve交接 |
| L1[104,120KiB) | Ccorr驻留16KiB | 原独立L0C槽/FIX退休保护 |
| L1[120,136KiB) | Y区域16KiB | 原MMAD/LOAD消费后复用 |
| L1[136,200KiB) | 原state arena两个32KiB位置 | 对应family实际只激活所需band；最后读保护 |
| L0C[0,32KiB) | E ping/pong保留区 | 原M/FIX事件闭环 |
| L0C[32,64KiB) | 两个short结果区 | 原score/Corr依赖，不挪移跨保护区 |
| L0C[64,128KiB) | Delta/state区 | 完成MMAD累加/Fixpipe后复用 |

L0A/L0B峰值64/56KiB；小形状有较小活跃区，保持原AllocEventID、localRead/
localWrite、readsRetired和drain。初始化身份矩阵、flags、scratch都属于完整调用。

GM基础record180KiB：P-fields[0,48KiB)，MA[48,52)，Ccorr[52,60)，Score[60,68)，
D[68,84)，Delta[84,148)，State[148,180)。逻辑slot和family补充区索引保持，
不把这个共有record的字段名当作每个family都同时保存同样对象。
whole user workspace沿已验值：H4dense7502336、H4cu10453760、H8dense14969856、
H8cu20880896B；tail使用同一`Layout<H,sequences,base>::Bytes`，包含原seq尾缓存。
总workspace再加实际`GetLibApiWorkSpaceSize()`，不预设系统常量。

### 2.4 ready/FREE和执行顺序

| 资源 | owner/发布 | 等待/最后读 | 复用 |
|---|---|---|---|
| FactorEpoch | S0 MTE3退休后 | score及consumer按原lane等待 | 原slot代际 |
| ScoreReady | score FIX退休后 | S2 Solve读取 | Solve退休后的原释放 |
| SolveReady/Gamma | S0/S2各自完成后 | state/output实际所需operand | 原最后读后FREE |
| FREE两lane/band | 原consumer最后读取/搬运退休 | 下一producer复用前检查 | 不提前发布、不合并FREE |
| 本地MTE/LOAD/MMAD/FIX事件 | 原producer pipe | 原consumer pipe | 完整Set/Wait/drain保留 |

```text
初始化原flags/identity/scratch；全已选gang SyncAll
score: for f=scoreWorker; f<jobs; f+=P:
  等FactorEpoch(task,slot,epoch)；原score MMAD/FIX；发布ScoreReady
prepare: for f=worker; f<jobs; f+=Vp:
  当旧slot未释放则等原FREE；原Prepare；未来lease只探测不阻塞当前Solve
  等当前ScoreReady；原Solve和发布；交替bank，原事件退休后再复用
consumer: 按原head/band/sequence顺序推进chunk：
  等实际Factor/Gamma/Solve；原Corr/E/Y/state/output；最后读后归还原FREE
  seq边界置零；tail只处理当前seq有效行；最后任务drain
零job actor参与初始化而不虚构ready；所有原Set有对应消费/排空
```

原四/eight slot及epoch首次/回绕/末任务协议、H4cu `(Encode/P)&1` owner、H8cu
独立初始化全保留。改名不改变地址获取/释放顺序。没有加入未经闭环的等待诊断。

### 2.5 新调用层和错误/缓存边界

公开BSND B1描述符可以直接传给新Host；flat GM地址不需要数学适配。Host读取
T/H位置并生成同一个packet，kernel始终处理原flat地址。cu/indices只规范为Host
INT64信息；专用路径cu值进入packet；通用路径通过executor的ConvertToTensor由SDK物化为GM metadata，kernel实际DMA cu，不读CPU地址。L2验证初末态和其它属性/输出开关；Host复核形状/dtype/metadata/family/容量。

L2与Host共享同一private shape/cu/variant选择头，避免分叉规则。Python仅规范
默认值和metadata表示，不执行语义预检。chunk_indices若非空须等canonical sequence-major
序列，不能忽略错误metadata。输出新分配且不别名输入；直接C API也校验已知
input/output描述符及别名。workspace/executor按实际CANN两段协议执行；有效调用
用poison/canary验证。具体pointer属性和错误码依据目标SDK头，不猜数值。

策略固定为已验20、带版本身份；全部T/cu/whole-tail和属性进入缓存身份。此阶段
不迁入正式KDA环境开关或公开requested_aic属性，Host保留实际容量查询及20/24
共享Select代码和两个编译实例。24目前不可从公开路径自动选中，明示未上板。

Stable适配使用一条FLA_STABLE_EXEC，42参数C ABI逐项检查。Python返回12槽，
dispatcher按框架返回前11槽；attention及请求导出的末态有tensor。Host metadata的CPU tensor是
明确的参数位置，其原始descriptor与其余data tensor一起由ACLNN检查；Python/Stable不重复校验。通用实验invoke改动需要
回归RWKV8现有装载/参数逻辑，不改其数学和schema。

### 2.6 精度/性能/装载验证

最初迁移阶段的变量是新工程身份/注册包装；状态扩展另见本文件端点与尾块说明。数学源码反向归一化先等原Git，再构建真实实验
wheel；验证新公开C ABI符号、RECORD、OpType、28编译key与实际20策略key、
独立vendor/launcher和正式C64同进程共存。公开无chunk_size/核数参数。

所有14迁移family有真实新入口路由/attention实际输出；复用原输入/CPU黄金须
读回实际字节SHA，原mixed whole/head/seq首尾/尾块及NF0。少量代表shape对照
S2/新实验/C64完整调用，warm2/repeat5、正反序、同chip/session/input、ai-core-off，
C64每call先sum连续三task；新调用全部task计入，不扣tail/初始化/复制。
短T、显式cu、metadata错误、dtype/format/stride/device、未支持属性与输出均有
真实公开错误出口，CPU小测不替代设备/ABI验证。

原八项S2最小1.851246787是历史回退基线，不预设改名获得新收益。状态扩展前A2/A3
各FINAL20已验；状态版本A2完成20项输出覆盖、48项原mixed及真实recurrent接续，A3本轮因公钥认证失败未验。真实A2/A3范围分别记录，24/48、ATK/MSS和额外wait因果
诊断不冒充通过。失败保留精确版本与原始材料；旧S2工作树/包/输入/黄金不覆盖。

内部SDK属性`execution_policy=276`为唯一定值的保留缓存身份，L0只传编译期常量，Host独立拒绝其他值。
它进入INFER_SHAPE/launcher OP_ATTR以及原有L2 DFX身份，Python/dispatcher/42参数ACLNN均不暴露它，也不能用它选择24核。
这使固定策略版本在两层缓存中显式可见；24编译实例仍不可经公开请求自动选中。

Torch公开格式0/2/30/47由Stable查询后作为真实descriptor传给ACLNN。ACLNN统一检查物理格式和连续性，再在executor自有view中规范化为ND；无format cast或数据复制。

### 缓存句柄协议修正（v4首错）

实际GDB首调句柄为executor，重调句柄首字为SDK `K_CACHE_WRAP_MAGIC_NUMBER=0xAFBECDDCEBFA`。
第二段禁止对不透明句柄调用`GetWorkspaceSize/GetInputTensors/GetOutputTensors`；实际首错栈为
`OpExecutorImpl::GetWorkspaceSize`。按SDK惯例只由`CommonOpExecutorRun`解释和运行缓存句柄。
v5曾将exact容量守卫委托SDK；v6真实负向请求证明该假设不成立。最终使用下述v7每调用准备记录，严格校验容量、别名和device，不再委托SDK截获这些参数错误。原失败与缓存首错证据保留。

### 逻辑shape与真实storage extent（v5 direct poison首错）

普通Python/cached/显式metadata已完成T1/H4的原mixed检查，随后直调canary的flat storage descriptor
在InferShape按rank1解释。L0现在用executor-owned CreateView临时提供逻辑shape给InferShape，随后在
ADD_TO_LAUNCHER前恢复真实storage extent、原stride和offset，并保持logical original shape。
不修改caller descriptor；不改变数据地址、分配数值中间量、调用Contiguous/ViewCopy或增加NPU launch。
Stable传ND格式的flat真实extent descriptor（已有TensorArg工厂），从而同样保留合法连续offset view的物理容量。
真实poison/canary和动态cache再次验证后才收口；不把普通调用通过当完整迁移通过。

### 完整workspace守卫与一次性准备记录（v7，取代v5委托exact容量的假设）

v6直接poison的有效输出/IO与workspace边界已经通过，但P009实际接受returned-size减1；因此不能把SDK接受行为称作严格容量守卫。
GetWorkspaceSize现在返回本算子一次性opaque准备记录（公开opaque类型不变，42参数签名见api.md），其中保存SDK真实或cache-wrap句柄、
精确required bytes、device及当次8个必选数值IO和2个可选状态IO的实际地址范围。显式调用SDK GetFromCache保留原L2缓存/策略身份，不让cache-hit提前
绕过准备记录；内层launcher仍为同一OpType/全量C32。没有全局句柄表、跨调用地址缓存或数学预处理。

第二段只读本记录检查exact容量、workspace/IO别名、地址加法溢出和真实NPU device；不解引用SDK句柄。验证错误不消费记录，
更正workspace可重试同一记录；验证通过后以RAII消费本记录，并将内部SDK句柄交给标准DFX/CommonOpExecutorRun管理。
配对调用成功后记录释放，无额外NPU launch。调用方须按两段协议在一次准备后调用本算子第二段一次，不跨算子使用或自行解包，
成功提交后不得复用该句柄。未调用第二段即丢弃准备结果不属于合法配对调用。最终以真实poison/同句柄错误重试/cache/alias门禁验收。

### 连续offset输入（v8补验首错修复）

v7的17项普通输入已通过，但额外的全输入512B前缀view在A_log上暴露CreateView校验：
原实现以逻辑storage shape加真实offset创建描述符，对只有H个元素的A_log，SDK认为offset超出逻辑storage。
v8先用真实物理storage extent和offset创建owned view，再将临时storage shape/offset改为逻辑shape/0供纯InferShape使用。
InferShape结束后恢复真实storage extent/offset/stride，才提交launcher；数值地址和caller descriptor始终不变。
该变化只在Host描述符准备；数学packed ELF须逐字节等v7，并由连续offset输出、全部parent哨兵/输入字节和实际offset metadata复验。


## Kernel source organization

The entry is `op_kernel/flash_kda_fwd_c32.cpp`. Implementation is limited to
four headers under `op_kernel/arch22/flash_kda_fwd_c32/`:

- `flash_kda_fwd_c32.h`: named policy configuration, initialization, worker scheduling, pipeline startup/steady state/drain and route dispatch.
- `flash_kda_fwd_c32_common.h`: pure C++ Host/kernel metadata, CorePlan, buffer offsets, epoch contracts, counters and tail addressing/copies.
- `flash_kda_fwd_c32_matmul.h`: Cube load/MMAD/FIX helpers and operand/result slot ownership.
- `flash_kda_fwd_c32_vec.h`: gate/prefix, normalization, factor generation, inverse/solve, correction and deferred projection publication.

The master performs bounded re-entrant inclusion for the fourteen accepted
policies. Stable private symbols retain codegen comparability; the implementation
bodies appear once. The SDK template registration header remains at the kernel
root because Host and Kernel consume the same key declaration.

The older component layout is retained in commit `8c6a7bdb` for rollback. The
interface, equations, rounding boundaries, resources, events and CorePlan policy
are unchanged. Consolidation is validated independently of historical benchmark
results; it is not a new algorithm or performance optimization.

### 参数校验归属

Python只解析默认值、将列表metadata转为Host tensor表示并路由；已有tensor不转换dtype、不连续化、不D2H。Stable只分配attention、查询真实格式及组装descriptor/stream，所有请求完整传给ACLNN。ACLNN第一段统一校验42参数、metadata真实placement/offset与固定能力；校验完成后才探测SDK缓存。三个输出/recompute bool均在L2显式拒绝非默认值。数值内核、CorePlan、槽位与同步协议未改。
