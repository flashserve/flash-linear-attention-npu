# BT32 U 对角精度候选验证

基线 `1bf5319675d59e7bef6914c55806470368050ffd`；候选分支
`exp/issue1462-bt32-accuracy-1210`，ABI10。只在独立 `source-native-chunkh` 修改，
原始分支 `exp/issue1462-native-ho-ub-isolation-1208` / `aca6ece8444c900c7f3cc27d9ef33fddd05cf22e` 保留。

复用参考为 `CHUNK_DEPENDENT V1`（来源 `a14961e9dfe8c8264768d67fb447101873da4ecf`）的
状态递推及 ready/free 生命周期；实际实现继续使用基线 arch22 gated preload。
本轮只改变 U 写出类型与 V1 对角输入修正，不调整阈值、输入、CPU 标杆或 W。

主任务提供的实际 A2 首轮 smoke/dense31/32/33：O 超阈均 0，HT 超阈分别为 1/5/5/3。
本轮本地复跑同一数学 BF16 模型和冻结输入/golden，混合阈值 `atol=.002, rtol=.02`：

| 场景 | 基线 HT 超阈 | FP32 U+diag HT 超阈 | 两版 O 超阈 |
| --- | ---: | ---: | ---: |
| smoke | 1 | 0 | 0 |
| dense31 / dense32 / dense33 | 5 / 5 / 3 | 0 / 0 / 0 | 0 |
| dense64 / dense65 | 8 / 6 | 0 / 0 | 0 |
| varlen_mix32 | 12 | 0 | 0 |
| dense_tail | 4 | 0 | 0 |
| group3_state / strided_state / varlen_strided | 1 / 1 / 1 | 0 / 0 / 0 | 0 |
| varlen_tail | 4 | 0 | 0 |

离线脚本和原始日志位于同级旁车 `source-native-chunkh.ai-work/{verify_offline.py,offline-r1.json}`。
日志保留输入、golden、数学模型和改动源码的 SHA256。全 32 mask 在 dense/packed 下逐元素检查
56064 行、2688 个 chunk-head、960 个空 AIV 分片，地址与真实长度边界全通过；
有效长度 1..32 的两 AIV calc 临时量与两份常驻 state 区间零重叠，峰值 calc 末地址为 32768。

主任务后续回报：上述源码 a5ea3638 的12个小例已经实机通过，本旁车未独立采设备结果。

## Vdecay 双 BF16 后续候选

从 a5ea3638 独立建立分支 `exp/issue1462-bt32-vdecay-1210`，协议 ABI11。
主任务发现perf5真实HT[8,3,111,23]=-0.005042657、CPU=-0.002827957，超过约0.00205656阈值；
其数学重放相符，单独取消Vdecay舍入有效。新候选只在私有BT32路径将Vg拆成BF16 hi/lo，
C2共享一次K搬运，两次MMAD延续同一FP32 L0C，最后一次Fixpipe；其余边界沿用a5ea。

同级旁车 `verify_vdecay.py` / `vdecay-offline-r1.json` 保留冻结文件和修改源码SHA256。
原有12例在两种hi/lo FP32累加模型下的O/HT超阈均0。perf5目标点：

| 模型 | 值 | 对CPU绝对误差 |
| --- | ---: | ---: |
| a5ea的Vg BF16边界 | -0.005042672157 | 0.002214714885 |
| Vg保留FP32 | -0.002923667431 | 0.000095710158 |
| hi/lo分别FP32矩阵乘后相加 | -0.002922147512 | 0.000094190240 |
| 同一FP32累加器继续逐项低部近似 | -0.002922177315 | 0.000094220042 |

源码提取22个本地事件操作并展开两次B装载，初末信用平衡；C2只有一次vec1Done等待，
一次K GM/L0A装载、两次MMAD、一次Fixpipe。有效长度1..32验证拆分UB区域，
物理核数1..48验证hi/lo平面不重叠且全部位于原vUpdate预留，新增workspace为0。

当前新候选仅完成本地源码和离线/静态验证，未编译、未上板。Cube指令顺序与低部MMAD的实际
舍入仍待硬件证据。编译、固定12例/六性能例精度、独立Prepare/H回归和同卡性能由test32统一排期。
