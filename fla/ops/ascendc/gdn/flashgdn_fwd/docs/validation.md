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

当前仅为候选源码和离线证据，CPU 模型没有模拟 Cube 指令顺序。主任务安排窗口后，需实际编译
FlashGdnFwd，复跑固定开发例的 O/HT、原独立 Prepare64/128 和 ChunkFwdH 受影响回归，
核对 ABI10 的 FP32 U 阶段采数，再在同条件下比较性能。当前没有新构建、NPU 精度或性能通过结论。
