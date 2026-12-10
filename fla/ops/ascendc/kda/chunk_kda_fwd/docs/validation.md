# KDA C64 整体前向验证

## 本次集成范围

本次在 PR #1496 原提交 b73315d5 上整合冻结源码 a744bfd82 的生产代码和回归脚本。
不引入 experimental 目录、独立小算子后续修复候选、额外 replay/cache_dtype 接口、
新的算子注册、反向实现或诊断产物。生产代码与该冻结源码保持相同 Git blob；
验证文档重新整理为整体入口的当前范围。

验收对象是 `fla_npu.ops.ascendc.npu_chunk_kda_fwd` 整体调用。
独立 Prepare/FwdH/Finalize 的逐算子精度及公开 BF 缓存独立重放不作为本次验收项。
这不表示这些独立路径的既有问题已修复。BF16 主输出及原公开 BF 矩阵 dtype 不变，
初末状态、gk/rstd 等原本 FP32 的槽保持原合同；内部私有 FP32 计算不改变公开返回 dtype。

## 功能与路径

- A2/A3 C64，K/V 为 60/60、64/64、100/100、128/128、256/256、64/32。
  Q/K/V 保持各自原生 FP16、BF16、FP32 路线，不将 FP16/FP32 降为 BF16。
- FP16 g、beta 在公开边界分别精确提升，FP32 输入保留引用；转换计入完整调用。
- scale 省略/None 使用逻辑 K 的默认值，显式 0/负值不被默认覆盖；可复用
  `cu_seqlens_cpu`，不为比较设备值引入重复 D2H。
- dense、packed 混合空段、重复 offsets、尾块及 packed T0。空段 ht 保持 h0 原位模式，
  整体调用不改写 h0。无 cu 的 dense T0 仍按原合同拒绝。
- 保存/重算返回模式、已测 K-first/V-first、状态输出开关和 caller-owned 辅助槽。
- K128 BF16 已测强负/非单调 gate 及 norm-off 原失败修复；资格与幅度边界按真实代码执行，
  不据有限数量用例宣称任意原始幅度或恢复跨度全域通过。

每个有工作的 Prepare/FwdH/Finalize 保持各一个计算 launch。保留 Cube 主矩阵、
双 head/双 generation，所有 cast、pad/crop 和元数据任务计入完整调用。

共享 ChunkFwdH 也供 GDN 调用：空段状态路径及 Q128/N64 resident-right 的无消费 B 搬运
优化不能称 KDA 独占；非目标 Q/N、旧 BF128、KV256 和 direct K100 模式有独立保护记录。

## 已有实测与本次集成检查

| 来源 | 实测范围 | 使用限制 |
| --- | --- | --- |
| 原 PR b73315d5，A2/CANN 9.3 | K60/K100 三 dtype、两模式、三典型 shape、dense/两种非空 packed 的 108 例；caller/cache 24 例 | 原 PR 的历史证据，不是新提交同包结果 |
| 28e8ba75，A2/CANN 9.2 | 24 冻结、八组双模式、六 KV×三 dtype×两模式×dense/mixed-empty 72 配置；原遗留 13 例、head-major 合同及 SL2/偏移/T0 | 前序整体证据，不重标为 a744 或新 PR wheel |
| 冻结 a744bfd82，A2/CANN 9.2、910B3/UB 196608B | 47 fresh 整体调用原 CPU/全部存在槽位保护；八冻结 16 配置 native/public；ht 按实际 10 个请求计 | normal 原档 217 文件，归档 SHA256 见下文 |
| 同 a744 生产对象 | prefix54 与 fast54 交替的 queued8、双 stream4、四个整 workspace poison | 真实三代回绕与输入/别名保护，不当作所有并发场景的证明 |
| 本次生产集成 | Python 运行时契约、变更 Python AST、Git diff 检查和生产 blob 对应 | CPU 检查不能替代 NPU 精度或最终 wheel 验收 |

a744 正常原档 SHA256：
`6c3d658520869f7854bb89a42a73d3ccad88af82d982ebf989f886ad19bea831`。
其 source/staged/run/installed 和 33 native 对象已按原档核验；该原档使用任务 stage runtime，
不能据此声称最终自包含 wheel 已通过。历史输入、参考与断言不改，失败/跳过不计通过。

## 可复现入口

```bash
# CPU：运行时分派、别名、参数默认值和 metadata 合同；需 torch 的项目会明确 skip。
python tests/test_stable_only_runtime.py

# NPU：整体入口的空段/返回合同回归，参数说明见对应脚本 --help。
python fla/ops/ascendc/kda/chunk_kda_fwd_prepare/tests/p32/compare_empty_forward.py --help
python fla/ops/ascendc/kda/chunk_kda_fwd_prepare/tests/p32/compare_public_pad_reuse.py --help
```

## 性能口径与未完成事项

性能项由任务验收决定接受，不再为窄差增加优化。a744 最后确认的 H96 norm-off
非单调 SAVE 首腿 public/Trt median 为 33.6449699402/33.9586791992 ms。
原 H96 运行记录仍为 partial，缺失退出/未收齐腿保持原状，不补写完整通过或挑样本。
旧阶段的完整矩阵仅绑定各自源码/包，不能拼成当前提交的完整测量矩阵。

最终同 HEAD fresh 正常全 key Stable-only 自包含 wheel/embedded OPP、独立安装及同包
整体用例/三典型 case 验收尚待完成。当前 PR 也未完成 A3/A5 构建运行、Example/ST、
仓库双平台 NPU CI 和 review 门禁，不申请据历史结果直接合并。

额外诊断中的超大原始幅度、强恢复及零因子构造仍存在数值边界记录；独立三段 BF 重放
也有未修复精度问题。这些未计入整体通过用例，不放宽容差，也不声称已经全域解决。
GVA、CP、Graph、C32、Recurrent、独立 Gate 和 backward 不属于本次更新范围。
