# A3 Flash KDA CP 前向缓存验证

用当前源码编译独立库。激活对应 CANN、SHMEM 和 Python 环境，确认空闲设备后，每个 PE 启动一个进程并绑定独立设备。
所有 Rank 使用相同版本，设置 `FLASH_KDA_CP_LIB` 指向同一版构建结果。测试树和库必须对应。
分布式测试需要 `WORLD_SIZE`、`RANK`、`LOCAL_RANK` 和所有 Rank 共享的 `BOOTSTRAP`。
Gloo 测试还需 `MASTER_ADDR`、`MASTER_PORT`。可用 torchrun 在单机启动并设置独立的 SHMEM 引导端口。
每项测试使用独立空目录运行。普通解释器需能导入当前的 fla_npu.cp。

| 入口和参数 | 并行度 | 检查项 |
|---|---|---|
| test_zigzag_context.py、test_memory.py | CPU | 逐段计块、边界、显存和 PE 映射 |
| test_cache_exact.py | CP2、CP4 | 31、32、33、63、64、65、129 的段宽，跨卡、折返、掩码、KV/VK、段上限 |
| test_cache.py all | CP2、CP4 | 33 个场景。按自然顺序递推和分块三角求解检查缓存 |
| test_cache.py full_matrix | CP2、CP4 | 16 组全量前向，覆盖初态、sigmoid、归一化、四布局 |
| test_cache_session.py auto | CP2 | 边界缓存、四布局、切片、转置、离散通道、拒绝重叠、异常退出、67 次连续提交 |
| test_cache_session.py 加协议名 | CP2、CP8 | 分别指定 intra_direct_relay、ptp_scan_em、hierarchical_scan。CP8 另测分层配置 |
| test_layout.py base 或 zigzag | CP2 | 四种布局逐位一致 |
| test_zigzag.py perm 或 tnd | CP4 | 非顺序 PE 与序列优先输入 |
| test_extended.py 40 0 | CP2 | 扩展全集 |
| test_extended.py 40joint 0 或 40joint 20 | CP4 或 CP2 | 联合用例与配额 |

每个 Rank 都必须正常退出并出现 validated。解析用例逐位检查，随机输入按 test_cache.py 中的固定容差核对指定缓存，
随机 out、H0 和 final_state 的相对 L2 为诊断项。失败先保留实际与期望值，按字段与阶段定位。

## CP2 性能

固定相同输入、设备、拓扑和配额。每个 Rank 用 msprof 包裹 Python 入口，分开输出。
`bench_extended.py sweep 0` 在基线和新版各运行一次，再交换顺序。用 `small 0` 复核 HV=2。
`bench_cache.py base 0` 用于基线，`bench_cache.py saved 0` 用于新版。
每个版本目录下将标准输出保存为 rank0、rank1，op_summary CSV 分别保存为 summary0.csv、summary1.csv。
运行 `python summarize_cp2.py BASE_DIR NEW_DIR OUTPUT.csv`。脚本检查任务个数，丢弃每组第 1 次，
逐轮取较慢 Rank 的 Task Duration(us)，再对后 5 次取中位数。
额外任务只计同一 Rank 的同步点和主核之间的设备任务。合计按 Rank 先求和，独立取中位数的两列不能直接相加。
显存列为各 Rank 中最大的 PyTorch 活跃分配峰值增量，参考另列的实际输出总字节数。
独立库工作区、SHMEM、调用前已分配的输入和驱动开销不在该增量内。
