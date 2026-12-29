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

## 动态段与并行缓存

使用同一份源码构建独立库，在每个 PE 上以普通 Python 运行 `run_parallel.py`。
沿用上面的会话环境，另设 `LOCAL_WORLD_SIZE` 为每台主机参与测试的 PE 数。
该测试入口使用相邻 PE 对调的映射，要求偶数个 Rank、各节点 PE 数相同。
跨节点 CP16 采用两个节点各 8 个 PE。普通启动使用设备默认配额，`--quota 20` 在流上设置并读回资源配额。

| 参数 | 验证内容 |
|---|---|
| dynamic | 63 至 2048 段、单卡超限、非均匀段、跨卡及折返。CP2、4、8 增加 FP64 随机场景 |
| cross | 跨节点短分片 FP64 检查，每个逻辑分片 3 行，覆盖 h、重算、重算带 h 和全量保存 |
| handoff | 末态接续、初态掩码隔离、H0、h、vNew |
| numeric --protocol db | CP2 随机输入，四布局与逐字段误差 |
| numeric --protocol mr | CP8 随机输入，分层扫描 |
| numeric --protocol slice | CP2 时间切分形状 |
| exact | 解析值与各字段摘要，覆盖普通推理、仅末态、推理 h、训练重算、重算带 h、全量保存 |
| cache | 每卡 2048 个 token，HV 为 4、16、24 |
| segments | 动态段性能，含低 HV 短段及不同保存模式 |
| legacy | 1、63、64 段的原有输入性能 |

`exact` 与 `cache` 可选 `--protocol db`、`--protocol mr` 或 `--protocol slice`。
DB 指定倍增。MR 指定分层，在不满足条件时允许回到倍增。
Slice 通过可切分的形状触发自动策略。核验命中要同时查看每个 Rank 的 msprof 任务名、模板参数和 Block Num。
使用 `--baseline` 时不向冻结版写入强制协议。运行冻结版时须同时选择该版 Python 包和库。
新旧版分别启动进程，保持输入、PE 排列、配额相同。性能套件丢弃每组首轮，
对其后三轮每轮先取所有 Rank 中最大的 Task Duration(us)，再取中位数。
解析检查、FP64 比较、性能采样分别运行，输出摘要只用于跨版本核对。

`test_segments.cpp` 和 `test_cache_routes.cpp` 分别校验动态规划与缓存协议一致性。
用 C++17 将各自与 op_host 中的 plan.cpp 一起编译，加入同一目录的头文件搜索路径，保持断言开启。

## Packed 多段

保持断言开启。每个 PE 独立进程，设置前述环境和 LOCAL_WORLD_SIZE，Rank 与 PE 按相邻对换。
每批使用独立工作目录。比较两个构建时使用同一批测试脚本，分别指定对应的库与 Python 代码。
单机显式接力使用 relay，跨节点可指定 db、mr 或使用 auto。分层在条件不足时回到 DB。

| 命令 | 覆盖 |
|---|---|
| python test_packed_paths.py exact | 63、64、65，单卡超限、混排、六类输出 |
| python test_packed_paths.py long | 长链和私有段共存、分片折返与折返处结束、GVA、非连续输入 |
| python test_packed_paths.py numeric | 自然顺序 FP64 标杆，按字段区分既有容差和诊断 |
| python test_packed_paths.py compare BASE NEW | 两个独立工作目录的输入、契约、摘要和覆盖核对 |
| python bench_packed_modes.py focus --quota 20 | 受限配额下的 63、64、65 段对照 |
| python bench_packed_modes.py broad | 长链、短私有段、仅一卡溢出、桥接、多种 Head |
| python bench_packed_modes.py broad --reverse | 反转场景与输出模式顺序，另行交换构建运行顺序 |

Host 测试将 test_packed_plan.cpp 与 plan.cpp 一起编译。使用 --require-all 检查两种分区各保存模式的四种协议覆盖。
--baseline 可核验旧版元数据。Host 枚举与设备命中分开统计。variants.py --check 核对清单，
test_variants.cpp 枚举 30 个合法组合和 1,158 个非法组合。
计时按各轮最慢 Rank 再取中位数。进程内分配增量、工作区估计、Host 构造时间和设备计时分别报告。
