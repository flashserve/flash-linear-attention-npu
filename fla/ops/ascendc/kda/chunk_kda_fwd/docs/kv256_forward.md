# KV256 C64 前向抽取

本次仅扩展现有整体 `npu_chunk_kda_fwd` / `aclnnChunkKdaFwdV2`：
A2/A3（DAV_2201）、K=V=256、C64、HK=HV。公开参数、默认值、返回槽位和
算子注册名不变。其余 KV / C32 / 平台保持基线 736399937 的路由和实现。
独立 Prepare/FwdH/Finalize 公共入口不在本次扩展范围。

## 调用与数据

```python
out = npu_chunk_kda_fwd(q, k, v, g, beta, scale=256**-0.5,
    layout="BSND", initial_state=h0, output_final_state=True,
    use_qk_l2norm_in_kernel=True, disable_recompute=False)
```

Q/K/V 使用同一种 BF16、FP16 或 FP32，整体 `o` 保持该 dtype，不先降精度。
`h0/ht` 及 gk/rstd/beta_eff 保持 FP32；本 KV256 链的矩阵缓存为 FP32。
Python 对 BF16/FP16 的 g/beta 做值保持的 FP32 上转换，Q/K/V 不转换；直接
ACLNN V2 调用需要 FP32 g/beta。支持原 BSND/BNSD/TND/NTD、dense、混空 packed、
尾块、K/V-first 状态及原 norm/beta/gate/exp2 开关。packed 元数据必须从 0
开始、以 T 结束、非递减，chunk_indices 必须是 canonical sequence-major；
T=0 仅允许 packed，此时不启动三段计算，ht 原样复制 h0 或补零。
`disable_recompute` 两模式保留原返回集合；末槽仍是调用方 h0 对象，输入不修改。

## 内部链及资源

复用现有三段注册：Prepare SL2 → FwdH256 → P32 Finalize；不新增公开接口、
schema 签名或 kernel 注册。Prepare 内部 selector 和 Finalize dtype attrs 仅供
整体组合。CANN InferDataTypeContext 无 shape 输入，必须用默认 false 的
`kv256_path` 内部 selector 区分 BF16/K128 与 BF16/K256 的缓存 dtype；L0
OP_ATTR 与 Host 枚举索引一一对应，不增加公开调用参数。FwdH 精确限定 FP32 cache、gk-only、K-first、equal-head、C64/KV256。
没有 general AIV fallback、fwdh_gen、Small/BF128 或 shared-Cube skipB。

Prepare 每 AIC 工作组使用两个 head lane × 两代 record，record 大小由
`RecordFor(min(T,64))` 决定（536–2456 KiB），组数不超过 AIC 数；FwdH 每使用
AIC 98304B，Finalize 每使用 AIC 两个 16KiB 结果槽，另加各自 CANN workspace
前缀。FwdH/Finalize 的内部 offset 相对于用户 workspace，不能再次加系统前缀。
V-first 在整体组合中转为 K-first 后回写，公开状态布局不变。

## 验证入口与状态

```bash
python tests/atk/chunk_kda_fwd/check_kv256_overall.py /path/to/split-results
python -m unittest discover -s tests -p test_stable_only_runtime.py
```

整体回归复用冻结 public matrix 的 CPU oracle 和原 ratio=0.005 / atol=1e-6，
只筛选 KV256：三 dtype × 两真实缓存模式 × dense/混空 packed，共 12 例，T=65
覆盖尾块；检查 o/ht、返回集合、alias、输入不变及空段 ht 位模式。需要原 FLA
CPU reference 依赖与新 split 构建的 OPP/wheel，必须另记 source/build/provider
身份；旧 aa29058 的整体结果与 32 配置成本仅为原源证据，不能改标为 split 通过。

2026-12-11：本地 Python 签名、非目标完整函数体及 GDN AST 兼容检查通过；
Stable-only 22 项执行成功（14 pass / 8 因本机缺 torch 跳过）。本次 split 的
CANN 9.2 真 encoder 的三段旧 key 编码与新 false 分支逐项相同；
独立 CPU 编译运行核过 FwdH256 门禁和 Prepare workspace 公式。上述均非 NPU
执行。本次 split 的 fresh 构建及设备整体回归仍 pending，不据源码抽取宣称设备验证完成。
