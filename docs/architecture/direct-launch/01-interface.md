# KDA / GDN：现有接口的直接启动适配

四个函数继续使用原来的入参、默认值、返回槽位和别名约定。修改的是设备 kernel 的提交方式。
下述内部适配目前处于开发验证阶段；各项通过范围以 [验证记录](validation.md) 为准。

## 1. 调用与兼容契约

```bash
# 同一份 Python 代码、同一函数签名。两组对照应在独立进程执行。
FLA_NPU_KERNEL_LAUNCH=aclnn python application.py
FLA_NPU_KERNEL_LAUNCH=direct FLA_NPU_DIRECT_LIBRARY_PATH=/absolute/bundle python application.py
```

默认值为 `aclnn`。`direct` 延迟加载内部 CANN 库，使用生产 Host tiler 给出的
blockDim、TilingKey、tiling bytes 和 workspace 容量，通过 `<<<>>>` 提交原设备函数体。
缺少编译实例会明确报告 stage/arch/key/dtype；不会静默改用 ACLNN。
环境变量为进程配置，不提供线程局部或图捕获承诺。对照脚本在串行测试中切换配置。
当前 bundle 面向 issue 中的 BF16 QKV、K=V=128、chunk64 实例；Host 桥接先拒绝非 BF16
主输入和非 chunk64，避免 numeric key 误选 BF16 二进制。其余支持限制仍由生产 Host tiler
决定。四个完整签名是兼容基线，不代表 direct 已覆盖原接口的全部历史场景。

| 约定 | 具体行为 |
| --- | --- |
| 公开入口 | 原 `fla_npu.ops.ascendc.chunk_*` 及其 `npu_` 别名 |
| 后端配置 | `FLA_NPU_KERNEL_LAUNCH=aclnn/direct`，不增加四个函数的参数 |
| kernel 参数 | 沿用设备入口参数顺序，所有 optional 槽保留 |
| 输出 | 形状、dtype、None 槽、q/k 透传和初态返回遵守既有约定 |
| stream | 使用当前设备的 current stream，调用后由调用方决定何时同步 |
| 生命周期 | 原始地址所属 Tensor 和 tiling/workspace 向 stream 登记，防止异步期间回收 |
| 原 ACLNN | 保留作兼容默认路径和同输入泛化对照基准 |
| 支持范围 | 不把 issue 中要求的目标范围当作当前实现已通过的范围 |

### 1.2 四个完整 Python 签名

下列签名来自固定基线 `da487f99bcdcc73a65ffb61773eb45d41d2a91c2` 的 `_stable.py`；本次不在四个函数上增加 `backend` 参数。

**#675：KDA 正向。**

```python
def chunk_kda_fwd(
    q, k, v, g, beta, scale, chunk_size=64, *,
    layout="BSND", initial_state=None,
    output_final_state=False, cu_seqlens=None, chunk_indices=None,
    safe_gate=False, lower_bound=None, use_gate_in_kernel=False,
    A_log=None, dt_bias=None, disable_recompute=False,
    return_intermediate_states=False, state_v_first=False,
    epsilon=1e-6, use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    use_exp2=True, q_hat_out=None, k_hat_out=None,
    q_rstd_out=None, k_rstd_out=None, beta_eff_out=None,
): ...
```

固定返回 12 槽：

```text
(attn_out, final_state, gk, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state)
```

**#676：KDA 反向。**

```python
def chunk_kda_bwd(
    q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
    scale, *, raw_g=None, A_log=None, dt_bias=None,
    initial_state=None, dht=None, cu_seqlens=None, chunk_indices=None,
    chunk_size=64, safe_gate=True, lower_bound=-5.0,
    use_gate_in_kernel=True, disable_recompute=True, use_exp2=True,
    state_v_first=False, implementation="auto",
    q_rstd=None, k_rstd=None, layout="BNSD",
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    beta_eff=None,
): ...
```

固定返回 8 槽：

```text
(dq, dk, dv, db, dg, dh0, dA, dbias)
```

**#677：GDN 正向。**

```python
def chunk_gated_delta_rule_fwd(
    q, k, v, g, beta, *, initial_state=None,
    output_final_state=False, chunk_size=64,
    cu_seqlens=None, chunk_indices=None, scale=None, use_exp2=False,
    use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    disable_recompute=True, return_intermediate_states=False,
    state_v_first=False, a_log=None, dt_bias=None, layout="BNSD",
): ...
```

固定返回 10 槽：

```text
(o, final_state, g_cumsum, A, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd)
```

**#678：GDN 反向。**

```python
def chunk_gated_delta_rule_bwd(
    q, k, v, g, beta, A, d_o, scale, *,
    chunk_size=64, cu_seqlens=None, chunk_indices=None,
    initial_state=None, dht=None, q_rstd=None, k_rstd=None,
    beta_raw=None, use_exp2=False, use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False, return_intermediate_states=False,
    state_v_first=False, a_log=None, dt_bias=None, layout="BNSD",
): ...
```

固定返回 8 槽：

```text
(dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias)
```

带 `npu_` 前缀的现有别名与无前缀入口应使用相同参数整理和后端选择。GDN 反向最后两个返回槽保留为 `None`。


## 2. 内部 C 边界

`FlaDirectTile` 接收描述符、顺序属性和调用方的 Host tiling buffer，调用原生产 tiler，
返回 blockDim、arch、key、workspace 和实际序列化长度。声明见
[tiling_api.h](../../../fla/ops/ascendc/common/direct_launch/tiling_api.h)。
描述符中的 Host 常量仅用于 Host INT64 序列元数据；计算输入仍为设备 Tensor。

`FlaDirectLaunchStage(const FlaDirectStage*)` 接收原顺序的设备地址数组、workspace、
tiling、stream、blockDim 和 key。声明见
[stage_api.h](../../../fla/ops/ascendc/common/direct_launch/stage_api.h)。
launcher 不分配、不复制、不同步；0 表示启动表达式返回，1 为 envelope 错误，2 为 key 不匹配。
设备执行是否成功须由 stream/event 完成状态确认，不能把 launcher 返回 0 当成数值通过。

两层均为内部 CANN-only ABI，不依赖 ATen、torch_npu C++ ABI 或 CPython。
当前 Python 适配仍复用已安装 Stable wheel 的运行时初始化与原公开参数整理。
本次不把 plan SDK、新模型 API 或有界分窗作为启动方式迁移的前置条件。

## 3. 泛化精度的对照规则

以同一公开函数的原 ACLNN 调用作基准，冻结同一份输入并分别克隆给两个后端。
反向共用一次 ACLNN 前向生成的相同中间缓存。逐项比较全部输出、输入更新及别名，
同时报告形状、dtype、非有限值、最大绝对/相对误差和 relative L2。
默认要求有限且逐位一致；确需非零容差时必须显式指定并说明依据。
ACLNN 不支持或执行失败的 case 单列，不能作为 direct 精度通过证据。
原 ATK/CPU 测试独立保留，JSON、输入值域、标杆和阈值不因本对照而改动。
