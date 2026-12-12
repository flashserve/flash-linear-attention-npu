# Prepare 数值精度合同

CPU 标杆通过独立 PyTorch CPU 公式计算，不读取设备结果或设备中间数据。
ATK 的两个 CPU 角色必须区分：普通 CPU 节点计算 FP32 浮点基线；
is_benchmark_task=true 计算 FP64 数学真值。下表描述浮点基线，数学真值使用 FP64
表达 vector 公式，但同样执行合同规定的内部 BF16 舍入和 Cube FP32 边界。
不能将两个角色无条件强制为同一计算路径。
使用 mixed_tolerance_bm 时，CPU 节点只承担数学真值角色；该路径不切换为 FP32 浮点基线。

| 阶段 | CPU 数值口径 |
|---|---|
| Q/K 归一化 | FP32 平方、求和、sqrt、倒数及缩放，随后 BF16 舍入 |
| Gate/Beta 变换 | FP32 输入，sigmoid 显式为 1/(1+exp(-x))；Beta_eff 为 FP32 |
| Gate 前缀和 | 对 FP32 gate step 用 FP64 独立求和，完成域转换后舍入为 FP32 Gk |
| 指数因子 | 从 Gk 计算 FP32 差值；log2 域先 clamp，再乘 FP32 ln(2) 后执行 exp；保留既有 clamp 边界 |
| Qplus/Kplus/Kminus | FP32 vector 结果在进入 Cube 前舍入为 BF16 |
| Score Cube | BF16 操作数，FP32 累加；scale/Beta 加权后按 FP32 边界舍入 |
| 三角块求逆 | FP64 独立求解；C4/C5 的 FP32 操作数和 FP32 累加边界显式表达 |
| C7 | BF16 Akk、K_beta_g、V_beta 操作数，FP32 累加，再舍入为 BF16 W/U |
| 输出 | 固定 13 槽可选性，按每个槽位的公开 dtype 返回 |

数学真值任务保留 FP32 输出以交给 ATK 的高精度比较路径；普通 CPU 节点按每个公开
槽位的 dtype 返回。最终输出 dtype 的适配不能抹掉 ATK 对真值与浮点基线的角色区分。

K_positive 必须先 BF16 舍入，再与 Beta 相乘形成 BF16 K_beta_g；Qg_scaled 必须消费
已 BF16 舍入的 Qg。GVA 的数学映射始终为 hk=floor(hv/G)。

A5 的 gate 前缀和在自然对数域使用补偿累加，log2 域转换保留系数和乘法残差。
这是逼近高精度前缀和的设备实现，不要求 CPU 标杆模拟该补偿算法。
A5 的归一化倒数另用乘加残差做一次 Newton 修正，避免 sqrt/除法近似误差在 K_hat 的
BF16 舍入边界被放大。超出修正的正常浮点范围时，保留原 intrinsic 结果。

精度阈值和用例值域未随本次数值口径同步而放宽。测试资产中的 none 模式在 ATK
导出时压缩为 Gk/Aqk/W/U/Kg/Qg_scaled 六个文件，不能把文件编号误当成原始槽位编号。
