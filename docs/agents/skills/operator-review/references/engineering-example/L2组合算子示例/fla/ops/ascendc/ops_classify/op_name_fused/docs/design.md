# OpNameFused 组合设计

> 方案设计规则版本：复制到真实工程时填写实际采用的版本。
> 接口与支持范围见 [API](api.md) 和 [README](../README.md)。

## 1. 组合边界

本算子只有 L2，不新增 def、kernel 或 TilingKey。沿用主算子后接尾部归一化的流程：

```text
CheckParams → 创建 executor → L0 OpName → [L0 OpNameTail] → 返回 workspace/executor
```

只有 save_tail 档调用 OpNameTail，none/save 档只运行主算子。
子算子的计算、分核、片上资源与同步由各自设计维护；本层只说明衔接关系。

## 2. 中间结果与生命周期

| 对象 | 生产者 → 消费者 | 生命周期 / 约束 |
| --- | --- | --- |
| 主算子结果 | OpName → 公开 y；save_tail 档还供 OpNameTail 读取 | 在 tail 末次读取前不能复用 |
| state / x_norm | OpName → 调用方 | 仅 save/save_tail 导出；关闭的输出不作 scratch |
| tail | OpNameTail → 调用方 | 仅 save_tail 导出，shape/dtype 由子算子合同确定 |
| 内部张量与 workspace | 两个 L0 共用 executor | workspace 由调用方持有至 stream 完成 |

tail 消费主算子已经约定的输出布局与 dtype；组合前后不能改变 cast/舍入边界。
如确需布局转换，明确记录转换位置、拷贝量和临时张量生命周期，避免两层重复连续化。
同一 executor 内按生产消费依赖登记，不以 host 同步替代任务依赖。

## 3. 平台与依赖

A2/A3/A5 的计算差异留在子算子内部，本层按公共接口组合。
构建与安装均按 `<算子>_depends` 展开依赖闭包，验证只列本组合算子的过滤构建可以运行。
端到端测试需比较组合调用与分离调用，并检查三档输出、非法组合和缺依赖错误。
