# OpNameFused ATK 工程（示例）

本目录展示组合算子的测试文档写法，尚未提供测试插件、固化 JSON 或设备验收结果。
输入与限制见 [算子 README](../../../fla/ops/ascendc/ops_classify/op_name_fused/README.md)。

## 文件职责与覆盖

| 文件 | 职责 / 应覆盖内容 |
| --- | --- |
| op_name_fused.yaml / gen_op_name_fused.py | 真实参数空间与合法输入修正，沿用子算子的输入合同 |
| executor_op_name_fused.py | 调用公开入口；CPU 标杆按相同顺序组合子算子并保留 cast 边界 |
| atk_op_name_fused.json | none/save/save_tail、dense/varlen、尾块、布局，以及组合与分离调用对比 |
| atk_op_name_fused_perf.json | 用户模型 case；比较组合入口与分离调用的耗时 |
| atk_op_name_fused_mss.json | 三档输出及子算子衔接处的生命周期、越界与确定性 |

组合层没有独立 TilingKey 表；子 kernel 的 key 覆盖仍由各自 ATK 工程维护。
本目录登记“组合逻辑分支 → 精度 case id”“模型 case → 性能 case id”与
“组合模式/边界 → MSS case id”，实际 id 在固化用例后填写。
负向场景覆盖 state/x_norm 不配对、仅请求 tail、超出支持范围及依赖缺失，并核对错误归属。

## 执行与结果

补齐实现和三类用例后，从仓库根目录运行，按目标平台替换 `-soc`：

```bash
bash tests/atk/run_test_cpu.sh -op=op_name_fused -soc=ascend950 -scope=all
```

验收记录包含日期、代码版本、SoC、用例文件/case id、精度规则、性能结果、
内存与确定性结论、未覆盖项。未执行项目明确标注“未执行”，不以子算子通过代替组合入口验收。
