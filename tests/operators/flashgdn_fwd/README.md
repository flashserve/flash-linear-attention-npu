# FlashGdnFwd 测试说明

本目录放置 FlashGdnFwd 的 Python Stable 桥接回归。测试覆盖默认 scale、layout view 适配、offset/stride 保留、非法 metadata 传递和后端结构化错误路径。

## 当前覆盖

- CPU mock：Python 参数组装与错误透传。
- C++ shape helper：dense/packed 输出 shape 和非法 `cu_seqlens` 的本地测试，依赖 g++ 时执行。

## 设备验收矩阵

正式 ATK 验收需要补充 `ascend910b` 和 `ascend910_93` 的真实设备任务，至少覆盖 dense BSND、dense BNSD、packed TND、packed NTD、初始状态、尾块、workspace、精度和确定性。设备结果应与本目录测试及 `fla/ops/ascendc/gdn/flashgdn_fwd/docs/validation.md` 的版本号一致。
