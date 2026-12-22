# CP planner host regression

This source and the planner header are present in the same checkout; no second PR checkout is required.

From the repository root:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host \
  tests/atk/chunk_fwd_h/host/cp_planner_test.cpp -o /tmp/cp_planner_test
/tmp/cp_planner_test
```

The test covers routing boundaries, 768 shape/platform plans, segment/head ownership, workspace bounds, and the BF16 S=1 restriction. An explicit multi-segment BF16 override must throw instead of silently losing per-chunk rounding.

Seven negative cases additionally check invalid sequence/head/platform values, an invalid forced segment count, the BF16 multi-segment restriction, and checked arithmetic overflow, including the diagnostic text.

Device regression additionally uses all-zero K/W/U and BF16 initial state=1 with gate=-1/512 and exp2. Every sequential update rounds back to 1, so every h snapshot and final_state must remain exactly 1. Cover g/gk and KV/VK; the exp equivalent uses gate=-ln(2)/512. This complements the frozen random accuracy cases without modifying their thresholds or input ranges.

With the built wheel and its matching OPP installed, run from the repository root:

```bash
ASCEND_RT_VISIBLE_DEVICES=5 python tests/atk/chunk_fwd_h/regression_bf16_rounding.py \
  --device 0 --out /tmp/chunk_fwd_h_bf16_rounding.json
```
