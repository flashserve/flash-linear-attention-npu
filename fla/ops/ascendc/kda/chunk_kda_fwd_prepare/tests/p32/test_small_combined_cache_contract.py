"""Compare public V2 saved caches with the standalone Prepare contract."""

import argparse
import json

import torch
import torch_npu
from fla_npu.ops.ascendc import npu_chunk_kda_fwd, npu_chunk_kda_fwd_prepare
from fla.utils import assert_close


PAIRS = ((60, 60), (64, 64), (100, 100), (128, 128), (64, 32))
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
PREPARE_NAMES = ("gk", "Aqk", "Akk", "w", "u", "qg", "kg", "qg_scaled",
                 "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff")
COMBINED_INDICES = {"gk": 2, "Aqk": 3, "Akk": 4, "w": 5,
                    "u": 6, "qg": 7, "kg": 8}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--mode", choices=("save", "recompute"), required=True)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    torch.manual_seed(20261201)
    key_dim, value_dim = PAIRS[args.pair]
    lengths = [1, 63, 65, 129]
    cu = [0, 1, 64, 129, 258]
    q = torch.randn((258, 3, key_dim), dtype=DTYPES[args.dtype]).npu()
    k = torch.randn_like(q)
    v = torch.randn((258, 3, value_dim), dtype=DTYPES[args.dtype]).npu()
    gate = torch.full(q.shape, -0.02, dtype=torch.float32).npu()
    beta = torch.full((258, 3), 0.25, dtype=torch.float32).npu()
    state = torch.randn((len(lengths), 3, key_dim, value_dim),
                        dtype=torch.float32).npu() * 0.05
    scale = key_dim ** -0.5

    combined = npu_chunk_kda_fwd(
        q, k, v, gate, beta, scale, chunk_size=64, layout="TND",
        initial_state=state, output_final_state=True, cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
        use_exp2=False, disable_recompute=args.mode == "save")
    prepare = dict(zip(PREPARE_NAMES, npu_chunk_kda_fwd_prepare(
        q, k, v, gate, beta, scale, chunk_size=64, layout="TND",
        cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False, use_exp2=False,
        backward_mode=args.mode)))
    torch.npu.synchronize()

    expected_present = {"gk", "Aqk", "Akk"}
    if args.mode == "save":
        expected_present.update(("w", "u", "qg", "kg"))
    checked = {}
    for name, index in COMBINED_INDICES.items():
        got = combined[index]
        if name not in expected_present:
            assert got is None, f"{name} should be absent in recompute mode"
            continue
        assert got is not None, f"{name} missing from combined output"
        want = prepare[name]
        assert got.shape == want.shape, (name, got.shape, want.shape)
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert_close(name, want, got, 0.005)
        checked[name] = float((want.float() - got.float()).abs().max())
    print(json.dumps({"passed": True, "pair": [key_dim, value_dim],
                      "dtype": args.dtype, "mode": args.mode,
                      "cache_max_abs": checked}), flush=True)


if __name__ == "__main__":
    main()
