#!/usr/bin/env python3
"""Comprehensive NPU verification suite for FlashGdnGrad (chunk_size=32, ReWY).

Tests:
  1. Accuracy vs independent CPU ReWY golden across layouts (TND/BSND/BNSD),
     GVA (1,2,3,8), K/V multiples of 16 <= 128 (incl. K!=V), tail chunks,
     empty varlen seqs, all switches (L2norm, gate+A_log+dt_bias, beta_sigmoid,
     allow_neg_eigval), initial_state/dht, external Akk/Aqk, disable_recompute=True,
     and long-sequence 2-level checkpointing (T=2560 > 64*32).
  2. Non-contiguous q/k/v views (fused-QKV slice AND non-contiguous last axis stride[-1]==2).
  3. Bitwise determinism across repeated executions.
  4. Negative/errmsg checks (Host rejects unsupported combinations; Python does not intercept).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash_gdn_grad_cpu import _forward_cache_chunk32, flash_gdn_grad_rewy_cpu

from fla_npu.ops.ascendc import flash_gdn_grad


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().cpu().float()
    r = ref.detach().cpu().float()
    diff = (g - r).norm().item()
    denom = r.norm().item()
    if denom < 1e-6:
        return (g - r).abs().max().item()
    return diff / denom


def _check_case(
    name: str,
    device: torch.device,
    *,
    layout: str,
    B: int,
    HK: int,
    HV: int,
    T: int,
    K: int,
    V: int,
    cu: list[int] | None = None,
    use_cu_npu: bool = False,
    g_dtype=torch.float32,
    beta_dtype=torch.float32,
    l2: bool = True,
    gate: bool = True,
    bsig: bool = True,
    neg: bool = False,
    with_h0: bool = True,
    with_dht: bool = True,
    with_bias: bool = True,
    dis_rec: bool = False,
    pass_akk: bool = False,
    pass_aqk: bool = False,
    noncontig_mode: str = "none",
    k_unit_norm: bool = False,
    seed: int = 20261223,
):
    torch.manual_seed(seed)
    n_seq = len(cu) - 1 if cu is not None else B
    if layout == "TND":
        q_c = (torch.randn(T, HK, K) * 0.25).to(torch.bfloat16)
        k_c = (torch.randn(T, HK, K) * 0.25).to(torch.bfloat16)
        v_c = (torch.randn(T, HV, V) * 0.15).to(torch.bfloat16)
        do_c = (torch.randn(T, HV, V) * 0.25).to(torch.bfloat16)
        g_c = ((torch.randn(T, HV) * 0.3) if gate else -(torch.rand(T, HV) * 0.03 + 0.002)).to(g_dtype)
        b_c = ((torch.randn(T, HV) * 0.5) if bsig else (torch.rand(T, HV) * 0.6 + 0.1)).to(beta_dtype)
    elif layout == "BSND":
        q_c = (torch.randn(B, T, HK, K) * 0.25).to(torch.bfloat16)
        k_c = (torch.randn(B, T, HK, K) * 0.25).to(torch.bfloat16)
        v_c = (torch.randn(B, T, HV, V) * 0.15).to(torch.bfloat16)
        do_c = (torch.randn(B, T, HV, V) * 0.25).to(torch.bfloat16)
        g_c = ((torch.randn(B, T, HV) * 0.3) if gate else -(torch.rand(B, T, HV) * 0.03 + 0.002)).to(g_dtype)
        b_c = ((torch.randn(B, T, HV) * 0.5) if bsig else (torch.rand(B, T, HV) * 0.6 + 0.1)).to(beta_dtype)
    else:
        q_c = (torch.randn(B, HK, T, K) * 0.25).to(torch.bfloat16)
        k_c = (torch.randn(B, HK, T, K) * 0.25).to(torch.bfloat16)
        v_c = (torch.randn(B, HV, T, V) * 0.15).to(torch.bfloat16)
        do_c = (torch.randn(B, HV, T, V) * 0.25).to(torch.bfloat16)
        g_c = ((torch.randn(B, HV, T) * 0.3) if gate else -(torch.rand(B, HV, T) * 0.03 + 0.002)).to(g_dtype)
        b_c = ((torch.randn(B, HV, T) * 0.5) if bsig else (torch.rand(B, HV, T) * 0.6 + 0.1)).to(beta_dtype)
    if k_unit_norm:
        q_c = torch.nn.functional.normalize(q_c.float(), dim=-1).to(torch.bfloat16)
        k_c = torch.nn.functional.normalize(k_c.float(), dim=-1).to(torch.bfloat16)

    h0_c = (torch.randn(n_seq, HV, K, V) * 0.1).to(torch.float32) if with_h0 else None
    dht_c = (torch.randn(n_seq, HV, K, V) * 0.1).to(torch.float32) if with_dht else None
    a_c = (torch.randn(HV) * 0.2 - 2.0).to(torch.float32) if gate else None
    bias_c = (torch.randn(HV) * 0.2).to(torch.float32) if (gate and with_bias) else None

    cache_cpu = {}
    if dis_rec or pass_akk or pass_aqk:
        full_cache = _forward_cache_chunk32(
            q_c, k_c, v_c, g_c, b_c,
            initial_state=h0_c, A_log=a_c, dt_bias=bias_c,
            cu_seqlens_cpu=cu,
            use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
            use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg,
            layout=layout, compute_dtype=torch.float64, cast_cache=True,
        )
        if dis_rec:
            cache_cpu = dict(full_cache)
            if not pass_akk:
                cache_cpu["Akk"] = None
            if not pass_aqk:
                cache_cpu["Aqk"] = None
        else:
            if pass_akk:
                cache_cpu["Akk"] = full_cache["Akk"]
            if pass_aqk:
                cache_cpu["Aqk"] = full_cache["Aqk"]

    ref = flash_gdn_grad_rewy_cpu(
        q_c, k_c, v_c, g_c, b_c, do_c, dht_c,
        initial_state=h0_c, A_log=a_c, dt_bias=bias_c,
        cu_seqlens_cpu=cu,
        use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
        use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg,
        disable_recompute=dis_rec, layout=layout,
        compute_dtype=torch.float64, cast_outputs=False,
        **cache_cpu,
    )

    q_d = q_c.to(device)
    k_d = k_c.to(device)
    v_d = v_c.to(device)
    if noncontig_mode == "fused_qkv":
        # Non-contiguous head/token stride with stride[-1] == 1 and non-zero view offset
        pad_q = torch.cat([torch.zeros_like(q_d), q_d, torch.zeros_like(q_d)], dim=-1)
        pad_k = torch.cat([torch.zeros_like(k_d), k_d, torch.zeros_like(k_d)], dim=-1)
        pad_v = torch.cat([torch.zeros_like(v_d), v_d, torch.zeros_like(v_d)], dim=-1)
        q_d = pad_q[..., K : 2 * K]
        k_d = pad_k[..., K : 2 * K]
        v_d = pad_v[..., V : 2 * V]
        assert not q_d.is_contiguous() and q_d.stride(-1) == 1
    elif noncontig_mode == "last_dim":
        # Truly non-contiguous last axis: stride[-1] == 2 and non-zero view offset
        q_d = torch.stack([torch.zeros_like(q_d), q_d], dim=-1)[..., 1]
        k_d = torch.stack([torch.zeros_like(k_d), k_d], dim=-1)[..., 1]
        v_d = torch.stack([torch.zeros_like(v_d), v_d], dim=-1)[..., 1]
        assert q_d.stride(-1) == 2

    g_d = g_c.to(device)
    b_d = b_c.to(device)
    do_d = do_c.to(device)
    h0_d = None if h0_c is None else h0_c.to(device)
    dht_d = None if dht_c is None else dht_c.to(device)
    a_d = None if a_c is None else a_c.to(device)
    bias_d = None if bias_c is None else bias_c.to(device)
    cache_npu = {k: (None if val is None else val.to(device)) for k, val in cache_cpu.items()}
    cu_npu = torch.tensor(cu, dtype=torch.int64, device=device) if (cu is not None and use_cu_npu) else None
    cu_cpu = cu if (cu is not None and not use_cu_npu) else None

    got = flash_gdn_grad(
        q_d, k_d, v_d, g_d, b_d, do_d, dht_d,
        initial_state=h0_d, A_log=a_d, dt_bias=bias_d,
        cu_seqlens=cu_npu, cu_seqlens_cpu=cu_cpu,
        use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
        use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg,
        disable_recompute=dis_rec, layout=layout,
        **cache_npu,
    )
    torch.npu.synchronize()

    out_names = ("dq", "dk", "dv", "dh0", "dg", "dbeta", "dA_log", "dBias")
    errs = {}
    for oname, r_t, g_t in zip(out_names, ref, got):
        if r_t is None:
            assert g_t is None, f"{name}: {oname} expected None, got Tensor"
            continue
        assert g_t is not None, f"{name}: {oname} expected Tensor, got None"
        assert torch.isfinite(g_t).all().item(), f"{name}: {oname} has NaN/Inf!"
        rel = _rel_l2(g_t, r_t)
        errs[oname] = rel
        tol = 0.03 if oname in ("dg", "dbeta", "dA_log", "dBias") else 0.015
        assert rel <= tol, f"{name}: {oname} rel_l2={rel:.5f} > tol={tol}"
    err_str = ", ".join(f"{k}={v:.4f}" for k, v in errs.items())
    print(f"[PASS] {name:36s} {err_str}", flush=True)
    return got


def _check_determinism(device: torch.device):
    torch.manual_seed(999)
    T, HK, HV, K, V = 128, 4, 16, 128, 128
    cu = [0, 64, 128]
    q = (torch.randn(T, HK, K) * 0.2).to(torch.bfloat16).to(device)
    k = (torch.randn(T, HK, K) * 0.2).to(torch.bfloat16).to(device)
    v = (torch.randn(T, HV, V) * 0.1).to(torch.bfloat16).to(device)
    g = (torch.randn(T, HV) * 0.2).to(torch.float32).to(device)
    b = (torch.randn(T, HV) * 0.3).to(torch.float32).to(device)
    do = (torch.randn(T, HV, V) * 0.2).to(torch.bfloat16).to(device)
    h0 = (torch.randn(2, HV, K, V) * 0.1).to(torch.float32).to(device)
    dht = (torch.randn(2, HV, K, V) * 0.1).to(torch.float32).to(device)
    a = (torch.randn(HV) * 0.2 - 2.0).to(torch.float32).to(device)
    bias = (torch.randn(HV) * 0.2).to(torch.float32).to(device)

    out1 = flash_gdn_grad(q, k, v, g, b, do, dht, initial_state=h0, A_log=a, dt_bias=bias, cu_seqlens_cpu=cu, layout="TND")
    out2 = flash_gdn_grad(q, k, v, g, b, do, dht, initial_state=h0, A_log=a, dt_bias=bias, cu_seqlens_cpu=cu, layout="TND")
    torch.npu.synchronize()
    for i, (t1, t2) in enumerate(zip(out1, out2)):
        assert torch.equal(t1, t2), f"Determinism failed on output {i}"
    print("[PASS] bitwise_determinism (GVA=4, TND, all switches ON)", flush=True)

    # BT=64 dirty-workspace bit-exact determinism (5 runs with 128 MiB HBM junk fill between calls)
    for cname, layout, B, T, HK, HV, cu_c in [
        ("bt64_cacheA_t5184_g2", "BSND", 1, 5184, 1, 2, None),
        ("bt64_cacheA_t5213_g2", "BSND", 1, 5213, 1, 2, None),
        ("bt64_varlen_g3_tail", "TND", 1, 1050, 2, 6, [0, 193, 640, 1050]),
        ("bt64_g1_bsnd_tail", "BSND", 1, 317, 2, 2, None),
        ("bt64_varlen_g8_tail", "TND", 1, 700, 1, 8, [0, 137, 450, 700]),
    ]:
        torch.manual_seed(20261225)
        if layout == "BSND":
            q2 = torch.nn.functional.normalize(torch.randn(B, T, HK, 128), dim=-1).to(torch.bfloat16).to(device)
            k2 = torch.nn.functional.normalize(torch.randn(B, T, HK, 128), dim=-1).to(torch.bfloat16).to(device)
            v2 = (torch.randn(B, T, HV, 128) * 0.15).to(torch.bfloat16).to(device)
            do2 = (torch.randn(B, T, HV, 128) * 0.25).to(torch.bfloat16).to(device)
            g2 = -(torch.rand(B, T, HV) * 0.03 + 0.002).to(torch.float32).to(device)
            b2 = (torch.rand(B, T, HV) * 0.6 + 0.1).to(torch.float32).to(device)
        else:
            q2 = torch.nn.functional.normalize(torch.randn(T, HK, 128), dim=-1).to(torch.bfloat16).to(device)
            k2 = torch.nn.functional.normalize(torch.randn(T, HK, 128), dim=-1).to(torch.bfloat16).to(device)
            v2 = (torch.randn(T, HV, 128) * 0.15).to(torch.bfloat16).to(device)
            do2 = (torch.randn(T, HV, 128) * 0.25).to(torch.bfloat16).to(device)
            g2 = -(torch.rand(T, HV) * 0.03 + 0.002).to(torch.float32).to(device)
            b2 = (torch.rand(T, HV) * 0.6 + 0.1).to(torch.float32).to(device)
        ref_out = None
        for r in range(5):
            junk = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
            junk.fill_((r * 73 + 19) & 0xFF)
            del junk
            cur_out = flash_gdn_grad(
                q2, k2, v2, g2, b2, do2, cu_seqlens_cpu=cu_c,
                use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=False, layout=layout,
            )
            torch.npu.synchronize()
            if ref_out is None:
                ref_out = [t.clone() for t in cur_out if t is not None]
            else:
                cur_list = [t for t in cur_out if t is not None]
                for idx, (ta, tb) in enumerate(zip(ref_out, cur_list)):
                    assert torch.equal(ta, tb), f"Dirty-WS determinism failed on {cname} run {r} out {idx}"
        print(f"[PASS] dirty_ws_bitwise_determinism_5x ({cname})", flush=True)


def _check_negative_errmsg(device: torch.device):
    q = torch.randn(1, 32, 2, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, 32, 2, 128, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, 32, 4, dtype=torch.float32, device=device)
    b = torch.randn(1, 32, 4, dtype=torch.float32, device=device)
    do = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, device=device)

    neg_cases = [
        ("invalid_layout", lambda: flash_gdn_grad(q, k, v, g, b, do, use_gate_in_kernel=False, layout="NTD")),
        ("invalid_k24", lambda: flash_gdn_grad(
            torch.randn(1, 32, 2, 24, dtype=torch.bfloat16, device=device),
            torch.randn(1, 32, 2, 24, dtype=torch.bfloat16, device=device),
            v, g, b, do, use_gate_in_kernel=False, layout="BSND")),
        ("invalid_hv_not_mult", lambda: flash_gdn_grad(
            torch.randn(1, 32, 3, 128, dtype=torch.bfloat16, device=device),
            torch.randn(1, 32, 3, 128, dtype=torch.bfloat16, device=device),
            v, g, b, do, use_gate_in_kernel=False, layout="BSND")),
        ("neg_eigval_no_sig", lambda: flash_gdn_grad(
            q, k, v, g, b, do, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=True, layout="BSND")),
        ("unsupported_metadata", lambda: flash_gdn_grad(
            q, k, v, g, b, do, metadata=torch.zeros(4, dtype=torch.int64, device=device),
            use_gate_in_kernel=False, layout="BSND")),
        ("missing_a_log", lambda: flash_gdn_grad(
            q, k, v, g, b, do, use_gate_in_kernel=True, layout="BSND")),
    ]
    for cname, fn in neg_cases:
        try:
            fn()
            torch.npu.synchronize()
            raise AssertionError(f"Negative case {cname} should have raised!")
        except RuntimeError:
            print(f"[PASS] negative_{cname}", flush=True)


def main() -> int:
    device = torch.device("npu:0")
    torch.npu.set_device(device)

    _check_case("bsnd_all_off_k128_v128_g2", device, layout="BSND", B=1, HK=2, HV=4, T=64, K=128, V=128,
                l2=False, gate=False, bsig=False, with_h0=False, with_dht=False)
    _check_case("tnd_all_on_tail_g2_cu_cpu", device, layout="TND", B=1, HK=2, HV=4, T=65, K=128, V=128,
                cu=[0, 17, 65], l2=True, gate=True, bsig=True, with_h0=True, with_dht=True)
    _check_case("tnd_cu_npu_neg_eigval_g3", device, layout="TND", B=1, HK=2, HV=6, T=49, K=64, V=32,
                cu=[0, 1, 33, 49], use_cu_npu=True, l2=True, gate=True, bsig=True, neg=True, with_bias=False)
    _check_case("bnsd_bf16_g_beta_k32_v48", device, layout="BNSD", B=2, HK=2, HV=4, T=50, K=32, V=48,
                g_dtype=torch.bfloat16, beta_dtype=torch.bfloat16, l2=True, gate=True, bsig=True)
    _check_case("tnd_ext_akk_aqk_recompute", device, layout="TND", B=1, HK=2, HV=4, T=64, K=128, V=128,
                cu=[0, 32, 64], pass_akk=True, pass_aqk=True, dis_rec=False)
    _check_case("bsnd_disable_recompute_full", device, layout="BSND", B=2, HK=2, HV=4, T=65, K=64, V=128,
                dis_rec=True, pass_akk=True, pass_aqk=True)
    _check_case("tnd_disable_recompute_no_akk", device, layout="TND", B=1, HK=1, HV=2, T=40, K=16, V=16,
                cu=[0, 0, 40], dis_rec=True, pass_akk=False, pass_aqk=False, gate=False)
    _check_case("bsnd_noncontig_fused_qkv", device, layout="BSND", B=1, HK=2, HV=4, T=64, K=128, V=128,
                noncontig_mode="fused_qkv", l2=True, gate=False, bsig=True)
    _check_case("bsnd_noncontig_last_axis", device, layout="BSND", B=1, HK=2, HV=4, T=35, K=32, V=64,
                noncontig_mode="last_dim", l2=True, gate=True, bsig=True)
    _check_case("bsnd_long_2level_ckpt_t2560", device, layout="BSND", B=1, HK=1, HV=2, T=2560, K=128, V=128,
                l2=True, gate=False, bsig=False, with_h0=True, with_dht=True)
    _check_case("bt64_tnd_varlen_g3_tail", device, layout="TND", B=1, HK=2, HV=6, T=1050, K=128, V=128,
                cu=[0, 193, 640, 1050], l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_tnd_varlen_g8_tail", device, layout="TND", B=1, HK=1, HV=8, T=700, K=128, V=128,
                cu=[0, 137, 450, 700], l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_cache_a_t5184_g2", device, layout="BSND", B=1, HK=1, HV=2, T=5184, K=128, V=128,
                l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_cache_a_t5213_g2_tail", device, layout="BSND", B=1, HK=1, HV=2, T=5213, K=128, V=128,
                l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    # Expanded generalization tests across G=1,4,5,6, BNSD, BF16 g/beta, switches ON, and boundary varlen lengths
    _check_case("bt64_g1_bsnd_tail", device, layout="BSND", B=1, HK=2, HV=2, T=317, K=128, V=128,
                l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_g4_tnd_varlen_mixed", device, layout="TND", B=1, HK=2, HV=8, T=1235, K=128, V=128,
                cu=[0, 1, 18, 81, 145, 210, 722, 1235], l2=False, gate=False, bsig=False,
                with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_g5_bsnd_multi_pair", device, layout="BSND", B=1, HK=1, HV=5, T=193, K=128, V=128,
                l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_g6_tnd_varlen_tail", device, layout="TND", B=1, HK=2, HV=12, T=580, K=128, V=128,
                cu=[0, 65, 257, 580], l2=False, gate=False, bsig=False, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_bnsd_g2_switches", device, layout="BNSD", B=2, HK=2, HV=4, T=195, K=128, V=128,
                l2=False, gate=True, bsig=True, with_h0=True, with_dht=True, k_unit_norm=True)
    _check_case("bt64_bf16_g_beta_g3", device, layout="TND", B=1, HK=2, HV=6, T=256, K=128, V=128,
                cu=[0, 97, 256], g_dtype=torch.bfloat16, beta_dtype=torch.bfloat16,
                l2=False, gate=True, bsig=True, with_h0=True, with_dht=True, k_unit_norm=True)

    _check_determinism(device)
    _check_negative_errmsg(device)
    print("\nALL FLASH_GDN_GRAD VERIFICATION TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
