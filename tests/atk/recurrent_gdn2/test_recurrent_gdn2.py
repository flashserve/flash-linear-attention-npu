"""Accuracy and contract test suite for `recurrent_gdn2` (run on Ascend 950)."""

import os
import sys
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..",
                                                "torch_custom", "fla_npu")))
from fla_npu.ops.ascendc import npu_recurrent_gdn2 as recurrent_gdn2


def ref_recurrent_gdn2(
    q, k, v, g, b, w,
    initial_state=None, *,
    cu_seqlens=None, ssm_state_indices=None,
    A_log=None, dt_bias=None, num_accepted_tokens=None,
    scale=None, output_final_state=False, inplace_final_state=False,
    use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
    use_bw_sigmoid_in_kernel=False, allow_neg_eigval=False,
    lower_bound=None, state_v_first=False,
):
    squeezed = False
    if q.ndim == 4 and cu_seqlens is not None:
        squeezed = True
        q, k, v, g, b, w = [x.squeeze(0) for x in (q, k, v, g, b, w)]

    is_varlen = (q.ndim == 3)
    if is_varlen:
        T_total, HK, K = q.shape
        HV, V = v.shape[1], v.shape[2]
        N = cu_seqlens.numel() - 1
        out = torch.zeros((T_total, HV, V), dtype=torch.float32, device=q.device)
    else:
        N, T, HK, K = q.shape
        HV, V = v.shape[2], v.shape[3]
        out = torch.zeros((N, T, HV, V), dtype=torch.float32, device=q.device)

    G = HV // HK
    sc = (K ** -0.5) if scale is None else float(scale)
    store_final = output_final_state or inplace_final_state

    if initial_state is not None:
        state_dtype = initial_state.dtype
        fs_shape = initial_state.shape
        if inplace_final_state:
            final_state = initial_state.clone()
        elif output_final_state:
            final_state = torch.empty(fs_shape, dtype=state_dtype, device=q.device)
        else:
            final_state = None
    else:
        state_dtype = torch.float32
        if output_final_state:
            n_st = int(ssm_state_indices.max().item()) + 1 if ssm_state_indices is not None else N
            fs_shape = (n_st, HV, V, K) if state_v_first else (n_st, HV, K, V)
            final_state = torch.empty(fs_shape, dtype=state_dtype, device=q.device)
        else:
            final_state = None

    for n in range(N):
        if is_varlen:
            bos = int(cu_seqlens[n].item())
            eos = int(cu_seqlens[n + 1].item())
        else:
            bos, eos = 0, T
        t_len = eos - bos
        if t_len == 0:
            continue

        i_t_init = 0
        if ssm_state_indices is not None and num_accepted_tokens is not None:
            i_t_init = int(num_accepted_tokens[n].item()) - 1
        if ssm_state_indices is not None:
            slot_in = int(ssm_state_indices[n].item()) if ssm_state_indices.ndim == 1 else int(ssm_state_indices[n, i_t_init].item())
        else:
            slot_in = n

        if initial_state is not None:
            S = initial_state[slot_in].float().clone()
            if state_v_first:
                S = S.transpose(-1, -2).contiguous()  # [HV, K, V]
        else:
            S = torch.zeros((HV, K, V), dtype=torch.float32, device=q.device)

        for s in range(t_len):
            t = bos + s
            qt = (q[t] if is_varlen else q[n, t]).float().repeat_interleave(G, dim=0)
            kt = (k[t] if is_varlen else k[n, t]).float().repeat_interleave(G, dim=0)
            vt = (v[t] if is_varlen else v[n, t]).float()
            gt = (g[t] if is_varlen else g[n, t]).float()
            bt = (b[t] if is_varlen else b[n, t]).float()
            wt = (w[t] if is_varlen else w[n, t]).float()

            if use_qk_l2norm_in_kernel:
                qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
                kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            qt = qt * sc

            if use_gate_in_kernel:
                xt = gt + (dt_bias.float() if dt_bias is not None else 0.0)
                a = torch.exp(A_log.float()).unsqueeze(-1) if A_log is not None else 1.0
                if lower_bound is not None:
                    gt = float(lower_bound) * torch.sigmoid(a * xt)
                else:
                    gt = -a * F.softplus(xt)
            alpha = torch.exp(gt)  # [HV, K]

            if use_bw_sigmoid_in_kernel:
                bt = torch.sigmoid(bt) * (2.0 if allow_neg_eigval else 1.0)
                wt = torch.sigmoid(wt)

            S = S * alpha.unsqueeze(-1)  # [HV, K, V]
            et = bt * kt                 # [HV, K]
            zt = wt * vt                 # [HV, V]
            rt = torch.einsum("hkv,hk->hv", S, et)
            dv = zt - rt
            S = S + torch.einsum("hk,hv->hkv", kt, dv)
            ot = torch.einsum("hkv,hk->hv", S, qt)

            if is_varlen:
                out[t] = ot
            else:
                out[n, t] = ot

            if store_final and ssm_state_indices is not None and ssm_state_indices.ndim == 2:
                slot_out = int(ssm_state_indices[n, s].item())
                st_w = S.transpose(-1, -2) if state_v_first else S
                final_state[slot_out] = st_w.to(state_dtype)

        if store_final and (ssm_state_indices is None or ssm_state_indices.ndim == 1):
            st_w = S.transpose(-1, -2) if state_v_first else S
            final_state[slot_in] = st_w.to(state_dtype)

    out_bf16 = out.to(torch.bfloat16)
    if squeezed:
        out_bf16 = out_bf16.unsqueeze(0)
    return out_bf16, final_state


def check_case(name, o_npu, h_npu, o_ref, h_ref, tol_o=2e-2, tol_h=2e-2):
    diff_o = (o_npu.float() - o_ref.float()).abs().max().item()
    rel_o = diff_o / (o_ref.float().abs().max().item() + 1e-6)
    diff_h = 0.0
    if h_ref is not None:
        diff_h = (h_npu.float() - h_ref.float()).abs().max().item()
    assert diff_o <= tol_o, f"{name}: out max_abs={diff_o:.6f} > {tol_o}"
    assert diff_h <= tol_h, f"{name}: ht max_abs={diff_h:.6f} > {tol_h}"
    print(f"[PASS] {name}: max_abs(out)={diff_o:.6f} (rel={rel_o:.6f}), max_abs(ht)={diff_h:.6f}")


def main():
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # 1. K-first basic GQA + bf16 gate
    B, T, HK, HV, K, V = 2, 11, 2, 4, 128, 128
    q = torch.randn(B, T, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn(B, T, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=dev) * 0.5
    g = -torch.rand(B, T, HV, K, dtype=torch.bfloat16, device=dev)
    b = torch.sigmoid(torch.randn(B, T, HV, K, dtype=torch.bfloat16, device=dev))
    w = torch.sigmoid(torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=dev))
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, device=dev) * 0.2
    o1, h1 = recurrent_gdn2(q, k, v, g, b, w, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o1r, h1r = ref_recurrent_gdn2(q, k, v, g, b, w, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    check_case("1_kfirst_basic_gqa_bf16", o1, h1, o1r, h1r)

    # 2. V-first basic GQA + fp32 gate
    h0_v = torch.randn(B, HV, V, K, dtype=torch.float32, device=dev) * 0.2
    o2, h2 = recurrent_gdn2(q, k, v, g.float(), b.float(), w.float(), initial_state=h0_v, output_final_state=True, state_v_first=True)
    o2r, h2r = ref_recurrent_gdn2(q, k, v, g.float(), b.float(), w.float(), initial_state=h0_v, output_final_state=True, state_v_first=True)
    check_case("2_vfirst_basic_gqa_fp32", o2, h2, o2r, h2r)

    # 3. Full fused Softplus + A_log + dt_bias + bw_sigmoid + allow_neg_eigval + null initial_state
    a_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.2
    dt_bias = torch.randn(HV, K, dtype=torch.bfloat16, device=dev) * 0.2
    kw3 = dict(A_log=a_log, dt_bias=dt_bias, output_final_state=True,
               use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
               use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True)
    o3, h3 = recurrent_gdn2(q, k, v, g, b, w, **kw3)
    o3r, h3r = ref_recurrent_gdn2(q, k, v, g, b, w, **kw3)
    check_case("3_full_fused_softplus_null_init", o3, h3, o3r, h3r)

    # 4. Lower-bound Sigmoid (no A_log) + inplace_final_state
    h0_ip = h0.clone()
    h0_ip_ref = h0.clone()
    kw4 = dict(lower_bound=-3.0, inplace_final_state=True, use_gate_in_kernel=True, use_bw_sigmoid_in_kernel=True)
    o4, h4 = recurrent_gdn2(q, k, v, g, b, w, initial_state=h0_ip, **kw4)
    o4r, h4r = ref_recurrent_gdn2(q, k, v, g, b, w, initial_state=h0_ip_ref, **kw4)
    check_case("4_lower_bound_no_alog_inplace", o4, h4, o4r, h4r)

    # 5. Varlen 3D with empty sequence
    cu = torch.tensor([0, 5, 5, 12], dtype=torch.int32, device=dev)
    T_tot = 12
    qv = torch.randn(T_tot, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    kv = torch.randn(T_tot, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    vv = torch.randn(T_tot, HV, V, dtype=torch.bfloat16, device=dev) * 0.5
    gv = -torch.rand(T_tot, HV, K, dtype=torch.bfloat16, device=dev)
    bv = torch.sigmoid(torch.randn(T_tot, HV, K, dtype=torch.bfloat16, device=dev))
    wv = torch.sigmoid(torch.randn(T_tot, HV, V, dtype=torch.bfloat16, device=dev))
    h0_3 = torch.randn(3, HV, K, V, dtype=torch.float32, device=dev) * 0.2
    o5, h5 = recurrent_gdn2(qv, kv, vv, gv, bv, wv, initial_state=h0_3, cu_seqlens=cu, output_final_state=True)
    o5r, h5r = ref_recurrent_gdn2(qv, kv, vv, gv, bv, wv, initial_state=h0_3, cu_seqlens=cu, output_final_state=True)
    check_case("5_varlen_3d_empty_seq", o5, h5[[0, 2]], o5r, h5r[[0, 2]])

    # 6. 2D MTP ssm_state_indices + num_accepted_tokens (3-Bank async per-step writeback!)
    B_m, T_m = 2, 5
    qm = torch.randn(B_m, T_m, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    km = torch.randn(B_m, T_m, HK, K, dtype=torch.bfloat16, device=dev) * 0.5
    vm = torch.randn(B_m, T_m, HV, V, dtype=torch.bfloat16, device=dev) * 0.5
    gm = -torch.rand(B_m, T_m, HV, K, dtype=torch.float32, device=dev)
    bm = torch.sigmoid(torch.randn(B_m, T_m, HV, K, dtype=torch.float32, device=dev))
    wm = torch.sigmoid(torch.randn(B_m, T_m, HV, V, dtype=torch.float32, device=dev))
    pool = torch.randn(16, HV, K, V, dtype=torch.float32, device=dev) * 0.2
    sidx = torch.tensor([[1, 2, 3, 4, 5], [8, 9, 10, 11, 12]], dtype=torch.int32, device=dev)
    acc = torch.tensor([2, 3], dtype=torch.int32, device=dev)
    o6, h6 = recurrent_gdn2(qm, km, vm, gm, bm, wm, initial_state=pool.clone(), ssm_state_indices=sidx,
                            num_accepted_tokens=acc, inplace_final_state=True, use_qk_l2norm_in_kernel=True)
    o6r, h6r = ref_recurrent_gdn2(qm, km, vm, gm, bm, wm, initial_state=pool.clone(), ssm_state_indices=sidx,
                                  num_accepted_tokens=acc, inplace_final_state=True, use_qk_l2norm_in_kernel=True)
    check_case("6_mtp_2d_3bank_async", o6, h6, o6r, h6r)

    # 7. BF16 state I/O (zero extra UB)
    h0_b16 = h0.to(torch.bfloat16)
    o7, h7 = recurrent_gdn2(q, k, v, g, b, w, initial_state=h0_b16, output_final_state=True)
    o7r, h7r = ref_recurrent_gdn2(q, k, v, g, b, w, initial_state=h0_b16, output_final_state=True)
    check_case("7_bf16_state_zero_extra_ub", o7, h7, o7r, h7r, tol_o=3e-2, tol_h=3e-2)

    # 8. Contract validation errors (Host-only)
    errs = 0
    for fn in [
        lambda: recurrent_gdn2(q, k, v, g, b, w, initial_state=None, inplace_final_state=True),
        lambda: recurrent_gdn2(q, k, v, g, b, w, use_gate_in_kernel=True, lower_bound=None, A_log=None),
        lambda: recurrent_gdn2(q, k, v, g, b, w, use_gate_in_kernel=True, lower_bound=0.5, A_log=a_log),
        lambda: recurrent_gdn2(q, k, v, g, b, w, scale=float("nan")),
    ]:
        try:
            fn()
        except ValueError:
            errs += 1
    assert errs == 4
    print(f"[PASS] 8_host_contract_validation ({errs}/4 raised ValueError)")

    # 9. E1: BV=128 long-sequence bidirectional in-place transpose + all fused flags + 0 B extra workspace
    B_e, T_e, HK_e, HV_e = 1, 32, 16, 48
    qe = torch.randn(B_e, T_e, HK_e, K, dtype=torch.bfloat16, device=dev) * 0.2
    ke = torch.randn(B_e, T_e, HK_e, K, dtype=torch.bfloat16, device=dev) * 0.2
    ve = torch.randn(B_e, T_e, HV_e, V, dtype=torch.bfloat16, device=dev) * 0.2
    ge = torch.randn(B_e, T_e, HV_e, K, dtype=torch.float32, device=dev) * 0.3 - 0.5
    be = torch.randn(B_e, T_e, HV_e, K, dtype=torch.float32, device=dev) * 0.3
    we = torch.randn(B_e, T_e, HV_e, V, dtype=torch.float32, device=dev) * 0.3
    h0e = torch.randn(B_e, HV_e, K, V, dtype=torch.float32, device=dev) * 0.1
    a_loge = torch.randn(HV_e, dtype=torch.float32, device=dev) * 0.2
    dt_biase = torch.randn(HV_e, K, dtype=torch.bfloat16, device=dev) * 0.1
    o9, h9 = recurrent_gdn2(
        qe, ke, ve, ge, be, we, initial_state=h0e, A_log=a_loge, dt_bias=dt_biase,
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-2.5, state_v_first=False,
    )
    o9r, h9r = ref_recurrent_gdn2(
        qe, ke, ve, ge, be, we, initial_state=h0e, A_log=a_loge, dt_bias=dt_biase,
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-2.5, state_v_first=False,
    )
    check_case("9_e1_bv128_inplace_transpose_full_flags", o9, h9, o9r, h9r)

    # 10. E2: tail stride != 1 must be rejected host-side; outer non-contiguous (tail contiguous) accepted
    q_nc = qe.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert q_nc.stride(-1) != 1
    rejected = False
    try:
        recurrent_gdn2(
            q_nc, ke, ve, ge, be, we, initial_state=h0e, A_log=a_loge, dt_bias=dt_biase,
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-2.5, state_v_first=False,
        )
    except Exception:
        rejected = True
    assert rejected, "tail stride != 1 must be rejected by the host"
    q_big = torch.randn(B_e, T_e, HK_e, K * 2, dtype=torch.bfloat16, device=dev) * 0.2
    q_outer = q_big[..., :K]
    assert q_outer.stride(-1) == 1 and not q_outer.is_contiguous()
    o10, h10 = recurrent_gdn2(
        q_outer, ke, ve, ge, be, we, initial_state=h0e, A_log=a_loge, dt_bias=dt_biase,
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-2.5, state_v_first=False,
    )
    o10r, h10r = ref_recurrent_gdn2(
        q_outer, ke, ve, ge, be, we, initial_state=h0e, A_log=a_loge, dt_bias=dt_biase,
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-2.5, state_v_first=False,
    )
    check_case("10_e2_outer_non_contiguous_tail_contiguous", o10, h10, o10r, h10r)

    print("ALL 10 TEST CASES PASSED ON ASCEND 950PR!")


if __name__ == "__main__":
    main()
