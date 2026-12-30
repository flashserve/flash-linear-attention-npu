"""CPU reference for `recurrent_gdn2` (independent PyTorch implementation)."""

import torch
import torch.nn.functional as F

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
            state_buf = initial_state
        elif output_final_state:
            state_buf = torch.empty(fs_shape, dtype=state_dtype, device=q.device)
        else:
            state_buf = None
    else:
        state_dtype = torch.float32
        if output_final_state:
            n_st = int(ssm_state_indices.max().item()) + 1 if ssm_state_indices is not None else N
            fs_shape = (n_st, HV, V, K) if state_v_first else (n_st, HV, K, V)
            state_buf = torch.empty(fs_shape, dtype=state_dtype, device=q.device)
        else:
            state_buf = None

    for n in range(N):
        if is_varlen:
            bos = int(cu_seqlens[n].item())
            eos = int(cu_seqlens[n + 1].item())
        else:
            bos, eos = 0, T
        t_len = eos - bos

        i_t_init = 0
        if ssm_state_indices is not None and num_accepted_tokens is not None:
            i_t_init = max(int(num_accepted_tokens[n].item()) - 1, 0)
            if ssm_state_indices.ndim == 2:
                i_t_init = min(i_t_init, int(ssm_state_indices.shape[1]) - 1)
        if ssm_state_indices is not None:
            slot_in = int(ssm_state_indices[n].item()) if ssm_state_indices.ndim == 1 else int(ssm_state_indices[n, i_t_init].item())
        else:
            slot_in = n

        if t_len == 0:
            if output_final_state and not inplace_final_state:
                if initial_state is not None:
                    state_buf[slot_in] = initial_state[slot_in]
                else:
                    state_buf[slot_in].zero_()
            continue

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
                state_buf[slot_out] = st_w.to(state_dtype)

        if store_final and (ssm_state_indices is None or ssm_state_indices.ndim == 1):
            st_w = S.transpose(-1, -2) if state_v_first else S
            state_buf[slot_in] = st_w.to(state_dtype)

    out_bf16 = out.to(torch.bfloat16)
    if squeezed:
        out_bf16 = out_bf16.unsqueeze(0)
    return out_bf16, (state_buf if output_final_state else None)
