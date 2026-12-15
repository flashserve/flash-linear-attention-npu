"""Single-token C64 backward checks without a forward-cache dependency.

Run with the installed A2/A3 wheel and an idle visible device:
    python tests/stable_abi/test_chunk_kda_bwd_c64.py
"""
import itertools

import torch
import torch.nn.functional as F


def make_case(k_dim, v_dim, group, with_a, with_bias, safe):
    generator = torch.Generator().manual_seed(619)
    heads = 2 * group

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.1

    q, k = (rand(1, 1, 2, k_dim) for _ in range(2))
    v, beta = rand(1, 1, heads, v_dim), rand(1, 1, heads).sigmoid()
    raw, h0 = rand(1, 1, heads, k_dim), rand(1, heads, k_dim, v_dim)
    a = rand(heads) if with_a else None
    bias = rand(heads * k_dim) if with_bias else None
    inputs = (q, k, v, beta, raw, h0, a, bias)
    for x in inputs:
        if x is not None:
            x.requires_grad_()
    scale = k_dim ** -0.5
    do, dht = rand(*v.shape), rand(*h0.shape)
    query = q.repeat_interleave(group, dim=2)
    key = k.repeat_interleave(group, dim=2)
    x = raw if bias is None else raw + bias.view(heads, k_dim)
    factor = 1.0 if a is None else a.exp().unsqueeze(-1)
    gate = -5 * (factor * x).sigmoid() if safe else -factor * F.softplus(x)
    prior = h0 * gate[:, 0].exp().unsqueeze(-1)
    delta = beta.unsqueeze(-1) * (v - key.transpose(1, 2).matmul(prior).transpose(1, 2))
    ht = prior + key[:, 0].unsqueeze(-1) * delta[:, 0].unsqueeze(-2)
    out = query.transpose(1, 2).matmul(ht).transpose(1, 2) * scale
    torch.autograd.backward((out, ht), (do, dht))
    expected = [x.grad if x is not None else None for x in inputs]

    # One token has identity triangular inverse and only a diagonal score.
    with torch.no_grad():
        aqk = torch.zeros(1, heads, 1, 64)
        akk = torch.zeros_like(aqk)
        aqk[..., 0] = (query * key).sum(-1).transpose(1, 2) * scale
        akk[..., 0] = 1
        cache = (gate / torch.log(torch.tensor(2.0)), beta.unsqueeze(-1) * key * gate.exp(),
                 query * gate.exp(), key, delta)
        caches = [t.transpose(1, 2).contiguous() for t in cache]
    return inputs, expected, (aqk, akk, *caches), scale, do, dht


def check(case, safe, saved, v_first):
    from fla_npu.ops.ascendc import npu_chunk_kda_bwd

    inputs, expected, caches, scale, do, dht = case

    def device(x):
        return x.detach().contiguous().npu() if x is not None else None

    def state(x):
        return device(x.transpose(-1, -2) if v_first else x)

    q, k, v, beta, raw, h0, a, bias = inputs
    aqk, akk, gk, w, qg, kg, vn = caches
    saved_cache = [device(x) for x in (w, qg, kg, vn)] if saved else [None] * 4
    actual = npu_chunk_kda_bwd(
        device(q), device(k), device(v), device(beta), device(gk) if saved else None,
        device(aqk), device(akk), *saved_cache, state(h0.unsqueeze(1)) if saved else None,
        device(do), scale, layout="BSND", initial_state=state(h0), dht=state(dht),
        raw_g=device(raw), A_log=device(a), dt_bias=device(bias), state_v_first=v_first,
        safe_gate=safe, use_gate_in_kernel=True, disable_recompute=saved,
    )
    assert len(actual) == len(expected)
    for i, (got, ref) in enumerate(zip(actual, expected)):
        if i == 5 and v_first:
            ref = ref.transpose(-1, -2)
        if ref is None:
            assert got is None
        else:
            torch.testing.assert_close(got.cpu(), ref, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    import torch_npu

    torch.npu.set_device(0)
    for k, v, group in [(60, 60, 1), (100, 100, 1), (64, 32, 1), (64, 64, 2), (128, 128, 4)]:
        for a, bias, safe in itertools.product((False, True), repeat=3):
            fixture = make_case(k, v, group, a, bias, safe)
            for saved, vf in itertools.product((False, True), repeat=2):
                check(fixture, safe, saved, vf)
        print(f"PASS K={k} V={v} HV/HK={group}")
