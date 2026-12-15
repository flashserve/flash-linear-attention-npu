# Copyright (c) 2026 Tianjin University, Ltd.
"""CPU caches and independent recurrent gradients for backward development.

No NPU/ATK/forward-operator imports. The BF16 cache model rounds WY operands
and saved states; it is a mathematical model, not a bitwise device emulator.
This diagnostic reference has not undergone device range/tolerance calibration.
All internal token tensors use BSND; device layout conversion is separate.
"""
import math

import torch


OUTPUT_NAMES = ("dq", "dk", "dv", "db", "dg", "dh0", "dA", "dbias")
CACHE_NAMES = ("gk", "w", "qg", "kg", "v_new", "h")


def sequences(batch, tokens, cu):
    if cu is None:
        return [(b, 0, tokens) for b in range(batch)]
    return [(0, lo, hi) for lo, hi in zip(cu, cu[1:]) if hi > lo]


def normalize(x):
    rstd = (x.square().sum(-1) + 1e-6).rsqrt()
    return x * rstd.unsqueeze(-1), rstd


def recurrent(q, k, v, beta, raw, a_log, bias, scale, lower_bound, rstd):
    """One head/sequence; state is [K,V], decay precedes the delta update."""
    if rstd:
        q, _ = normalize(q)
        k, _ = normalize(k)
    gate = lower_bound * torch.sigmoid(a_log.exp() * (raw if bias is None else raw + bias))
    state = q.new_zeros(q.shape[-1], v.shape[-1])
    outputs = []
    for i in range(q.shape[0]):
        state = gate[i].exp().unsqueeze(-1) * state
        delta = beta[i] * (v[i] - k[i] @ state)
        state = state + k[i].unsqueeze(-1) * delta.unsqueeze(0)
        outputs.append(scale * (q[i] @ state))
    return torch.stack(outputs)


def recurrent_gradients(data, *, scale, lower_bound, cu=None, rstd=False):
    """FP64 autograd oracle, differentiating all seven effective inputs.

    Separate graphs per head/sequence bound CPU memory for long sequences.
    For rstd, q_original/k_original are differentiated before normalization.
    """
    sources = [data[n] for n in ("q_original", "k_original", "v", "beta", "raw_g", "A_log", "dt_bias")]
    grads = [None if x is None else torch.zeros_like(x, dtype=torch.float64) for x in sources]
    batch, tokens, heads, _ = data["q"].shape
    for b, lo, hi in sequences(batch, tokens, cu):
        for head in range(heads):
            idx = (b, slice(lo, hi), head)
            slices = [sources[i][idx] for i in range(5)] + [sources[5][head]]
            if sources[6] is not None:
                slices.append(sources[6][head])
            leaves = [x.detach().double().requires_grad_() for x in slices]
            out = recurrent(*leaves[:6], None if len(leaves) == 6 else leaves[6],
                            scale, lower_bound, rstd)
            derivative = torch.autograd.grad((out * data["d_o"][idx].double()).sum(), leaves)
            for i in range(5):
                grads[i][idx] = derivative[i]
            grads[5][head] += derivative[5]
            if len(leaves) == 7:
                grads[6][head] += derivative[6]
    return dict(zip(OUTPUT_NAMES, (*grads[:5], None, *grads[5:])))


def chunk_forward(data, *, scale, lower_bound, cu=None, chunk_size=64, quantize=True):
    """Construct Aqk/Akk and all six backward caches on CPU.

    quantize=False is a differentiable FP64 chunk formulation used to check
    the recurrent oracle independently, including cross-chunk dependencies.
    """
    calc = torch.float32 if quantize else torch.float64
    q, k, v, beta, raw, a_log = [data[n].to(calc) for n in ("q", "k", "v", "beta", "raw_g", "A_log")]
    if data["dt_bias"] is not None:
        raw = raw + data["dt_bias"].to(calc)
    gate = lower_bound * torch.sigmoid(a_log.exp()[None, None, :, None] * raw)
    batch, tokens, heads, dim = q.shape
    saved_dtype = torch.bfloat16 if quantize else calc

    def rounded(x):
        return x.to(saved_dtype).to(calc)

    shape = (batch, heads, tokens, dim)
    caches = {name: torch.zeros(shape, dtype=(calc if name == "gk" else saved_dtype))
              for name in CACHE_NAMES[:-1]}
    caches.update({name: torch.zeros(batch, heads, tokens, chunk_size, dtype=saved_dtype)
                   for name in ("Aqk", "Akk")})
    chunks = (tokens + chunk_size - 1) // chunk_size if cu is None else sum(
        (hi - lo + chunk_size - 1) // chunk_size for lo, hi in zip(cu, cu[1:]))
    caches["h"] = torch.zeros(batch, chunks, heads, dim, dim, dtype=saved_dtype)
    output = torch.zeros_like(v)
    global_chunk = 0
    for b, seq_lo, seq_hi in sequences(batch, tokens, cu):
        state = torch.zeros(heads, dim, dim, dtype=calc)
        for local_chunk, lo in enumerate(range(seq_lo, seq_hi, chunk_size)):
            hi = min(lo + chunk_size, seq_hi)
            rows = hi - lo
            qb, kb, vb = [x[b, lo:hi].transpose(0, 1) for x in (q, k, v)]
            bb = beta[b, lo:hi].transpose(0, 1)
            natural = gate[b, lo:hi].transpose(0, 1).cumsum(1)
            gk = natural / math.log(2)
            # All exponent differences below are causal, avoiding positive
            # noncausal exponents at the supported lower_bound=-5 boundary.
            aqk_rows, kk_rows = [], []
            for i in range(rows):
                decay = (natural[:, i:i + 1] - natural[:, :i + 1]).exp()
                right = kb[:, :i + 1] * decay
                aq = (qb[:, i:i + 1] * right).sum(-1) * scale
                kk = (kb[:, i:i + 1] * right).sum(-1) * bb[:, i:i + 1]
                aqk_rows.append(torch.nn.functional.pad(aq, (0, rows - i - 1)))
                kk_rows.append(torch.nn.functional.pad(kk, (0, rows - i - 1)))
            aqk = torch.stack(aqk_rows, dim=1)
            lhs = torch.tril(torch.stack(kk_rows, dim=1), diagonal=-1)
            eye = torch.eye(rows, dtype=calc).expand(heads, -1, -1)
            akk = torch.linalg.solve_triangular(lhs + eye, eye, upper=False)
            akk_typed = rounded(akk)
            exp_g = torch.exp2(gk)
            w = rounded(akk_typed @ rounded(kb * bb.unsqueeze(-1) * exp_g))
            u = rounded(akk_typed @ rounded(vb * bb.unsqueeze(-1)))
            qg = rounded(qb * exp_g)
            kg = rounded(kb * torch.exp2(gk[:, -1:] - gk))
            h = rounded(state)
            v_new = rounded(u - w @ h)
            chunk_id = local_chunk if cu is None else global_chunk
            caches["h"][b, chunk_id] = h
            for name, value in (("gk", gk), ("w", w), ("qg", qg), ("kg", kg), ("v_new", v_new)):
                caches[name][b, :, lo:hi] = value
            caches["Aqk"][b, :, lo:hi, :rows] = aqk
            caches["Akk"][b, :, lo:hi, :rows] = akk
            output[b, lo:hi] = (scale * (qg @ h) + rounded(aqk) @ v_new).transpose(0, 1)
            state = exp_g[:, -1].unsqueeze(-1) * state + kg.transpose(1, 2) @ v_new
            global_chunk += 1
    return output, caches


def build_case(args):
    generator = torch.Generator().manual_seed(args.seed)
    shape = (args.batch, args.tokens, args.heads, 128)

    def randn(s, scale=.1):
        return torch.randn(s, generator=generator) * scale

    data = {name: randn(shape).to(torch.bfloat16) for name in ("q", "k", "v", "d_o")}
    # Independent nonzero beta/gate/log/bias; intentionally modest diagnostic
    # range, not a device-calibrated formal precision profile.
    data.update(beta=(torch.rand(shape[:-1], generator=generator) * .2 + .1).to(
                    getattr(torch, args.beta_dtype)),
                raw_g=(randn(shape) - .5).to(getattr(torch, args.raw_dtype)),
                A_log=randn((args.heads,)) - 1.,
                dt_bias=None if args.no_bias else randn((args.heads, 128)))
    data["q_original"], data["k_original"] = data["q"], data["k"]
    data["q_rstd"], data["k_rstd"] = None, None
    if args.rstd:
        for name in ("q", "k"):
            hat, rstd = normalize(data[name].float())
            data[name], data[name + "_rstd"] = hat.to(torch.bfloat16), rstd
    _, caches = chunk_forward(data, scale=args.scale, lower_bound=args.lower_bound, cu=args.cu_seqlens)
    reference = recurrent_gradients(data, scale=args.scale, lower_bound=args.lower_bound,
                                    cu=args.cu_seqlens, rstd=args.rstd)
    return data, caches, reference


def public_tensors(data, caches, reference, layout):
    """Map CPU BSND data to the public mixed-layout V2 contract."""
    packed = layout in ("TND", "NTD")

    def token(x):
        return (x[0] if packed else x).contiguous()

    def head(x):
        x = x.transpose(1, 2)
        return (x[0] if packed else x).contiguous()

    model = token if layout in ("BSND", "TND") else head
    tensors = {n: model(data[n]) for n in ("q", "k", "v")}
    if data["q_rstd"] is not None:
        tensors.update({n: head(data[n]) for n in ("q", "k", "q_rstd", "k_rstd")})
    tensors.update({n: token(data[n]) for n in ("beta", "raw_g", "d_o")})
    tensors.update({n: data[n] for n in ("A_log", "dt_bias")})
    tensors.update({n: (x[0] if packed else x).contiguous() for n, x in caches.items()})
    expected = {n: model(reference[n]) for n in ("dq", "dk", "dv")}
    expected.update({n: token(reference[n]) for n in ("db", "dg")})
    expected.update({n: reference[n] for n in ("dh0", "dA", "dbias")})
    return tensors, expected
