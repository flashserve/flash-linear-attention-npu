"""Generate A3 inputs and compare native backward outputs with CPU recurrence autograd."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import reference

DTYPES = (torch.float32, torch.bfloat16, torch.float16)
WIDTHS = ((32, 32), (64, 64), (128, 128), (256, 256), (48, 32),
          (32, 48), (128, 64), (64, 128), (64, 32), (128, 256))
OUTPUTS = ("dq", "dk", "dv", "db", "dwg", "dg", "dh0", "dA_log", "ddt_bias")


def write_tensor(directory, name, tensor):
    if tensor is None:
        return "0 0 0 0 0 0 0 0 0 0 0 0"
    t = tensor.detach().contiguous()
    data = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    (directory / (name + ".bin")).write_bytes(data)
    pad = [0] * (4 - t.ndim)
    return " ".join(map(str, [1, DTYPES.index(t.dtype), t.ndim, len(data),
                              *t.shape, *pad, *t.stride(), *pad]))


def make_case(root, index, lengths, heads, key, value, dtype, *, packed=False,
              capacity=None, raw=False, lower=None, safe=False, alog=False,
              bias=False, norm=False, saved=False, h0=True, dht=True, scale=None,
              gate_dtype=None, reset=False, causal=False, saturated=False):
    torch.manual_seed(19041 + index)
    n = len(lengths)
    valid = sum(lengths)
    capacity = valid if capacity is None else capacity
    base = (capacity, heads) if packed else (n, lengths[0], heads)
    directory = root / f"case{index:03}"
    directory.mkdir(parents=True, exist_ok=True)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()]) if packed else None
    step = lambda t: t[:valid] if packed else t
    scale = key ** -0.5 if scale is None else scale

    def sample(width, kind, *, gate=False):
        t = torch.rand(*base, width) if gate else torch.randn(*base, width)
        if not gate:
            t /= max(width ** 0.5, 1.)
        return t.to(kind)

    q, k = (sample(key, dtype) for _ in range(2))
    v = sample(value, dtype)
    b, w = sample(key, dtype, gate=True), sample(value, dtype, gate=True)
    g = sample(key, gate_dtype or dtype)
    if raw and saturated:
        g[..., ::2] = 80
        g[..., 1::2] = -80
    if not raw:
        g = -g.abs()
        g[..., ::4] = 0
        if reset and g.numel():
            g.select(-3, min(3, g.shape[-3]-1))[..., 1::2] = -1000
    if packed:
        for t in (q, k, v, b, w, g):
            t[valid:] = torch.nan
    a = torch.randn(heads) * .2 if alog else None
    dt = torch.randn(heads * key) * .3 if bias else None
    state = torch.randn(n, heads, key, value) * .05 if h0 else None
    terminal = torch.randn(n, heads, key, value) * .05 if dht else None
    do = sample(value, dtype)
    if causal:
        do[..., lengths[0]//2:, :, :] = 0
    if packed:
        do[valid:] = torch.nan

    leaves = [x.detach().double().requires_grad_() if x is not None else None
              for x in (q, k, v, b, w, g, state, a, dt)]
    qq, kk, vv, bb, ww, gg = map(step, leaves[:6])
    s, aa, dd = leaves[6:]
    qr = kr = None
    if norm:
        qr = (qq.square().sum(-1, keepdim=True) + 1.e-6).rsqrt()
        kr = (kk.square().sum(-1, keepdim=True) + 1.e-6).rsqrt()
        qq, kk = qq * qr, kk * kr
    logg = gg
    if raw:
        x = gg if dd is None else gg + dd.reshape(heads, key)
        factor = aa.exp()[:, None] if aa is not None else 1.
        logg = lower * (factor * x).sigmoid() if lower is not None else -factor * F.softplus(x)
    o, ht = reference.recurrent_forward(qq, kk, vv, bb, ww, logg, s, scale=scale, cu_seqlens=offsets)
    loss = (o * step(do).double()).sum()
    if terminal is not None:
        loss = loss + (ht * terminal.double()).sum()
    # Keep zero-length sequences and intentionally unused inputs in the VJP.
    for t in leaves:
        if t is not None:
            loss = loss + t.reshape(-1)[:0].sum()
    grads = torch.autograd.grad(loss, [t for t in leaves if t is not None])
    it = iter(grads)
    expected = {name: next(it).detach() for name, t in zip(OUTPUTS, leaves) if t is not None}
    if state is None:
        # The direct ABI exposes the derivative at a hypothetical zero initial state.
        z = vv.new_zeros((n, heads, key, value), requires_grad=True)
        oo, hh = reference.recurrent_forward(qq.detach(), kk.detach(), vv.detach(),
                                             bb.detach(), ww.detach(), logg.detach(), z,
                                             scale=scale, cu_seqlens=offsets)
        state_loss = (oo * step(do).double()).sum() + z.reshape(-1)[:0].sum()
        if terminal is not None:
            state_loss = state_loss + (hh * terminal.double()).sum()
        expected["dh0"], = torch.autograd.grad(state_loss, z)

    with torch.no_grad():
        _, _, records = reference.chunk_forward(qq, kk, vv, bb, ww, logg, s, scale=scale, cu_seqlens=offsets)
    def blocks(name):
        out = torch.zeros(len(records), 64, 64)
        for i, r in enumerate(records):
            rows = len(r["Q"])
            out[i, :rows, :rows] = r[name]
        return out
    def with_capacity(x):
        return F.pad(x, (0, 0, 0, 0, 0, capacity-valid)) if packed else x
    token_q = with_capacity(qq.detach().to(dtype)) if norm else q
    token_k = with_capacity(kk.detach().to(dtype)) if norm else k
    sw = sr = sh = None
    if saved:
        sw, sr = torch.zeros_like(q, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)
        sh = torch.zeros(len(records), key, value)
        for i, r in enumerate(records):
            rows = slice(r["start"], r["stop"])
            if packed:
                rows = slice(r["spec"][1] + rows.start, r["spec"][1] + rows.stop)
            dest = (rows, r["head"]) if packed else (r["seq"], rows, r["head"])
            sw[dest], sr[dest], sh[i] = r["Y"], r["R"], r["S"]
    qstd = with_capacity(qr.detach().float()) if norm else None
    kstd = with_capacity(kr.detach().float()) if norm else None
    tensors = dict(q=token_q, k=token_k, v=v, b=b, wg=w, g=g, do=do,
                   A=blocks("A"), Aqk=blocks("Aqk"), initial_state=state, dht=terminal,
                   q_rstd=qstd, k_rstd=kstd, a_log=a, dt_bias=dt, w_wy=sw, v_new=sr, h=sh)
    gate = 1 if safe else 2 if raw and lower is not None else 0
    config = f"{n} {heads} {int(packed)} {2 if raw else 0} {gate} {scale:.17g} {lower if lower is not None else -5}"
    header = ["GDN2_DIRECT_V2", config, " ".join(map(str, lengths))]
    header.extend(write_tensor(directory, key, t) for key, t in tensors.items())
    (directory / "case.txt").write_text("\n".join(header)+"\n")
    expected_types = dict(zip(OUTPUTS, [dtype, dtype, dtype, b.dtype, w.dtype, g.dtype, *([torch.float32]*3)]))
    torch.save((expected, expected_types), root / (directory.name+".pt"))


def generate(root):
    for i,(k,v) in enumerate(WIDTHS):
        for j,dtype in enumerate(DTYPES):
            t = (1, 15, 63, 64, 65, 70, 100, 128, 160, 256)[(i+j)%10]
            make_case(root, 3*i+j, [t]*(1+(i==0)), 1 if i%2 else 3, k, v, dtype,
                      raw=j==1, lower=-2 if j==1 else None, alog=j==1 and i%2==0,
                      bias=j==1 and i%2==1, norm=j!=2, saved=(i+j)%2==0, reset=j==2)
    extra = [
        ([0,1,65,0,4,0], 72, dict(raw=True, safe=True, lower=-5, bias=True, saturated=True)),
        ([0,0], 4, dict(raw=True, lower=-.01, saved=True, h0=False, dht=False)),
        ([16,48], 64, dict(raw=True, alog=True, bias=True, norm=True, saved=True)),
        ([0,1,63,0], 88, dict(raw=True, safe=True, lower=-.01, alog=True, dht=False)),
        ([65], 65, dict(scale=0., h0=False)),
        ([0,0], 0, dict(raw=True, safe=True, lower=-2., bias=True)),
    ]
    for i,(lengths,capacity,kw) in enumerate(extra, 30):
        make_case(root, i, lengths, 2, 48, 32, DTYPES[i%3], packed=True, capacity=capacity,
                  gate_dtype=torch.float32, **kw)
    for j in range(2):
        make_case(root, 36+j, [70], 3, 32, 48, (torch.bfloat16,torch.float16)[j],
                  gate_dtype=torch.float32, causal=True, dht=False, saved=bool(j))


def compare(root, results):
    directories = sorted(p for p in results.glob("case*") if p.is_dir())
    expected_cases = {p.stem for p in root.glob("case*.pt")}
    if not expected_cases or {p.name for p in directories} != expected_cases:
        raise ValueError("result directories must match all generated reference cases")
    for directory in directories:
        truth, types = torch.load(root / (directory.name+".pt"), weights_only=True)
        info = json.loads((directory/"run.json").read_text())
        for name in OUTPUTS:
            desc = info["outputs"][name]
            if name not in truth:
                assert desc is None, (directory, name)
                continue
            expected = truth[name].to(types[name])
            assert desc["shape"] == list(expected.shape) and desc["dtype"] == str(types[name]).split(".")[-1]
            data = (directory/(name+".bin")).read_bytes()
            actual = torch.frombuffer(bytearray(data), dtype=types[name]).reshape_as(expected) if data else torch.empty_like(expected)
            # Compare on the input/gradient precision scale, including every zero/tail.
            torch.testing.assert_close(actual.float(), expected.float(), rtol={torch.float32: .012, torch.float16: .015, torch.bfloat16: .025}[types[name]],
                                       atol=3.e-4, msg=lambda m: f"{directory.name} {name}: {m}")
            if name in ("dq","dk","dv","db","dwg","dg") and directory.name in ("case036","case037"):
                assert torch.count_nonzero(actual[:,35:]) == 0
        print(directory.name, "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.results:
        compare(args.fixtures, args.results)
    else:
        generate(args.fixtures)
