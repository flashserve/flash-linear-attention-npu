"""Run export with the GDN2 forward wheel and check with the backward wheel."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from check_backward import WIDTHS, reference

DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def inputs(i, seed=43919):
    torch.manual_seed(seed + min(i, 10))
    key, value = WIDTHS[i % 10] if i < 10 else (32, 48)
    dtype = DTYPES[i % 3] if i < 10 else torch.float32
    packed = i in (1, 4, 6, 8)
    batch, time, heads = (1 if packed or i >= 10 else 2), 70, (1, 2, 3)[min(i, 10) % 3]
    cu = torch.tensor([0, 0, 16, 64, 64, 68, 68]) if packed else None
    valid = int(cu[-1]) if packed else time
    def sample(width, uniform=False):
        generator = torch.rand if uniform else torch.randn
        x = generator(batch, time, heads, width)
        return (x if uniform else x * .12).to(dtype)
    q, k = sample(key), sample(key)
    v, b, w = sample(value), sample(key, True), sample(value, True)
    g = sample(key).float()
    raw = i in (1, 2, 3, 4, 8, 9)
    if not raw:
        g = -g.abs()
        g[..., ::4] = 0
        if i == 6:
            g[:, 5, :, 1::2] = -1000
    if i == 11:
        for t in (q, k, v, g, b, w):
            t[:, 35:] *= .25
    a = torch.randn(heads) * .1 if raw and i not in (2, 4) else None
    bias = torch.randn(heads*key) * .1 if raw and i != 8 else None
    lower = {1:-5., 2:-2., 4:-.01, 8:-2.}.get(i)
    state = torch.randn(len(cu)-1 if packed else batch, heads, key, value) * .03
    terminal = torch.randn_like(state) * .04 if i < 10 and i != 3 else None
    vk = i < 10 and i % 2 == 1
    if vk:
        state = state.transpose(-1,-2).contiguous()
        if terminal is not None:
            terminal = terminal.transpose(-1,-2).contiguous()
    do = sample(value)
    if i >= 10:
        do[:, 35:] = 0
    if packed:
        for t in (q, k, v, g, b, w, do):
            t[:, valid:] = torch.nan
    data = (q, k, v, g, b, w, do)
    opts = dict(use_qk_l2norm_in_kernel=i in (0, 2, 5, 10, 11), scale=0. if i==7 else None,
                use_gate_in_kernel=raw, safe_gate=i in (1,4), lower_bound=lower,
                A_log=a, dt_bias=bias, initial_state=None if i in (0,2) else state, state_v_first=vk)
    if packed:
        opts.update(cu_seqlens=cu, cu_seqlens_cpu=cu.clone())
    return data, opts, terminal


def on_device(opts):
    return {k: (v.npu() if isinstance(v, torch.Tensor) and k != "cu_seqlens_cpu" else v)
            for k, v in opts.items()}


def export(root):
    from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
    for i in range(12):
        data, options, _ = inputs(i)
        q, k, v, g, b, w = [t.npu() for t in data[:6]]
        if "cu_seqlens" in options:
            g, b, w = (t.squeeze(0) for t in (g, b, w))
        options = on_device(options)
        norms = {}
        if options["use_qk_l2norm_in_kernel"] and q.dtype == torch.float32:
            for key in ("q_hat", "k_hat", "q_rstd", "k_rstd"):
                shape = q.transpose(1,2).shape
                norms[key] = q.new_empty(shape if "hat" in key else shape[:-1])
        for saved in (False, True):
            result = npu_chunk_gdn2_fwd(q, k, v, g, b, w, **options, chunk_size=64, output_final_state=True,
                        disable_recompute=saved, **{key+"_out": t for key,t in norms.items()})
            torch.npu.synchronize()
            caches = dict(Akk=result[4], Aqk=result[3], **norms)
            if saved:
                caches.update(w_wy=result[5], v_new=result[9], h=result[10])
            torch.save(({k:t.cpu() for k,t in caches.items()}, result[0].cpu(), result[1].cpu()),
                       root / f"forward-{i}-{int(saved)}.pt")
        print("exported", i, flush=True)


def reference_inputs(leaves, opts):
    cu = opts.get("cu_seqlens")
    def active(t):
        return t.squeeze(0)[:int(cu[-1])] if cu is not None else t
    q,k,v,g,b,w = [active(t) for t in leaves[:6]]
    s,a,bias = leaves[6:]
    if opts["use_qk_l2norm_in_kernel"]:
        q,k = (x * (x.square().sum(-1, keepdim=True) + 1.e-6).rsqrt() for x in (q,k))
    if opts["use_gate_in_kernel"]:
        x = g if bias is None else g + bias.reshape(g.shape[-2:])
        factor = 1. if a is None else a.exp()[:,None]
        low = opts["lower_bound"]
        g = low * (factor*x).sigmoid() if low is not None else -factor*F.softplus(x)
    if opts["state_v_first"] and s is not None:
        s = s.transpose(-1,-2)
    scale = q.shape[-1]**-.5 if opts["scale"] is None else opts["scale"]
    return (q,k,v,b,w,g,s), scale, cu


def make_caches(data, opts, saved):
    q, k, v = data[:3]
    source = [None if t is None else t.double() for t in
              (*data[:6], opts["initial_state"], opts["A_log"], opts["dt_bias"])]
    args, scale, cu = reference_inputs(source, opts)
    size = opts.get("chunk_size", 32)
    _, _, records = reference.chunk_forward(*args, scale=scale, cu_seqlens=cu, chunk_size=size)
    batch, time, heads, key = q.shape
    lengths = [time]*batch if cu is None else cu.diff().tolist()
    chunks = [(n + size - 1) // size for n in lengths]
    akw = q.new_zeros(batch,heads,time,size)
    aqw = torch.zeros_like(akw)
    result = dict(Akk=akw, Aqk=aqw)
    if saved:
        wy = torch.zeros_like(q.transpose(1,2))
        residual = torch.zeros_like(v.transpose(1,2))
        state = q.new_zeros(batch, sum(chunks) if cu is not None else chunks[0], heads, key, v.shape[-1])
        result.update(w_wy=wy, v_new=residual,
                      h=state.transpose(-1,-2) if opts["state_v_first"] else state)
    saved_records = []
    for r in records:
        seq, head, start = r["seq"], r["head"], r["start"]
        batch_index = seq if cu is None else 0
        offset = 0 if cu is None else int(cu[seq])
        n = r["stop"] - start
        dest = (batch_index, head, slice(offset+start, offset+start+n))
        akw[dest][:,:n] = r["A"]
        aqw[dest][:,:n] = r["Aqk"]
        if saved:
            wy[dest] = r["Y"]
            residual[dest] = r["R"]
            slot = start//size + (0 if cu is None else sum(chunks[:seq]))
            state[batch_index,slot,head] = r["S"]
            saved_records.append((akw[dest][:,:n], aqw[dest][:,:n], wy[dest], residual[dest],
                                  state[batch_index,slot,head]))
    return result, saved_records


def golden(data, opts, terminal, saved_records=None):
    leaves = [None if t is None else t.double().requires_grad_() for t in
              (*data[:6], opts["initial_state"], opts["A_log"], opts["dt_bias"])]
    (q,k,v,b,w,g,s), scale, cu = reference_inputs(leaves, opts)
    if saved_records is None:
        o, ht = reference.recurrent_forward(q,k,v,b,w,g,s,scale=scale,cu_seqlens=cu)
    else:
        o, ht, _ = reference.chunk_forward(q,k,v,b,w,g,s,scale=scale,cu_seqlens=cu,
                                            chunk_size=opts.get("chunk_size", 32), saved=saved_records)
    do = data[6] if cu is None else data[6].squeeze(0)[:int(cu[-1])]
    loss = (o * do.double()).sum()
    if terminal is not None:
        ht = ht.transpose(-1,-2) if opts["state_v_first"] else ht
        loss = loss + (ht * terminal.double()).sum()
    gs = iter(torch.autograd.grad(loss, [t for t in leaves if t is not None]))
    grads = [next(gs) if t is not None else None for t in leaves]
    return [grads[j] for j in (0,1,2,4,5,3,6,7,8)]


def check(root):
    from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd
    prior = {}
    for i in range(12):
        data, opts, terminal = inputs(i)
        expected = golden(data, opts, terminal)
        dtypes = [None if t is None else t.dtype for t in
                  (*[data[j] for j in (0,1,2,4,5,3)], opts["initial_state"], opts["A_log"], opts["dt_bias"])]
        for saved in (False, True):
            caches, forward_out, _ = torch.load(root/f"forward-{i}-{int(saved)}.pt", weights_only=True)
            out = npu_chunk_gdn2_bwd(*[x.npu() for x in data], **on_device(opts),
                    dht=terminal.npu() if terminal is not None else None,
                    disable_recompute=saved, **on_device(caches), chunk_size=64)
            grads = [None if t is None else t.cpu() for t in out]
            for name,t,y,dtype in zip(("dq","dk","dv","db","dw","dg","dh0","dA","dbias"),grads,expected,dtypes):
                if y is None:
                    assert t is None, name
                    continue
                assert t.dtype == dtype and t.shape == y.shape, (name, t.shape, y.shape)
                torch.testing.assert_close(t.float(), y.to(dtype).float(), atol=0.0004,
                                           rtol=.03 if data[0].dtype == torch.bfloat16 else .012,
                                           msg=lambda m: f"case={i} saved={saved} {name}: {m}")
            if i >= 10:
                prefix = [forward_out[:,:35], *[x[:,:35] for x in grads[:6]], grads[6]]
                assert all(torch.count_nonzero(x[:,35:]) == 0 for x in grads[:6])
                if i == 10:
                    prior[saved] = prefix
                else:
                    for a,b in zip(prefix, prior[saved]):
                        torch.testing.assert_close(a, b, atol=2.e-6, rtol=2.e-5)
            print("PASS", i, "saved" if saved else "recompute", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export","check"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    args.directory.mkdir(parents=True, exist_ok=True)
    (export if args.mode=="export" else check)(args.directory)
