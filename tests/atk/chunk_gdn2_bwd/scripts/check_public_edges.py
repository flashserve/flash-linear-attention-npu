"""Check GDN2 backward input validation, empty batches, and wide value states."""
import argparse
from pathlib import Path
import torch
from check_backward import reference
from check_training_caches import golden, inputs, on_device


def check_empty(op):
    for capacity in (0, 5):
        q = torch.full((1, capacity, 3, 32), torch.nan, device="npu", dtype=torch.float16)
        v = q.new_full((1, capacity, 3, 48), torch.nan)
        cache = q.new_full((1, 3, capacity, 64), torch.nan)
        state = torch.randn(3, 3, 48, 32, dtype=torch.float32).npu()
        terminal = torch.randn_like(state)
        cu = torch.zeros(4, dtype=torch.int64)
        grads = op(q, q, v, q.float(), q, v, None, cache, cache,
                   cu_seqlens=cu.npu(), cu_seqlens_cpu=cu, state_v_first=True,
                   initial_state=state, dht=terminal, use_gate_in_kernel=True,
                   safe_gate=True, lower_bound=-2., dt_bias=q.new_zeros(96).float())
        assert all(torch.count_nonzero(t).item() == 0 for t in (*grads[:6], grads[8]))
        torch.testing.assert_close(grads[6], terminal, rtol=0, atol=0)
        assert grads[7] is None


def check_rejections(op):
    data, _, _ = inputs(0)
    tensors = [x.npu() for x in data]
    q = tensors[0]
    cache = q.new_zeros((2, 1, 70, 64))
    invalid = [
        dict(chunk_size=16), dict(chunk_size=32), dict(scale=float("inf")),
        dict(use_gate_in_kernel=True), dict(use_gate_in_kernel=True, safe_gate=True),
        dict(use_gate_in_kernel=True, safe_gate=True, lower_bound=-6.),
        dict(use_gate_in_kernel=True, safe_gate=True, lower_bound=0.),
        dict(dt_bias=q.new_zeros(32)), dict(A_log=q.new_zeros(1)),
        dict(use_gate_in_kernel=True, lower_bound=-2., dt_bias=q.new_zeros((1,32))),
        dict(use_gate_in_kernel=True, lower_bound=-2., A_log=q.new_zeros(1).half()),
        dict(use_qk_l2norm_in_kernel=True, q_hat=q), dict(disable_recompute=True),
        dict(w_wy=q), dict(initial_state=q), dict(dht=q.half()),
        dict(cu_seqlens=torch.tensor([0,70])), dict(cu_seqlens_cpu=torch.tensor([0,70])),
    ]
    def reject(args, kwargs):
        try:
            op(*args, **kwargs)
        except (ValueError, TypeError):
            return
        raise AssertionError(f"accepted invalid input: {kwargs.keys()}")
    for opts in invalid:
        reject((*tensors, cache, cache), opts)
    for index, wrong in ((0,q.new_zeros((2,70,1,257))), (1,q.half()), (3,q.int()),
                         (4,q[:,:,:,:1]), (5,q[:,:5]), (6,q.int())):
        bad = list(tensors)
        bad[index] = wrong
        reject((*bad,cache,cache), {})
    one = [x[:1] for x in tensors]
    for opts in (dict(cu_seqlens=[1,2]), dict(cu_seqlens=[0,5,4]), dict(cu_seqlens=[0,71]),
                 dict(cu_seqlens=[0,70], cu_seqlens_cpu=torch.tensor([0,69])),
                 dict(cu_seqlens=[0,70], cu_seqlens_cpu=torch.tensor([0,70],dtype=torch.int32))):
        reject((*one,cache[:1],cache[:1]), opts)
    return len(invalid) + 6 + 5


def check_wide(op):
    torch.manual_seed(5031)
    for width, dtype in ((321, torch.bfloat16), (513, torch.float32)):
        head, key, time = 2, 32, 7
        shape = (1, time, head)
        q,k = ((torch.randn(*shape, key) * .1).to(dtype) for _ in range(2))
        v = (torch.randn(*shape, width) * .1).to(dtype)
        b,w = torch.rand_like(q),torch.rand_like(v)
        g = -torch.rand(*shape, key) * .12
        state = torch.randn(1, head, width, key) * .03
        terminal = torch.randn_like(state) * .04
        # A state-only loss exercises d_o=None and a nonzero terminal adjoint.
        data = (q,k,v,g,b,w,torch.zeros_like(v))
        opts = dict(use_qk_l2norm_in_kernel=False, scale=None, use_gate_in_kernel=False,
                    safe_gate=False, lower_bound=None, A_log=None, dt_bias=None,
                    initial_state=state, state_v_first=True)
        expected = golden(data, opts, terminal)
        _, _, records = reference.chunk_forward(q.double(), k.double(), v.double(),
            b.double(), w.double(), g.double(), state.double().transpose(-1,-2), scale=key**-.5)
        def cache(name):
            rows = torch.zeros(1, head, time, 64)
            for r in records:
                rows[0,r["head"],:,:time] = r[name]
            return rows.npu()
        actual = op(*(x.npu() for x in data[:6]), None, cache("A"), cache("Aqk"),
                    **on_device(opts), dht=terminal.npu())
        for val, truth in zip(actual, expected):
            if truth is None:
                assert val is None
            else:
                torch.testing.assert_close(val.cpu().float(), truth.to(val.dtype).float(),
                                           rtol=.02, atol=3.e-5)


def check_autograd(op, cache_dir):
    # Supply precomputed forward values and install the backward under test
    # on an autograd.Function so both incoming output adjoints are exercised.
    data, opts, dht = inputs(4)
    expected = golden(data, opts, dht)
    caches, o, ht = torch.load(cache_dir/"forward-4-1.pt", weights_only=True)
    options = on_device(opts)
    h0 = options.pop("initial_state")
    bias = options.pop("dt_bias")
    class Backward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, g, b, w, state, dt_bias):
            ctx.save_for_backward(q,k,v,g,b,w,state,dt_bias)
            return o.npu(), ht.npu()

        @staticmethod
        def backward(ctx, do, terminal):
            q,k,v,g,b,w,state,dt_bias = ctx.saved_tensors
            dq,dk,dv,db,dw,dg,ds,_,dbias = op(q,k,v,g,b,w,do,**options, **on_device(caches),
                    initial_state=state, dt_bias=dt_bias, dht=terminal, disable_recompute=True)
            return dq,dk,dv,dg,db,dw,ds,dbias

    leaves = [x.detach().requires_grad_() for x in (*[t.npu() for t in data[:6]], h0, bias)]
    output, final = Backward.apply(*leaves)
    torch.autograd.backward((output, final), (data[6].npu(), dht.npu()))
    for leaf, j in zip(leaves,(0,1,2,5,3,4,6,8)):
        torch.testing.assert_close(leaf.grad.cpu().float(), expected[j].to(leaf.dtype).float(),
                                   atol=.0004, rtol=.03)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caches", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd
    check_empty(npu_chunk_gdn2_bwd)
    count = check_rejections(npu_chunk_gdn2_bwd)
    check_wide(npu_chunk_gdn2_bwd)
    check_autograd(npu_chunk_gdn2_bwd, args.caches)
    print(f"PASS empty sequences, {count} invalid inputs, wide V, autograd backward")
