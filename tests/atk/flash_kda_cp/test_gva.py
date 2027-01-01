# SPDX-License-Identifier: BSD-3-Clause
"""Run with torchrun on A3. Q/K expansion occurs in the oracle only."""
import os

import torch
import torch.distributed as dist
import torch_npu

from fla_npu.cp import build_flash_kda_cp_context, create_flash_kda_cp_session, flash_kda_cp


def arrange(x, layout):
    if layout in ("BNSD", "NTD"):
        x = x.transpose(0, 1)
    return x.unsqueeze(0) if layout in ("BNSD", "BSND") else x


def cpu_reference(raw, options, edges, rank, world):
    # Reconstruct the global sequence in rank order and evaluate the
    # token recurrence in FP64, independently of Prepare and the CP tree.
    t = raw[0].shape[0]
    values = []
    for x in raw:
        pieces = [torch.empty_like(x, dtype=torch.float64) for _ in range(world)]
        dist.all_gather(pieces, x.double())
        values.append(torch.cat(pieces))
    q, k, v, g, beta = values
    if options.get("use_qk_l2norm_in_kernel"):
        q, k = (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    if options.get("use_gate_in_kernel"):
        alpha = options["A_log"]
        a = 1 if alpha is None else alpha.cpu().double().exp().reshape(1, -1, 1)
        g = (options["lower_bound"] * torch.sigmoid(a * g) if "lower_bound" in options
             else -a * torch.nn.functional.softplus(g))
    if options.get("use_beta_sigmoid_in_kernel"):
        beta = beta.sigmoid()
    result = torch.empty_like(v)
    for begin, end in zip(edges, edges[1:]):
        state = q.new_zeros(q.shape[1], 128, 128)
        for j in range(begin, end):
            state.mul_(g[j].exp().unsqueeze(2))
            update = beta[j, :, None] * (v[j] - (state * k[j, :, :, None]).sum(1))
            state.add_(k[j, :, :, None] * update[:, None, :])
            result[j] = (state * q[j, :, :, None]).sum(1) * options.get("scale", 128**-0.5)
    return result[rank * t:(rank + 1) * t]


def invalid(session):
    ctx = build_flash_kda_cp_context(None, session=session, tokens_per_rank=17)
    q = torch.zeros(1, 17, 7, 128, device=session.device, dtype=torch.bfloat16)
    v = torch.zeros(1, 17, 32, 128, device=session.device, dtype=torch.bfloat16)
    for a, b in [(q, q), (q[:, :, :4], q), (v[:, :, :0], v[:, :, :0])]:
        try:
            flash_kda_cp(a, b, v, v, v[..., 0], cp_context=ctx)
        except ValueError:
            continue
        raise AssertionError("accepted invalid H or K shape")


def compare(session, h, hv, t, layout, packed, mode="safe", boundaries=None):
    rank, world = session.rank, session.world_size
    total = t * world
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    if boundaries is not None:
        assert packed
        edges = boundaries
    ctx = build_flash_kda_cp_context(edges if packed else None, session=session, tokens_per_rank=t)
    torch.manual_seed(100 + rank)
    q, k = (torch.randn(t, h, 128, dtype=torch.bfloat16) for _ in range(2))
    v, g = (torch.randn(t, hv, 128, dtype=torch.bfloat16) for _ in range(2))
    beta = torch.randn(t, hv, dtype=torch.bfloat16)
    options = {}
    if mode == "external":
        q, k = (torch.nn.functional.normalize(x.float(), dim=-1).bfloat16() for x in (q, k))
        g, beta = -g.float().sigmoid().bfloat16(), beta.float().sigmoid().bfloat16()
    else:
        options = dict(use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                       A_log=torch.linspace(-0.5, 0.5, hv).npu())
        if mode == "safe":
            options.update(safe_gate=True, lower_bound=-5.)
        if mode == "no_alpha":
            options.update(A_log=None, lower_bound=-1.25, scale=0.125)

    def run(a, b):
        inputs = [arrange(x.npu(), layout) for x in (a, b, v, g, beta)]
        result = flash_kda_cp(*inputs, layout=layout, cp_context=ctx, **options)
        assert len(result) == 16 and all(y is None for y in result[1:])
        shape = (t, hv, 128) if layout in ("TND", "NTD") else (1, t, hv, 128)
        assert result.out.shape == shape and result.out.dtype == torch.bfloat16
        out = result.out.cpu().reshape(t, hv, 128)
        session.check_completion()
        return out

    y = run(q, k)
    expanded = [x.repeat_interleave(hv // h, dim=1) for x in (q, k)]
    ref = run(*expanded)
    assert torch.isfinite(y).all() and torch.equal(y.view(torch.int16), ref.view(torch.int16))
    if world == 2 and t <= 256:
        golden = cpu_reference((*expanded, v, g, beta), options, edges, rank, world)
        rel = (y.double() - golden).norm() / golden.norm()
        assert torch.isfinite(rel)
        print("FP64 relative L2", rank, mode, rel.item(), flush=True)
    if rank == 0:
        print("PASS", world, h, hv, t, layout, packed, mode, flush=True)


def rebind(session):
    """Same metadata lengths, different interior boundaries and alternating H."""
    t, hv = 129, 24
    world = session.world_size

    def make(n):
        return build_flash_kda_cp_context([0, n, t * world], session=session)

    left, right = make(37), make(73)
    torch.manual_seed(199 + session.rank)
    q, k, v, g = (torch.randn(1, t, hv, 128, dtype=torch.bfloat16).npu() for _ in range(4))
    beta = torch.randn(1, t, hv, dtype=torch.bfloat16).npu()
    g = -g.float().sigmoid().bfloat16()
    beta = beta.float().sigmoid().bfloat16()

    def submit(ctx, heads):
        return flash_kda_cp(q[:, :, :heads], k[:, :, :heads], v, g, beta, cp_context=ctx,
                            use_qk_l2norm_in_kernel=True).out

    one = submit(left, 6)
    full = submit(left, 24)
    two = submit(right, 6)
    again = submit(left, 6)
    assert torch.equal(one, again) and not torch.equal(one, full)
    if session.rank == 0:
        assert not torch.equal(one, two)
    torch.npu.synchronize()
    session.check_completion()


def external_beta(session):
    # With q=k=e_0 and v=1, zero effective beta keeps every state zero.
    # External 0.5 has the exact same effect as in-kernel sigmoid(0).
    for hv, t in ((24, 128), (32, 128), (24, 129), (32, 129), (48, 256), (64, 512)):
        ctx = build_flash_kda_cp_context(None, session=session, tokens_per_rank=t)
        q = torch.zeros(1, 8, t, 128, dtype=torch.bfloat16)
        q[..., 0] = 1
        v = torch.ones(1, hv, t, 128, dtype=q.dtype)
        beta = torch.zeros(1, hv, t, dtype=q.dtype)
        q, k, v, g, zero, half = [x.npu() for x in (q, q.clone(), v, v * -0.25, beta, beta + 0.5)]

        def run(b, **options):
            y = flash_kda_cp(q, k, v, g, b, layout="BNSD", cp_context=ctx, **options).out.cpu()
            session.check_completion()
            assert y.shape == (1, t, hv, 128) and torch.isfinite(y).all()
            return y

        initial = run(zero)
        midpoint = run(half)
        raw = run(zero, use_beta_sigmoid_in_kernel=True)
        again = run(zero)
        assert not torch.count_nonzero(initial) and torch.equal(initial, again)
        assert torch.count_nonzero(midpoint) == midpoint.numel() and torch.equal(midpoint, raw)


def partial_waves(session):
    # Non-integral paired or column waves, including a long packed tail.
    for hv, t in ((40, 10241), (56, 5121), (72, 5119), (88, 10239)):
        compare(session, 8, hv, t, "BNSD", False)
    n = 8192 * session.world_size
    compare(session, 8, 56, 8192, "BSND", True, boundaries=[0, 1, 8191, 8193, n - 63, n])


def segment_boundaries(session):
    # Cover odd complete chunks, short tails and both C1 window edges.
    for t in (1, 63, 64, 65, 127, 128, 129, 192, 5121, 10241):
        compare(session, 8, 32, t, "BNSD", False)
    # Same aligned local length, different boundaries. The interior
    # sequence crosses a rank and has different valid lengths on each PE.
    n = 256 * session.world_size
    for edges in ([0, 64, 320, n], [0, 1, 64, 129, 319, n], [0, 128, n]):
        compare(session, 8, 32, 256, "BSND", True, boundaries=edges)


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    group = dist.group.WORLD
    s = create_flash_kda_cp_session(cp_group=group, num_heads=128, strict_agree=True)
    try:
        invalid(s)
        external_beta(s)
        segment_boundaries(s)
        partial_waves(s)
        for _ in range(3):
            rebind(s)
        compare(s, 8, 32, 256, "BNSD", False)
        compare(s, 1, 24, 129, "BSND", True, "external")
        compare(s, 16, 128, 512, "TND", True)
        compare(s, 5, 40, 513, "NTD", False, "no_alpha")
        compare(s, 3, 24, 65, "NTD", True, "no_alpha")
        compare(s, 8, 64, 128, "BSND", False, "softplus")
    finally:
        s.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
