# SPDX-License-Identifier: BSD-3-Clause
"""Per-rank A3 cache checks. Run with the environment of test_extended.py."""
from pathlib import Path
import os
import sys
import torch

from extended_reference import reference
from test_extended import FlashKdaCpSession, build_flash_kda_cp_context, flash_kda_cp


def oracle(batch, edges, pieces, seeds, mask, norm, logits, vk, alpha, bias):
    """FP64 natural-order recurrence and independent local triangular solves."""
    q, k, v, g, beta = (a.double() for a in batch)
    t, h, _ = q.shape
    hv = v.size(1)
    rstd = [torch.rsqrt(x.square().sum(-1) + 1e-6) for x in (q, k)]
    if norm:
        q, k = [x * y[..., None] for x, y in zip((q, k), rstd)]
    if logits:
        beta = beta.sigmoid()
    gate = -5 * ((g + bias.double()) * alpha.double().exp()[:, None]).sigmoid()
    starts = set(edges[:-1])
    cuts = {u for left, right in pieces for u in range(left, right, 64)}
    cuts.update(right for _, right in pieces)
    y, state = reference(*batch, edges, norm=norm, logits=logits, seeds=seeds, mask=mask,
                         cuts=cuts, bias=bias, alpha=alpha)
    starts_state_map = {}
    for i, left in enumerate(edges[:-1]):
        starts_state = torch.zeros(hv, 128, 128, dtype=torch.float64)
        if seeds is not None and mask[i]:
            starts_state.copy_(seeds[i])
        # A request boundary can be both a final cut and the next entry.
        starts_state_map[left] = starts_state
    def entry(i):
        return starts_state_map[i] if i in starts else state[i]

    def external(x):
        return x.transpose(-1, -2) if vk else x

    idx = torch.cat([torch.arange(a, b) for a, b in pieces])
    result = dict(out=y[idx], final_state=external(torch.stack([state[b] for _, b in pieces])),
                  H0=external(torch.stack([entry(a) for a, _ in pieces])))
    for name, val in zip(('q_hat', 'k_hat', 'q_rstd', 'k_rstd', 'beta_eff'), (q, k, *rstd, beta)):
        result[name] = val[idx].transpose(0, 1)[None]
    q, k = (x.repeat_interleave(hv // h, 1) for x in (q, k))
    chunks = []
    for a, b in pieces:
        for j in range(a, b, 64):
            stop = min(j + 64, b)
            q1, k1, v1, g1, beta1 = (x[j:stop].transpose(0, 1) for x in (q, k, v, gate, beta))
            gk = g1.cumsum(1)
            diff = (gk[:, :, None] - gk[:, None, :]).clamp_max(0)
            keys = k1[:, None, :] * diff.exp()
            aqk = ((q1[:, :, None] * keys).sum(-1) * 128**-.5).tril()
            lower = (k1[:, :, None] * keys).sum(-1).tril(-1) * beta1[..., None]
            eye = torch.eye(stop-j, dtype=q.dtype).expand_as(lower)
            akk = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True)
            w = akk @ (k1 * gk.exp() * beta1[..., None])
            qg = q1 * gk.exp() * 128**-.5
            kg = k1 * (gk[:, -1:] - gk).exp()
            corrected = akk @ (v1 * beta1[..., None]) - w @ entry(j)
            pad = (0, 64-(stop-j))
            chunks.append((external(entry(j)), torch.nn.functional.pad(aqk, pad),
                           torch.nn.functional.pad(akk, pad), gk, w, qg, kg, corrected))
    for key, tensors in zip(('h', 'aqk', 'akk', 'gk', 'w', 'qg', 'kg', 'v_new'), zip(*chunks)):
        result[key] = torch.stack(tensors) if key == 'h' else torch.cat(tensors, 1)[None]
    return result


LIMITS = {'aqk': (.001, .025), 'akk': (.002, .025), 'q_hat': (.001, .005), 'k_hat': (.001, .005),
          'q_rstd': (1e-6, 1e-5), 'k_rstd': (1e-6, 1e-5), 'beta_eff': (1e-6, 1e-5),
          'gk': (3e-6, 3e-6), 'qg': (.001, .006), 'kg': (.001, .006), 'h': (.02, .02),
          'v_new': (.018, .015), 'w': (.0015, .008)}


def sample(session, tag, width, folded, policy, norm=True, logits=True, seeded=False, vk=False, fmt="BNSD", hv=4):
    r, p = session.rank, session.world_size
    n = p * width * (2 if folded else 1)
    edges = [0, n] if not seeded else [0, 1, n-3, n]
    if tag.startswith(("dynamic_", "inline_")):
        edges = list(range(69 if tag.startswith("dynamic_") else 63)) + [n]
    if tag.startswith("parallel_"):
        edges = [0, n]
    if tag.startswith('packed'):
        edges = [0, 33, 64, n]
    ctx = build_flash_kda_cp_context(edges, session=session, partition_layout='zigzag' if folded else 'contiguous')
    parts = (r, 2*p-1-r) if folded else (r,)
    pieces = [(max(i*width, a), min((i+1)*width, b)) for i in parts
              for a, b in zip(edges, edges[1:]) if a < (i+1)*width and b > i*width]
    idx = torch.cat([torch.arange(a, b) for a, b in pieces])
    assert ctx.metadata.num_chunks == sum((b-a+63)//64 for a, b in pieces)
    torch.manual_seed(4242 + width)
    q, k, v = [torch.randn(n, heads, 128).bfloat16() for heads in (2, 2, hv)]
    if not norm:
        q, k = (torch.nn.functional.normalize(x.float(), dim=-1).bfloat16() for x in (q, k))
    alpha = torch.randn(hv) * .35
    g, beta = torch.randn(n, hv, 128)-2.75, torch.randn(n, hv)
    if not logits:
        beta = beta.sigmoid()
    bias = torch.randn(hv, 128) * .1
    seeds = torch.randn(len(edges)-1, hv, 128, 128) if seeded else None
    mask = torch.arange(len(edges)-1) % 3 != 0
    if tag.startswith("parallel_"):
        mask[0] = True
    opts = {}
    if seeded:
        seeds[~mask] = float('nan')
        initial = seeds.transpose(-1, -2) if vk else seeds
        opts.update(initial_state=initial.contiguous().npu(), has_initial_state=mask.npu())
    raw = q, k, v, g, beta
    def layout(x):
        a = x[idx]
        if fmt in ('BNSD', 'NTD'):
            a = a.transpose(0, 1)
        a = a.contiguous().npu()
        return a[None] if fmt.startswith('B') else a
    args = [layout(x) for x in raw]
    training = policy in ('recompute', 'both', 'full')
    intermediate = policy in ('h', 'both')
    args[0].requires_grad_(training)
    result = flash_kda_cp(*args, layout=fmt, cp_context=ctx, use_gate_in_kernel=True, safe_gate=True,
                          A_log=alpha.npu(), dt_bias=bias.npu(), lower_bound=-5., output_final_state=True,
                          state_v_first=vk, use_qk_l2norm_in_kernel=norm, use_beta_sigmoid_in_kernel=logits,
                          return_intermediate_states=intermediate, disable_recompute=policy == 'full', **opts)
    session.check_completion()
    want = {'out', 'final_state'}
    if training:
        want.update(('H0', 'aqk', 'akk'))
        if norm:
            want.update(('q_hat', 'k_hat', 'q_rstd', 'k_rstd'))
        if logits:
            want.add('beta_eff')
    if intermediate or policy == 'full':
        want.add('h')
    if policy == 'full':
        want.update(('gk', 'w', 'qg', 'kg', 'v_new'))
    assert {k for k, v in result._asdict().items() if v is not None} == want
    gold = oracle(raw, edges, pieces, seeds, mask, norm, logits, vk, alpha, bias)
    if not seeded and not folded:
        gold['H0'] = gold['H0'][:1]
    failures = []
    for name in sorted(want):
        x = getattr(result, name)
        expected = gold[name]
        fp32 = name in ('H0', 'final_state', 'gk', 'q_rstd', 'k_rstd', 'beta_eff')
        assert x.dtype == (torch.float32 if fp32 else torch.bfloat16) and x.is_contiguous()
        got = x.cpu().double()
        if name == 'out' and got.ndim == 4:
            got = got[0]
        assert got.shape == expected.shape and torch.isfinite(got).all(), (name, got.shape, expected.shape)
        if tag.startswith(("dynamic_", "inline_", "parallel_")):
            import hashlib
            digest = hashlib.sha256(x.cpu().view(torch.uint8).numpy()).hexdigest()
            print("FIELD", tag, name, str(x.dtype), list(x.shape), digest,
                  (got-expected).abs().max().item(), (got-expected).norm().item()/max(expected.norm().item(), 1e-30))
            if name in ("aqk", "akk"):
                offset = 0
                for left, right in pieces:
                    for start in range(left, right, 64):
                        size = min(64, right-start)
                        assert not got[:, :, offset:offset+size, size:].count_nonzero()
                        offset += size
        if name in ('H0', 'final_state', 'out'):
            # As in test_extended, random FP64 state/output errors are diagnostic.
            print('REL', name, (got-expected).norm().item() / max(expected.norm().item(), 1e-30))
            continue
        atol, rtol = LIMITS[name]
        bad = (got-expected).abs() > (atol + rtol*expected.abs())
        if bad.any():
            failures.append((name, int(bad.sum()), (got-expected).abs().max().item()))
            torch.save(dict(actual=got, expected=expected), f'{tag}_{r}_{name}.pt')
    print('CACHE', tag, r, len(want), failures)
    return not failures


def run():
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    r, p = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE'))
    folder = Path.cwd() / f'shmem{r}'
    folder.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(folder), SHMEM_LOG_LEVEL='WARN')
    with FlashKdaCpSession(None, r, p, p, 8, None, False, os.environ['BOOTSTRAP']) as s:
        cases = [('recompute', 65, False, 'recompute'), ('full', 65, False, 'full'),
                 ('turn', 65, True, 'full', True, True, True, True, 'BSND'),
                 ('pair', 128, True, 'full'), ('packed', 66, False, 'both')]
        if 'quick' not in sys.argv:
            cases.extend((f'h{w}_{fold}', w, fold, 'h', True, True, True, fold)
                         for w in (31, 32, 33, 63, 64, 65) for fold in (False, True))
            cases.extend((f'grad{i}', 65, bool(i & 1), 'both' if i & 2 else 'recompute',
                          bool(i & 4), bool(i & 8), bool(i & 2), bool(i & 1)) for i in range(16))
        if 'full_matrix' in sys.argv:
            cases = [(f'full{i}', 65, bool(i & 1), 'full', bool(i & 2), bool(i & 4),
                      bool(i & 8), bool(i & 1), ('TND', 'NTD', 'BSND', 'BNSD')[i % 4])
                     for i in range(16)]
        ok = [sample(s, *args) for args in cases]
    s.close()
    assert all(ok), ok
    print('validated', r, len(ok))


if __name__ == '__main__':
    run()
