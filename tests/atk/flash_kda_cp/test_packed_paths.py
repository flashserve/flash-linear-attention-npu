# SPDX-License-Identifier: BSD-3-Clause
"""One worker per PE, using run_parallel.py's environment and a fresh directory.

Use 'exact' for legacy boundaries, 'long' for mixed chains, 'numeric' for FP64
and 'smoke' for six launches. Compare two directories of per-PE JSONL files
offline with 'compare BASE NEW'. This is a project check, not an ATK verdict.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys


MODES = ("plain", "final", "h", "recompute", "both", "full")
FORMATS = ("BNSD", "TND", "NTD", "BSND")
FP32 = {"gk", "q_rstd", "k_rstd", "beta_eff", "H0", "final_state"}


def cases(world, suite):
    from test_segments import boundaries
    if suite == "long":
        shapes = [(k, 2048, hv) for hv in (4, 16) for k in ("chain", "many", "split")]
    elif suite == "numeric" and world > 8:
        shapes = [("short", 8, 8)]
    else:
        shapes = [("one64", 130, 4), ("one65", 130, 4)]
        if suite == "exact":
            shapes.extend([("mix64", 0, 4), ("mix65", 0, 4), ("equal63", 0, 1)])
    for case, t, hv in shapes:
        for zig in (False, True):
            size = world * t
            if case.startswith(("mix", "equal")):
                edges, width = boundaries(world, int(case[-2:]), zig, case[:-2])
            else:
                width = t // (1 + zig)
                if case.startswith("one"):
                    # Exactly S segments on rank 0, also when the back half
                    # contributes one more segment of the spanning request.
                    edges = list(range(int(case[-2:]) - zig)) + [size]
                else:
                    count = {"short": 1, "chain": 17, "many": 65, "split": 17}[case]
                    edges = list(range(count + 1))
                    if case == "split":
                        edges.append(size // 2)
                    edges += list(range(size - count, size + 1))
                    assert case == "short" or width - count >= 512
            if suite == "smoke" and ((case == "one64") == zig):
                continue
            yield case, zig, width, hv, edges


def spans_for(edges, p, r, zig, width):
    shards = (r, 2*p-1-r) if zig else (r,)
    return [(j, max(i*width, a), min((i+1)*width, b)) for i in shards
            for j, (a, b) in enumerate(zip(edges, edges[1:])) if a < (i+1)*width and b > i*width]


def analytic(edges, spans, idx, hv, zig, vk, seeded):
    """q=k=e0, beta in {0,1}. A write replaces only state row zero.

    Compute last writes from global token numbers. Never allocate state
    for other ranks. Row 7 carries an unchanged nonsymmetric seed.
    """
    import torch

    limits = torch.tensor(edges)
    channels = torch.arange(hv)[None, :, None]*7 + torch.arange(128)

    def val(t):
        return ((t[:, None, None]*3 + channels) % 97 - 48).float()

    def read(j, stop):
        last = (stop-1).div(3, rounding_mode="floor")*3
        seed = val(j+17) if seeded else torch.zeros(len(j), hv, 128)
        seed[j % 3 == 1] = 0
        return torch.where((last >= limits[j])[:, None, None], val(last), seed)

    def state(items):
        j = torch.tensor([a for a, _ in items], dtype=torch.long)
        pos = torch.tensor([b for _, b in items], dtype=torch.long)
        x = torch.zeros(len(items), hv, 128, 128)
        x[:, :, 0] = read(j, pos)
        if seeded:
            x[:, :, 7] = val(j+23)
            x[j % 3 == 1, :, 7] = 0
        return x.transpose(-1, -2).contiguous() if vk else x

    t = len(idx)
    seq = torch.bucketize(idx, limits[1:], right=True)
    q = torch.zeros(t, max(1, hv//2), 128, dtype=torch.bfloat16)
    q[..., 0] = 1
    v = val(idx).bfloat16()
    beta = (idx % 3 == 0)[:, None].expand(t, hv).bfloat16().contiguous()
    starts = [(j, a) for j, a, _ in spans]
    tiles = [(j, u, min(b, u+64)) for j, a, b in spans for u in range(a, b, 64)]
    opts = {"scale": 1.}
    if seeded:
        local = [(j, a) for j, a in starts if a == edges[j]]
        seed = state(local)
        mask = torch.tensor([j % 3 != 1 for j, _ in local], dtype=torch.bool)
        seed[~mask] = float("nan")
        opts.update(initial_state=seed, has_initial_state=mask)
    # With e0 keys the unit lower matrix is identical across heads.
    aqk = torch.zeros(t, 64)
    akk = torch.zeros_like(aqk)
    w = torch.zeros(t, 128)
    offset = 0
    for _, a, b in tiles:
        n = b-a
        sl = slice(offset, offset+n)
        bb = beta[sl, 0].float()
        lower = torch.ones(n, n).tril()
        eye = torch.eye(n)
        inv = torch.linalg.solve_triangular(eye + lower.tril(-1)*bb[:, None], eye, upper=False)
        aqk[sl, :n] = lower
        akk[sl, :n] = inv
        w[sl, 0] = inv @ bb
        offset += n

    def cache(x):
        return x.bfloat16()[None, None].expand(1, hv, -1, -1)

    delta = (v.float() - read(seq, idx))*beta[..., None]
    gold = dict(out=read(seq, idx+1).bfloat16(), final_state=state([(j, b) for j, _, b in spans]),
                H0=state(starts if seeded or zig else starts[:1]), h=state([(j, a) for j, a, _ in tiles]).bfloat16(),
                aqk=cache(aqk), akk=cache(akk), w=cache(w), gk=torch.zeros(1, hv, t, 128),
                qg=cache(q[:, 0]), kg=cache(q[:, 0]), v_new=delta.transpose(0, 1)[None].bfloat16())
    return (q, q.clone(), v, torch.zeros_like(v), beta), opts, gold


def random_inputs(edges, spans, idx, width, hv, vk):
    """Same material, FP64 oracle and tolerances as test_cache.sample."""
    import torch
    from test_cache import oracle

    torch.manual_seed(4242 + width)
    n = edges[-1]
    q, k, v = [torch.randn(n, heads, 128).bfloat16() for heads in (2, 2, hv)]
    alpha = torch.randn(hv) * .35
    g, beta = torch.randn(n, hv, 128)-2.75, torch.randn(n, hv)
    bias = torch.randn(hv, 128) * .1
    seeds = torch.randn(len(edges)-1, hv, 128, 128)
    mask = torch.arange(len(edges)-1) % 3 != 0
    seeds[~mask] = float("nan")
    raw = q, k, v, g, beta
    gold = oracle(raw, edges, [(a, b) for _, a, b in spans], seeds, mask, True, True, vk, alpha, bias)
    opts = dict(initial_state=seeds.transpose(-1, -2).contiguous() if vk else seeds, has_initial_state=mask,
                A_log=alpha, dt_bias=bias, use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.,
                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
    return tuple(x[idx] for x in raw), opts, gold


def requested(mode, numeric):
    names = {"out"}
    if mode != "plain":
        names.add("final_state")
    if mode in ("h", "both", "full"):
        names.add("h")
    if mode in ("recompute", "both", "full"):
        names.update(("H0", "aqk", "akk"))
        if numeric:
            names.update(("q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff"))
    if mode == "full":
        names.update(("gk", "w", "qg", "kg", "v_new"))
    return names


def digest(x):
    import torch
    # A transposed empty VK seed keeps its strides even after contiguous().
    if not x.numel():
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def validate(result, gold, spans, info):
    import torch
    from test_cache import LIMITS

    numeric = info["suite"] == "numeric"
    fields = {name: x for name, x in result._asdict().items() if x is not None}
    want = requested(info["mode"], numeric)
    if set(fields) != want or len(result) != 16:
        torch.save({k: x.cpu() for k, x in fields.items()}, info["id"] + "_schema.pt")
        raise AssertionError((info["id"], set(fields) ^ want))
    records = {}
    for name, x in fields.items():
        got = x.cpu()
        expected = gold[name]
        if name == "out" and info["layout"].startswith("B"):
            expected = expected[None]
        kind = "exact"
        error = ""
        dtype = torch.float32 if name in FP32 else torch.bfloat16
        if x.shape != expected.shape or x.dtype != dtype or not x.is_contiguous():
            error = "contract"
        elif not torch.isfinite(got).all() or not torch.isfinite(expected).all():
            error = "nonfinite"
        elif not numeric:
            if not torch.equal(got, expected):
                error = "exact"
        elif name in LIMITS:
            kind = "tolerance"
            atol, rtol = LIMITS[name]
            if ((got.double()-expected).abs() > atol + rtol*expected.abs()).any():
                error = "tolerance"
        else:
            assert name in ("out", "H0", "final_state")
            kind = "diagnostic"
        if not error and name in ("aqk", "akk"):
            offset = 0
            for _, a, b in spans:
                for start in range(a, b, 64):
                    n = min(64, b-start)
                    if got[:, :, offset:offset+n, n:].count_nonzero():
                        error = "tail"
                    offset += n
        if error:
            torch.save(dict(actual=got, expected=expected), f"{info['id']}_{name}.pt")
            raise AssertionError((info["id"], name, error, x.shape, expected.shape))
        records[name] = dict(digest=digest(got), shape=list(got.shape), dtype=str(got.dtype), check=kind)
        if numeric:
            diff = (got.double()-expected).abs()
            records[name].update(max_abs=diff.max().item(),
                                 rel_l2=diff.norm().item()/max(expected.norm().item(), 1e-30))
    return records

def run(s, pe, stream, suite):
    """Run on an already-open session without changing its protocol."""
    import torch
    from test_extended import build_flash_kda_cp_context, flash_kda_cp

    p, r = s.world_size, s.rank
    modes = {"smoke": ("plain", "h", "full"), "numeric": ("plain", "h", "recompute", "both", "full")}
    numeric = suite == "numeric"
    sequence = 0
    barrier = s._lib.aclshmemx_barrier_all_on_stream
    barrier.argtypes = [ctypes.c_void_p]
    barrier.restype = None
    with Path(f"packed_{suite}_{pe}.jsonl").open("x", encoding="utf8") as log:
        for i, (case, zig, width, hv, edges) in enumerate(cases(p, suite)):
            part = "zigzag" if zig else "contiguous"
            spans = spans_for(edges, p, r, zig, width)
            ctx = build_flash_kda_cp_context(edges, session=s, partition_layout=part)
            m = ctx.metadata
            assert tuple(j for j, _, _ in spans) == m.local_seg_seq_ids
            assert tuple(b == edges[j+1] for j, _, b in spans) == m.local_seg_is_final
            assert tuple(b-a for _, a, b in spans) == tuple(b-a for a, b in zip(m.cu_seqlens, m.cu_seqlens[1:]))
            assert sum((b-a+63)//64 for _, a, b in spans) == m.num_chunks
            idx = torch.cat([torch.arange(a, b) for _, a, b in spans])
            assert len(idx) == width*(1+zig)
            if case.startswith(("one", "mix", "equal")):
                count = (1+zig) if case.startswith("one") and r else int(case[-2:])
                assert len(spans) == count
            vk = bool(i % 2) ^ bool((i//2) % 2)
            if numeric:
                raw, opts, gold = random_inputs(edges, spans, idx, width, hv, vk)
            else:
                raw, opts, gold = analytic(edges, spans, idx, hv, zig, vk, case in ("one64", "one65", "split"))
            material = [digest(x) for x in raw]
            material.extend(digest(x) for x in opts.values() if torch.is_tensor(x))
            checksum = hashlib.sha256(json.dumps([edges, material]).encode()).hexdigest()
            opts = {k: v.npu() if torch.is_tensor(v) else v for k, v in opts.items()}
            for j, mode in enumerate(modes.get(suite, MODES)):
                layout = FORMATS[(i+j) % len(FORMATS)]
                strided = mode == "both" and case in ("one65", "short", "split")
                args = []
                for x in raw:
                    if layout in ("BNSD", "NTD"):
                        x = x.transpose(0, 1)
                    if layout.startswith("B"):
                        x = x[None]
                    if strided:
                        x = torch.stack((torch.zeros_like(x), x), dim=-1).contiguous().npu()[..., 1]
                    else:
                        x = x.contiguous().npu()
                    args.append(x)
                args[0].requires_grad_(mode in ("recompute", "both", "full"))
                key = f"{suite}_{p}_{r}_{part}_{case}_{hv}_{mode}"
                info = dict(id=key, suite=suite, step=sequence, pe=pe, rank=r, cp=p, case=case, partition=part,
                            hv=hv, h=raw[0].shape[1], t=len(idx), mode=mode, layout=layout, vk=vk, strided=strided,
                            segments=len(spans), chunks=m.num_chunks, input_digest=checksum,
                            protocol=s._protocol, seeded="initial_state" in opts)
                torch.npu.synchronize()
                barrier(stream)
                y = flash_kda_cp(*args, cp_context=ctx, layout=layout, state_v_first=vk,
                                 output_final_state=mode != "plain", disable_recompute=mode == "full",
                                 return_intermediate_states=mode in ("h", "both"), **opts)
                torch.npu.synchronize()
                s.check_completion()
                info["fields"] = validate(y, gold, spans, info)
                line = json.dumps(info, separators=(",", ":"))
                log.write(line + "\n")
                log.flush()
                print("PACKED", line, flush=True)
                del y
                sequence += 1
            del gold, opts
    print("PACKED_OK", pe, suite, sequence, flush=True)


def compare(base, new):
    """Check coverage and metadata first. Digest changes are reported separately."""
    def read(folder):
        result = {}
        by_suite = {}
        for path in sorted(Path(folder).glob("packed_*.jsonl")):
            with path.open(encoding="utf8") as f:
                for line in f:
                    x = json.loads(line)
                    assert x["id"] not in result
                    assert set(x["fields"]) == requested(x["mode"], x["suite"] == "numeric")
                    result[x["id"]] = x
                    by_suite.setdefault((x["suite"], x["cp"]), set()).add((x["rank"], x["step"]))
        for (suite, p), entries in by_suite.items():
            count = {"smoke": 6, "exact": 60, "numeric": 20 if p <= 8 else 10, "long": 72}[suite]
            if entries != {(rank, i) for rank in range(p) for i in range(count)}:
                raise ValueError(f"incomplete {suite} CP{p}")
        return result

    a, b = read(base), read(new)
    if not a or a.keys() != b.keys():
        raise ValueError("empty or unequal records")
    total = same = 0
    for key, x in a.items():
        y = b[key]
        lhs, rhs = x.pop("fields"), y.pop("fields")
        if x != y or lhs.keys() != rhs.keys():
            raise ValueError(f"input or output schema mismatch: {key}")
        for name, u in lhs.items():
            v = rhs[name]
            if any(u[k] != v[k] for k in ("shape", "dtype", "check")):
                raise ValueError(f"output mismatch: {key} {name}")
            total += 1
            if u["digest"] == v["digest"]:
                same += 1
            else:
                print("DIGEST_DIFF", key, name, u["check"], u.get("rel_l2"), v.get("rel_l2"))
    print("PACKED_COMPARE", len(a), total, same, total-same)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("smoke", "exact", "long", "numeric", "compare"))
    parser.add_argument("dirs", nargs="*")
    parser.add_argument("--protocol", choices=("auto", "relay", "db", "mr"), default="auto")
    parser.add_argument("--quota", type=int, choices=(0, 20), default=0)
    opt = parser.parse_args()
    if not __debug__:
        parser.error("run without -O")
    if opt.suite == "compare":
        if len(opt.dirs) != 2:
            parser.error("use compare BASE NEW")
        return compare(*opt.dirs)
    if opt.dirs:
        parser.error("unexpected directories")
    if os.environ.get("CP_TEST_DIR"):
        sys.path.insert(0, os.environ["CP_TEST_DIR"])
    import torch
    from test_extended import FlashKdaCpSession
    from test_save_routes import configure

    pe, p, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    width = int(os.environ.get("LOCAL_WORLD_SIZE", min(16, p)))
    if (p % 2 or not 2 <= p <= 128 or not 1 <= width <= p or p % width or
            not 0 <= pe < p or not 0 <= local < width or (opt.protocol == "relay" and p > width)):
        parser.error("use equal-width nodes, even CP and one host for relay")
    torch.set_num_threads(1)
    torch.npu.set_device(local)
    log = Path.cwd() / f"shmem{pe}"
    log.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(log), SHMEM_LOG_LEVEL="WARN")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if opt.quota:
        rt = ctypes.CDLL("libascendcl.so")
        for k, v in enumerate((opt.quota, 2*opt.quota)):
            assert rt.aclrtSetStreamResLimit(stream, k, v) == 0
            actual = ctypes.c_uint32()
            assert rt.aclrtGetStreamResLimit(stream, k, ctypes.byref(actual)) == 0 and actual.value == v
    topology = tuple(i ^ 1 for i in range(p)), tuple(i//width for i in range(p))
    with FlashKdaCpSession(None, pe ^ 1, p, width, 128, None, False,
                           os.environ["BOOTSTRAP"], topology) as s:
        if opt.protocol != "auto":
            configure(s, {"relay": 1, "db": 2, "mr": 3}[opt.protocol])
        run(s, pe, stream, opt.suite)
    print("validated", pe, flush=True)


if __name__ == "__main__":
    main()

