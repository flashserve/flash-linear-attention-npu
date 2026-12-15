# Copyright (c) 2026 Tianjin University, Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Independent check for the A5 dense, multi-head-per-core ACLNN discrepancy.

Run after the unmodified full-head tests. This diagnostic reports its own
counts and never changes a pytest result. BSND output, head-major tensors
and the chunk states use different head axes.
"""

import json
from itertools import product

import torch

from test_chunk_kda_fwd import DIRECT, DTYPES, NAMES, ascendc, make_inputs


def per_group_reference(args, kwargs):
    q, k, v, g, beta = args
    hk, hv = q.shape[1], v.shape[1]
    ratio = hv // hk
    parts = []
    for head in range(hk):
        group = slice(head * ratio, (head + 1) * ratio)
        kw = dict(kwargs, initial_state=kwargs["initial_state"][:, group].contiguous())
        if kwargs["A_log"] is not None:
            kw["A_log"] = kwargs["A_log"][group]
        if kwargs["dt_bias"] is not None:
            kw["dt_bias"] = kwargs["dt_bias"].view(hv, 128)[group].flatten()
        parts.append(ascendc.chunk_kda_fwd(
            q[:, head:head + 1].contiguous(), k[:, head:head + 1].contiguous(),
            v[:, group].contiguous(), g[:, group].contiguous(), beta[:, group].contiguous(), **kw,
        ))
    assert all(len(row) == len(NAMES) for row in parts)
    return tuple(torch.cat(xs, dim=2 if i in (0, 10) else 1) for i, xs in enumerate(zip(*parts)))


def differences(actual, reference, tol=2e-2):
    assert len(actual) == len(reference) == len(NAMES)
    errors = {}
    for name, x, y in zip(NAMES, actual, reference):
        assert x.shape == y.shape and x.dtype == y.dtype, name
        assert torch.isfinite(x).all().item() and torch.isfinite(y).all().item(), name
        if not torch.allclose(x.float(), y.float(), atol=tol, rtol=tol):
            errors[name] = (x.float() - y.float()).abs().max().item()
    return errors


def diagnose(ratio, t, dtypes, gate, seed):
    args, kw = make_inputs(2, 2 * ratio, [t], "BNSD", dtypes, gate, seed, v_first=ratio % 2 == 0)
    reference = ascendc.chunk_kda_fwd(*args, **kw)
    direct = DIRECT(*args, **kw)
    errors = {"full": differences(direct, reference), "python_repeat": {}, "direct_repeat": {}}
    for _ in range(3):
        errors["python_repeat"].update(differences(ascendc.chunk_kda_fwd(*args, **kw), reference))
        errors["direct_repeat"].update(differences(DIRECT(*args, **kw), direct, tol=0))
    grouped = per_group_reference(args, kw)
    errors["direct_grouped"] = differences(direct, grouped)
    errors["python_grouped"] = differences(reference, grouped)
    print(json.dumps(dict(hv=ratio * 2, t=t, dtypes=str(dtypes), gate=gate, seed=seed, **errors)), flush=True)
    return errors


def main():
    cases = [(r, 128, dtypes, gate, 2028 + r)
             for r, dtypes, gate in product((15, 16), DTYPES, ("step", "softplus", "safe"))]
    cases.extend((16, t, DTYPES[0], "step", 2044) for t in (64, 128, 192, 256, 320, 512))
    results = [diagnose(*case) for case in cases]
    print("Cases", len(results))
    for key in results[0]:
        print(key, "mismatches", sum(bool(row[key]) for row in results))
    assert not any(row["direct_repeat"] or row["direct_grouped"] for row in results)


if __name__ == "__main__":
    main()
