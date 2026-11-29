#!/usr/bin/env python3
"""NumPy KDA forward checkpoints and fused-backward formulas.

This is an independent float64 reference for the saved-cache, dense, K-first
path.  It deliberately does not use the ABI-only zero placeholders in the
reference repository's ATK scripts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LN2 = np.log(2.0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(q, k, v, beta, raw_g, a_log, dt_bias, *, chunk, scale,
            lower_bound=-5.0):
    """Return output and all saved caches needed by the fused backward."""
    t, kdim = q.shape
    assert k.shape == q.shape and v.shape == (t, v.shape[1])
    assert raw_g.shape == q.shape and beta.shape == (t,)
    assert t % chunk == 0
    a = np.exp(a_log)
    h = np.zeros((kdim, v.shape[1]), dtype=np.float64)
    outputs, caches = [], []
    for begin in range(0, t, chunk):
        end = begin + chunk
        qc, kc, vc = q[begin:end], k[begin:end], v[begin:end]
        bc, rc = beta[begin:end], raw_g[begin:end]
        x = rc + dt_bias
        gamma = lower_bound * sigmoid(a * x)
        gk = np.cumsum(gamma, axis=0) / LN2
        e = np.exp2(gk)
        e_last = np.exp2(gk[-1])
        kg = kc * np.exp2(gk[-1] - gk)
        qg = qc * e

        raw_kk = (kc[:, None, :] * kc[None, :, :] *
                  np.exp2(gk[:, None, :] - gk[None, :, :])).sum(axis=2)
        raw_qk = (qc[:, None, :] * kc[None, :, :] *
                  np.exp2(gk[:, None, :] - gk[None, :, :])).sum(axis=2)
        lower = np.eye(chunk) + np.tril(bc[:, None] * raw_kk, -1)
        akk = np.linalg.inv(lower)
        # Aqk is the saved, scaled causal score (without a right-hand Akk).
        # dAqk in backward is the gradient before this scale, matching
        # chunk_kda_bwd_prepare's contract.
        aqk = scale * np.tril(raw_qk, 0)
        k_beta_g = bc[:, None] * kc * e
        w = akk @ k_beta_g
        u = akk @ (bc[:, None] * vc)
        v_new = u - w @ h
        out = scale * qg @ h + aqk @ v_new
        caches.append(dict(q=qc, k=kc, v=vc, beta=bc, raw_g=rc, x=x,
                           gk=gk, aqk=aqk, akk=akk, qg=qg, kg=kg,
                           w=w, u=u, v_new=v_new, h=h.copy()))
        outputs.append(out)
        h = e_last[:, None] * h + kg.T @ v_new
    return np.concatenate(outputs, axis=0), caches, h


def backward(do, caches, a_log, dt_bias, *, scale, lower_bound=-5.0):
    """Evaluate Prepare -> reverse scan -> WY/Intra -> GatePost."""
    a = np.exp(a_log)
    t = sum(c['q'].shape[0] for c in caches)
    kdim, vdim = caches[-1]['h'].shape
    grads = {name: np.zeros((t, kdim), dtype=np.float64)
             for name in ('dq', 'dk', 'dg')}
    grads.update(dv=np.zeros((t, vdim)), db=np.zeros(t),
                 dA=np.zeros(()), dbias=np.zeros(kdim))
    d_state = np.zeros((kdim, vdim), dtype=np.float64)
    offset = t
    for c in reversed(caches):
        m = c['q'].shape[0]
        offset -= m
        q, k, v, beta = c['q'], c['k'], c['v'], c['beta']
        gk, aqk, akk = c['gk'], c['aqk'], c['akk']
        qg, kg, w, y, h = c['qg'], c['kg'], c['w'], c['v_new'], c['h']
        doc = do[offset:offset + m]
        e = np.exp2(gk)
        e_last = np.exp2(gk[-1])
        k_e = k * e

        # Prepare. Aqk is scaled in the forward checkpoint, while d_aqk is
        # the gradient with respect to the unscaled causal score product.
        d_aqk = scale * np.tril(doc @ y.T, 0)
        dv0 = aqk.T @ doc
        dq_raw = doc @ h.T

        # One local step of the reverse state scan.
        dh = d_state
        dv_scan = dv0 + kg @ dh
        d_state = (e_last[:, None] * d_state + scale * qg.T @ doc
                   - w.T @ dv_scan)

        # WY/base Finalize.
        dq_base = scale * dq_raw * e
        dk_state = (y @ dh.T) * np.exp2(gk[-1] - gk)
        d_vb = akk.T @ dv_scan
        dv = beta[:, None] * d_vb
        db_base = np.sum(d_vb * v, axis=1)
        d_w0 = dv_scan @ h.T
        z_v = dv_scan @ v.T
        z_w = d_w0 @ k_e.T
        z_b = (z_v - z_w) * beta[None, :]
        d_kgb0 = akk.T @ d_w0
        dk_base = dk_state - beta[:, None] * d_kgb0 * e
        db_base -= np.sum(d_kgb0 * k_e, axis=1)
        dg_base = q * dq_base - k * dk_state - beta[:, None] * d_kgb0 * k_e
        # kg depends on both -g_i and +g_last. Account for the latter as a
        # reduction onto the final row before the reverse cumulative scan.
        dg_base[-1] += np.sum(k * dk_state, axis=0)
        # The final cumulative gate also scales the carried forward state.
        # dg_base is expressed in the natural-log domain; the subsequent
        # SafeSigmoid backward therefore needs no extra 1/ln(2) factor.
        dg_base[-1] += e_last * np.sum(h * dh, axis=1)
        tza = z_b @ akk.T
        d_akk = -np.tril(akk.T @ tza, -1)

        # Intra causal correction. The explicit loops are intentional: this
        # small reference favors a direct transcription over implementation
        # cleverness and is also used for tiny finite-difference tests.
        x_intra = np.zeros_like(q)
        y_intra = np.zeros_like(k)
        z_intra = np.zeros_like(k)
        for i in range(m):
            for j in range(i):
                decay = np.exp2(gk[i] - gk[j])
                x_intra[i] += d_aqk[i, j] * k[j] * decay
                y_intra[i] += d_akk[i, j] * k[j] * decay
            for j in range(i + 1, m):
                decay = np.exp2(gk[j] - gk[i])
                z_intra[i] += ((d_aqk[j, i] * q[j]
                                + d_akk[j, i] * beta[j] * k[j]) * decay)
        diagonal = np.diag(d_aqk)[:, None]
        dq = dq_base + x_intra + diagonal * k
        dk = dk_base + beta[:, None] * y_intra + z_intra + diagonal * q
        db = db_base + np.sum(k * y_intra, axis=1)
        dg_pre = (dg_base + q * x_intra
                  + k * (beta[:, None] * y_intra - z_intra))

        # Reverse cumulative gate derivative and SafeSigmoid backward.
        u = np.cumsum(dg_pre[::-1], axis=0)[::-1]
        s = sigmoid(a * c['x'])
        dg = lower_bound * a * s * (1.0 - s) * u
        grads['dq'][offset:offset + m] = dq
        grads['dk'][offset:offset + m] = dk
        grads['dv'][offset:offset + m] = dv
        grads['db'][offset:offset + m] = db
        grads['dg'][offset:offset + m] = dg
        grads['dA'] += np.sum(c['x'] * dg)
        grads['dbias'] += np.sum(dg, axis=0)
    return grads


def projected_gradient(grads, directions):
    return sum(float(np.sum(grads[name] * direction))
               for name, direction in directions.items())


def check(seed=7, chunk=4, chunks=2, kdim=4, vdim=4, epsilon=1e-6):
    rng = np.random.default_rng(seed)
    t = chunk * chunks
    values = dict(
        q=rng.normal(scale=0.2, size=(t, kdim)),
        k=rng.normal(scale=0.2, size=(t, kdim)),
        v=rng.normal(scale=0.2, size=(t, vdim)),
        beta=rng.normal(scale=0.1, size=t),
        raw_g=rng.normal(scale=0.1, size=(t, kdim)),
        a_log=np.array(-0.3),
        dt_bias=rng.normal(scale=0.1, size=kdim),
    )
    directions = {name: rng.normal(size=value.shape)
                  for name, value in values.items()}
    do = rng.normal(scale=0.2, size=(t, vdim))
    scale = kdim ** -0.5

    def loss(inputs):
        out, _, _ = forward(inputs['q'], inputs['k'], inputs['v'],
                            inputs['beta'], inputs['raw_g'], inputs['a_log'],
                            inputs['dt_bias'], chunk=chunk, scale=scale)
        return float(np.sum(out * do))

    out, caches, _ = forward(**values, chunk=chunk, scale=scale)
    analytic = backward(do, caches, values['a_log'], values['dt_bias'],
                        scale=scale)
    names = dict(q='dq', k='dk', v='dv', beta='db', raw_g='dg',
                 a_log='dA', dt_bias='dbias')
    analytic_projection = projected_gradient(
        analytic, {names[name]: direction for name, direction in directions.items()})
    plus = {name: value + epsilon * directions[name]
            for name, value in values.items()}
    minus = {name: value - epsilon * directions[name]
             for name, value in values.items()}
    numerical_projection = (loss(plus) - loss(minus)) / (2.0 * epsilon)
    per_input = {}
    for name in values:
        plus_one = dict(values)
        minus_one = dict(values)
        plus_one[name] = values[name] + epsilon * directions[name]
        minus_one[name] = values[name] - epsilon * directions[name]
        numeric = (loss(plus_one) - loss(minus_one)) / (2.0 * epsilon)
        analytic_one = float(np.sum(analytic[names[name]] * directions[name]))
        per_input[name] = dict(analytic=analytic_one, finite_difference=numeric,
                               absolute_error=abs(analytic_one - numeric))
    error = abs(analytic_projection - numerical_projection)
    numeric_dg = np.zeros_like(values['raw_g'])
    for index in np.ndindex(values['raw_g'].shape):
        plus_one = dict(values)
        minus_one = dict(values)
        plus_one['raw_g'] = values['raw_g'].copy()
        minus_one['raw_g'] = values['raw_g'].copy()
        plus_one['raw_g'][index] += epsilon
        minus_one['raw_g'][index] -= epsilon
        numeric_dg[index] = (loss(plus_one) - loss(minus_one)) / (2.0 * epsilon)
    tolerance = 2e-7 * max(1.0, abs(numerical_projection))
    result = dict(status='PASS' if error <= tolerance else 'FAIL',
                  analytic_projection=analytic_projection,
                  finite_difference_projection=numerical_projection,
                  absolute_error=error, tolerance=tolerance,
                  per_input=per_input,
                  analytic_dg=analytic['dg'].tolist(),
                  finite_difference_dg=numeric_dg.tolist(),
                  seed=seed, tokens=t, chunk=chunk, chunks=chunks,
                  k=kdim, v=vdim, epsilon=epsilon,
                  output_norm=float(np.linalg.norm(out)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check()
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
