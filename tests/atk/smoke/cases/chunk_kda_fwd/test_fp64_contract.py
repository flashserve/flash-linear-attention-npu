"""CPU regression for KDA golden publication, including the smoke dispatcher.

Run with official ATK installed; no NPU is needed. FLA_SMOKE_TEST_ROOT may point
to another smoke tree to run these same assertions against a baseline snapshot.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(os.getenv("FLA_SMOKE_TEST_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))
from cpu_dispatch import cpu_outputs, load_reference, tensors


def case_config(spec=None):
    return SimpleNamespace(
        id=0, name="fp64_regression", outputs=None, api_type="fla_smoke",
        expected_error_msg=None, inputs=[],
        get_input_data_config=lambda name: SimpleNamespace(range_values=json.dumps(spec)),
    )


def task(high, spec=None):
    return SimpleNamespace(case_config=case_config(spec), backend="cpu", name="cpu_golden",
                           device_id=0, is_benchmark_task=high, task_type=[], mssanitizer=False)


def load(op, filename):
    return load_reference(ROOT / "cases", {"op": op, "reference": filename})


def dispatch(op, module, api, data, high):
    return cpu_outputs(op, module, api.task_result.case_config, data, high, api.__call__)


def fingerprint(op, outputs):
    digest = hashlib.sha256()
    for x in tensors(outputs):
        digest.update(str(x.dtype).encode())
        digest.update(str(tuple(x.shape)).encode())
        # Clone into a flat canonical layout: contiguous() alone may retain
        # arbitrary strides on size-one axes, which dtype-view rejects.
        flat = x.detach().reshape(-1).clone(memory_format=torch.contiguous_format)
        digest.update(flat.view(torch.uint8).numpy().tobytes())
    print("LOW_OUTPUT_SHA256", op, digest.hexdigest(), flush=True)


def direct_values():
    gen = torch.Generator().manual_seed(20261212)
    def rand(shape):
        return (torch.randn(shape, generator=gen) * .17).bfloat16()
    return dict(q=rand((1, 4, 1, 128)), k=rand((1, 4, 1, 128)), v=rand((1, 4, 1, 128)),
                g=-torch.rand((1, 4, 1, 128), generator=gen) * .02,
                beta=torch.rand((1, 4, 1), generator=gen).bfloat16(), layout="BSND",
                chunk_size=64, scale=.123456789, epsilon=1e-6,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, safe_gate=False,
                lower_bound=-5., use_exp2=True, backward_mode="save",
                output_final_state=True, state_v_first=False)


class Fp64ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_golden(self, values):
        self.assertTrue(values)
        for x in values:
            self.assertEqual(x.dtype, torch.float64)
            self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(any(torch.any(x != x.float().double()).item() for x in values),
                        "golden lost its below-FP32 information")

    def test_forward_dispatch(self):
        op = "chunk_kda_fwd"
        module, cls = load(op, "executor_chunk_kda_fwd_v2.py")
        values = direct_values()
        base = sys.modules["executor_chunk_kda_fwd"]
        spec, cu, indices = base._derive_spec(values, "bf16", "fp32", "bf16", 0)
        spec.update({k: values[k] for k in ("epsilon", "use_qk_l2norm_in_kernel",
                     "use_beta_sigmoid_in_kernel", "allow_neg_eigval", "use_exp2")})
        actual = None
        for high in (False, True):
            api = cls(task(high))
            api.spec = spec
            api.inputs = base._direct_inputs(values, spec, cu, indices, high)
            actual = dispatch(op, module, api, None, high)
            if not high:
                fingerprint(op, actual)
            else:
                expected = tensors(module._forward_reference(api.inputs, spec, "truth_fp64"))
                self.assert_golden(actual)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_prepare_dispatch(self):
        op = "chunk_kda_fwd_prepare"
        module, cls = load(op, "executor_chunk_kda_fwd_prepare_arch22.py")
        data = SimpleNamespace(kwargs=direct_values())
        for high in (False, True):
            api = cls(task(high))
            actual = dispatch(op, module, api, data, high)
            if not high:
                fingerprint(op, actual)
            else:
                expected = tensors(module.run_cpu(api.spec, api.inputs, "truth_fp64"))
                self.assert_golden(actual)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_forward_finalize_dispatch_and_direct(self):
        op = "chunk_kda_fwd_finalize"
        module, cls = load(op, "executor_chunk_kda_fwd_finalize.py")
        gen = torch.Generator().manual_seed(20261212)
        def rand(shape):
            return torch.randn(shape, generator=gen).bfloat16()
        values = dict(qg_scaled=rand((1, 1, 4, 128)), aqk=rand((1, 1, 4, 64)),
                      v_new=rand((1, 1, 4, 128)), h=rand((1, 1, 1, 128, 128)),
                      output_layout="BNSD", state_v_first=False)
        data = SimpleNamespace(kwargs=values)
        for high in (False, True):
            api = cls(task(high))
            api.init_by_input_data(data)
            raw = api(data, True)
            actual = dispatch(op, module, api, data, high)
            if not high:
                fingerprint(op + "-direct", raw)
                fingerprint(op + "-dispatch", actual)
            else:
                self.assert_golden(raw)
                self.assert_golden(actual)
                expected = (values['qg_scaled'].double() @ values['h'][:, 0].double()
                            + values['aqk'][..., :4].double() @ values['v_new'].double())
                torch.testing.assert_close(raw[0], expected, rtol=0, atol=0)
                torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)

    def test_backward_prepare_dispatch(self):
        op = "chunk_kda_bwd_prepare"
        module, cls = load(op, "executor_chunk_kda_bwd_prepare_a3.py")
        # Cover dense and packed/head-major and token-major publication paths.
        for layout in ("BNSD", "BSND", "NTD", "TND"):
            packed = layout in ("NTD", "TND")
            spec = dict(case_id=0, seed=20261212, mode="varlen" if packed else "dense",
                        layout=layout, B=1, H=1, T=5, chunk_size=64, scale=.123456789,
                        state_v_first=False, seqlens=[5])
            data = SimpleNamespace(kwargs={})
            for high in (False, True):
                api = cls(task(high, spec))
                actual = dispatch(op, module, api, data, high)
                if not high:
                    fingerprint(op + "-" + layout, actual)
                else:
                    self.assert_golden(actual)
                    x = module._build_inputs(spec, torch.device('cpu'))
                    if layout in ("BSND", "TND"):
                        axes = (1, 0, 2) if packed else (0, 2, 1, 3)
                        x.update({n: x[n].permute(axes) for n in ('aqk', 'v_new', 'd_o')})
                    aq, v, do = [x[n].reshape(5, -1).double() for n in ('aqk', 'v_new', 'd_o')]
                    h = x['h'].reshape(128, 128).double()
                    expected = ((do @ v.T).tril() * spec['scale'], aq[:, :5].T @ do, do @ h.T)
                    torch.testing.assert_close(actual[0].reshape(5, 64)[:, :5], expected[0], rtol=0, atol=0)
                    for got, want in zip(actual[1:], expected[1:]):
                        torch.testing.assert_close(got.reshape(5, 128), want, rtol=0, atol=0)
                    self.assertTrue(torch.any(actual[1] != actual[1].bfloat16().double()))

    def test_backward_finalize_dispatch(self):
        op = "chunk_kda_bwd_finalize"
        module, cls = load(op, "executor_chunk_kda_bwd_finalize.py")
        for layout in ("BNSD", "BSND", "NTD", "TND"):
            packed = layout in ("NTD", "TND")
            spec = dict(case_id=0, seed=20261212, B=1, H=1, T=5, lengths=[5] if packed else None,
                        rank=3 if packed else 4, norm=False, beta_mode=1, beta_dtype="bf16",
                        gate_mode="normal", lower_bound=-1., scale=.123456789,
                        output_layout=layout, metadata="auto", expected_tiling_key=101)
            for high in (False, True):
                api = cls(task(high, spec))
                actual = dispatch(op, module, api, SimpleNamespace(kwargs={}), high)
                if not high:
                    fingerprint(op + "-" + layout, actual)
                else:
                    self.assert_golden(actual)
                    x, _, _ = module.build_inputs(spec, spec['seed'])
                    expected_dv = (x['beta'].double()[..., None]
                                   * (x['akk'][..., :5].double().transpose(-1, -2)
                                      @ x['dv_scan'].double()))
                    if layout in ("BSND", "TND"):
                        expected_dv = expected_dv.transpose(-3, -2).contiguous()
                    torch.testing.assert_close(actual[2], expected_dv, rtol=0, atol=0)
                    for got in actual[:3]:
                        self.assertTrue(torch.any(got != got.bfloat16().double()))

    def test_recurrent_dispatch(self):
        op = "recurrent_kda"
        module, cls = load(op, "executor_recurrent_kda.py")
        for initial in (False, True):
            # The no-initial-state path used to allocate a final FP32 state even
            # before _visible_outputs; both boundaries must be protected.
            spec = dict(case_id=0, seed=20261212, B=1, T=3, H=1, HV=1, K=128, V=128,
                        layout="BSND", scale=.123456789, gate_dtype="fp32", beta_dtype="bf16",
                        state_dtype="bf16", state_capacity=1, cu_mode="none", ssm_mode="none",
                        output_final_state=True, inplace_final_state=False,
                        initial_state_none=not initial, state_v_first=False)
            data = SimpleNamespace(kwargs={"case_spec": json.dumps(spec), "low_precision_marker": torch.zeros(1)})
            for high in (False, True):
                api = cls(task(high, spec))
                actual = dispatch(op, module, api, data, high)
                if not high:
                    fingerprint(op + "-" + str(initial), actual)
                else:
                    self.assert_golden(actual)
                    x = module.build_inputs(spec, torch.device('cpu'), True)
                    state = (x['initial_state'][0, 0].double().clone() if x['initial_state'] is not None
                             else torch.zeros((128, 128), dtype=torch.float64))
                    for t in range(3):
                        k, v = x['k'][0,t,0], x['v'][0,t,0]
                        state = x['g'][0,t,0].exp()[:, None] * state
                        state = state + k[:,None] * ((v - k @ state) * x['beta'][0,t,0])[None,:]
                    torch.testing.assert_close(actual[1][0, 0], state, rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
