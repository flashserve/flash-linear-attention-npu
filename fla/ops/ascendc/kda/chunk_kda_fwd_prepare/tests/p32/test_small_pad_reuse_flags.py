"""Compare the production padding dispatcher with the native V2 call on A2."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu
import fla_npu.ops.ascendc._stable as stable

native = stable._npu_chunk_kda_fwd_native


def load_dispatcher(path):
    spec = importlib.util.spec_from_file_location("candidate_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def signature(result):
    return [(None if x is None else
             (tuple(x.shape), str(x.dtype), x.detach().float().cpu()))
            for x in result]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--keys", type=int, nargs="+", default=(60, 100, 64, 128, 256))
    parser.add_argument("--layouts", nargs="+", choices=("BSND", "TND"),
                        default=("BSND", "TND"))
    parser.add_argument("--cases", nargs="+", help="optional named subset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    helper = load_dispatcher(args.helper)
    torch.manual_seed(20261201)
    results = []
    for kd in args.keys:
        for layout in args.layouts:
            if kd == 256 and layout == "TND":
                continue
            shape = (2, 129, 2) if layout == "BSND" else (129, 2)
            cu = [0, 1, 64, 129] if layout == "TND" else None
            sequences = len(cu)-1 if cu else shape[0]
            q = torch.randn((*shape, kd), dtype=torch.bfloat16).npu()
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            g = torch.full(q.shape, -0.02, dtype=torch.float32, device=q.device)
            beta = torch.full(shape, 0.25, dtype=torch.float32, device=q.device)
            h0 = torch.randn((sequences, 2, kd, kd), dtype=torch.float32,
                             device=q.device) * 0.05
            base = dict(layout=layout, cu_seqlens=cu, initial_state=h0,
                        output_final_state=True, disable_recompute=True,
                        use_qk_l2norm_in_kernel=True, use_exp2=False)
            cases = [("base", {}), ("scale_zero", {"scale": 0.0}),
                     ("scale_custom", {"scale": 0.37}),
                     ("epsilon_custom", {"epsilon": 1e-5}),
                     ("norm_off", {"use_qk_l2norm_in_kernel": False}),
                     ("exp2", {"use_exp2": True}),
                     ("exp2_default_none", {"use_exp2": None}),
                     ("safe_gate", {"safe_gate": True}),
                     ("raw_plain", {"use_gate_in_kernel": True}),
                     ("raw_safe", {"use_gate_in_kernel": True,
                                   "safe_gate": True, "lower_bound": -5.0,
                                   "A_log": torch.zeros(2, dtype=torch.float32,
                                                        device=q.device),
                                   "dt_bias": torch.zeros(2*kd, dtype=torch.float32,
                                                          device=q.device)}),
                     ("raw_no_bias", {"use_gate_in_kernel": True,
                                      "safe_gate": True,
                                      "A_log": torch.zeros(2, dtype=torch.float32,
                                                           device=q.device)}),
                     ("beta_sigmoid", {"use_beta_sigmoid_in_kernel": True}),
                     ("beta_twice", {"use_beta_sigmoid_in_kernel": True,
                                     "allow_neg_eigval": True}),
                     ("state_v_first", {"state_v_first": True,
                                        "initial_state": h0.transpose(-1,-2).contiguous()}),
                     ("no_h0", {"initial_state": None}),
                     ("no_ht", {"output_final_state": False}),
                     ("intermediates", {"return_intermediate_states": True}),
                     ("recompute", {"disable_recompute": False})]
            if kd == 256:
                cases = cases[:1]
            if args.cases is not None:
                cases = [(name, updates) for name, updates in cases
                         if name in args.cases]
            for name, updates in cases:
                options = {**base, **{k: v for k, v in updates.items() if k != "scale"}}
                scale = updates.get("scale", kd ** -0.5)
                selected = helper.eligible(q, k, v, g, beta, scale,
                                           chunk_size=64, **options)
                outcomes = []
                for fn in (native, stable.npu_chunk_kda_fwd):
                    call_options = dict(options)
                    if call_options["initial_state"] is not None:
                        call_options["initial_state"] = call_options["initial_state"].clone()
                    try:
                        with torch.no_grad():
                            value = fn(q, k, v, g, beta, scale, 64, **call_options)
                            torch.npu.synchronize()
                        outcomes.append(("ok", signature(value)))
                    except Exception as exc:
                        message = str(exc)
                        outcomes.append((
                            "error", type(exc).__name__,
                            message.split("Error message:")[0],
                            message.partition("Reason:")[2].splitlines()[0]
                            if "Reason:" in message else ""))
                if outcomes[0][0] != outcomes[1][0]:
                    raise AssertionError((kd, layout, name, outcomes[0][0], outcomes[1][0]))
                if outcomes[0][0] == "error":
                    if outcomes[0][1:] != outcomes[1][1:]:
                        raise AssertionError((kd, layout, name, outcomes))
                    status = "same_rejection"
                else:
                    max_abs = 0.0
                    nonfinite = 0
                    for left, right in zip(outcomes[0][1], outcomes[1][1]):
                        if left is None or right is None:
                            assert left is right
                        else:
                            assert left[:2] == right[:2], (kd, layout, name)
                            for fn in (torch.isnan, torch.isposinf, torch.isneginf):
                                assert torch.equal(fn(left[2]), fn(right[2])), (kd, layout, name)
                            finite = torch.isfinite(left[2])
                            nonfinite += int((~finite).sum())
                            if bool(finite.any()):
                                lfin, rfin = left[2][finite], right[2][finite]
                                max_abs = max(max_abs, float((lfin - rfin).abs().max()))
                                torch.testing.assert_close(lfin, rfin,
                                                           atol=0.005, rtol=0.005)
                    if selected:
                        assert nonfinite == 0, (kd, layout, name, nonfinite)
                    status = "pass"
                results.append(dict(kd=kd, layout=layout, case=name,
                                    eligible=selected, status=status,
                                    max_abs=max_abs if status == "pass" else None,
                                    nonfinite=nonfinite if status == "pass" else None))
                print(results[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
