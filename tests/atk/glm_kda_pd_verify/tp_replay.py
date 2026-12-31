"""Exercise the patched model's projection and routing methods with eight HCCL ranks."""

import argparse
import ast
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import causal_conv1d_update, npu_glm_kda_pd_verify


def model_methods(model_dir, metadata):
    # Load the exact deployment methods from an applied checkout. The lightweight
    # harness supplies the vLLM group, metadata, connector callbacks and weights.
    env = {
        "torch": torch,
        "dist": dist,
        "F": F,
        "_EXTRA_CTX": SimpleNamespace(max_tokens_across_dp=192),
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={"kda": metadata}),
        "wait_for_kv_layer_from_connector": lambda prefix: None,
        "record_attention_compute_start": lambda: None,
        "maybe_save_kv_layer_to_connector": lambda prefix, handles: None,
    }
    nodes = []
    for filename, classes in (
        (
            "kda_input_projection_tp.py",
            {"KDAInputProjectionTPLayout", "KDAInputProjectionTP"},
        ),
        ("kda.py", {"Glm5NextLinearAttention"}),
    ):
        tree = ast.parse((model_dir / filename).read_text())
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name in classes:
                if cls.name == "Glm5NextLinearAttention":
                    nodes.extend(
                        n
                        for n in cls.body
                        if getattr(n, "name", None) in {"_forward", "_pd_verify"}
                    )
                else:
                    nodes.append(cls)
    import __future__

    exec(  # noqa: S102 -- the caller supplies their patched vLLM source checkout.
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            "<glm5next-test>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        env,
    )
    return env


@torch.inference_mode()
def run(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 8
    torch.manual_seed(24276 + rank)
    ref = importlib.import_module(args.reference)
    opts = {"dtype": torch.bfloat16, "device": f"npu:{rank}"}

    def rand(*shape):
        return torch.randn(*shape, **opts).mul_(0.125)

    def linear(outputs, inputs):
        w = rand(outputs, inputs).mul_(inputs**-0.5)
        return lambda x: (F.linear(x, w),)

    def gather(x, dim=0):
        dest = torch.empty((8 * x.shape[0], x.shape[1]), **opts)
        dist.all_gather_into_tensor(dest, x)
        return dest

    n = 6 if rank % 2 == 0 else 3
    hidden = rand(n, 4096)
    starts = torch.tensor([0, n], device=hidden.device, dtype=torch.int32)
    pages = torch.tensor([1], device=hidden.device, dtype=torch.int32)
    accepted = torch.ones_like(pages)
    conv = SimpleNamespace(
        query_start_loc=starts, cache_indices=pages, num_accepted_tokens=accepted
    )
    meta = SimpleNamespace(
        num_spec_decodes=1,
        num_decodes=0,
        num_prefills=0,
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv),
    )
    env = model_methods(args.model_checkout / "vllm_ascend/models/glm5next", meta)
    group = SimpleNamespace(
        world_size=8,
        rank_in_group=rank,
        device_group=dist.group.WORLD,
        all_gather=gather,
    )
    initial, state = rand(4, 8, 24576), rand(4, 64, 128, 128)
    history = initial.clone()
    records = SimpleNamespace(
        correction=rand(1, 64, 6, 128).float(),
        key_gate=rand(1, 64, 6, 256),
        decay_cache=rand(1, 64, 6, 128),
        normalized_key_cache=rand(1, 64, 6, 128),
    )
    layer = SimpleNamespace(
        prefix="kda",
        _verify_conv_weight=None,
        num_heads=64,
        _conv_state_dim_first=False,
        _merged_conv_weight=rand(4, 24576),
        _pd_norm_weight=rand(128).float(),
        projection_tp=env["KDAInputProjectionTP"](group, 64, 128),
        kda_lower_bound=-5.0,
        _pd_verify_op=npu_glm_kda_pd_verify,
        A_log=rand(64).float(),
        dt_bias=rand(8192).float(),
        o_norm=SimpleNamespace(eps=1e-6),
        in_proj_qkvbfg_a=linear(3336, 4096),
        f_b_proj=linear(8192, 128),
        g_b_proj=linear(8192, 128),
        o_proj=linear(4096, 8192),
        kv_cache=(history, state),
        recoverssm_records=records,
    )
    layer._pd_verify = env["_pd_verify"].__get__(layer)

    def forward():
        return env["_forward"](layer, hidden, None)

    def expected(length):
        qkv, g, beta, gate = layer.projection_tp.project(layer, hidden)
        x = torch.zeros_like(qkv[:length])
        causal_conv1d_update(
            qkv[:length],
            initial.clone(),
            layer._merged_conv_weight,
            activation="silu",
            conv_state_indices=pages,
            num_accepted_tokens=accepted,
            query_start_loc=starts,
            null_block_id=0,
            out=x,
        )
        q, k, v = (a.unsqueeze(0) for a in x.reshape(length, 3, 64, 128).unbind(1))
        core = torch.zeros_like(g)
        core[:, :length] = ref.kda_recoverssm_verify(
            q,
            k,
            v,
            g[:, :length],
            beta[:, :length],
            layer.A_log,
            layer.dt_bias,
            -5.0,
            state,
            records.correction.clone(),
            records.key_gate.clone(),
            starts,
            pages,
            6,
            decay_cache=records.decay_cache.clone(),
            normalized_key_cache=records.normalized_key_cache.clone(),
        )
        y = ref.rms_norm_gated(
            core, gate, layer._pd_norm_weight, None, activation="sigmoid", eps=1e-6
        )
        return layer.o_proj(y.reshape(192, -1))[0][:n]

    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = forward()
    for length in (n, n - 1):
        history.copy_(initial)
        starts[-1] = length
        pages.fill_(1 if length == n else 2)
        accepted.fill_(1 if length == n else 4)
        hidden.mul_(0.875)
        graph.replay()
        target = expected(length)
        torch.testing.assert_close(result, target, atol=0.002, rtol=0.02)
        relative = (result.float() - target.float()).norm() / target.float().norm()
        assert float(relative) < 0.02, f"relative output-projection error {relative}"
        err = (result.float() - target.float()).abs().max()
        dist.all_reduce(err, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f"TP8 HCCL graph replay passed, max output projection error {err.item():.8f}",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_checkout", type=Path)
    parser.add_argument("--reference", default="model_triton")
    run(parser.parse_args())
