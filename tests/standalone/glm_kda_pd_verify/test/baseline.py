"""The model's ordinary convolution -> RecoverSSM -> gated RMSNorm chain."""
import torch
from model_triton import causal_conv1d, kda_recoverssm_verify, rms_norm_gated


def model_baseline(qkv, g1, beta, g2, conv_taps, conv_history, a_log, dt_bias,
                   norm_weight, checkpoint, query_start_loc, state_indices,
                   conv_num_accepted, correction, key_gate, decay_cache,
                   normalized_key_cache, *, lower_bound=-5.0, norm_eps=1e-6):
    capacity, batch = qkv.shape[0], state_indices.shape[0]
    output = torch.empty((capacity, 96, 128), dtype=qkv.dtype, device=qkv.device)
    if not batch or not capacity:
        return output.zero_()
    # The original wrapper caps its activation view at B*6. This static slice
    # needs no metadata readback and leaves variable-length tail rows zero.
    bounded_capacity = min(capacity, batch * 6)
    conv = causal_conv1d(qkv[:bounded_capacity], conv_taps, conv_history,
                         query_start_loc, state_indices, run_mode=1,
                         num_accepted_tokens=conv_num_accepted)
    q, k, v = (part.view(1, bounded_capacity, 96, 128)
               for part in conv.split(12288, dim=-1))
    core = torch.zeros((1, bounded_capacity, 96, 128), dtype=qkv.dtype, device=qkv.device)
    kda_recoverssm_verify(q, k, v, g1[:, :bounded_capacity], beta[:, :bounded_capacity],
                          a_log, dt_bias, lower_bound, checkpoint, correction,
                          key_gate, query_start_loc, state_indices, 6, out=core,
                          decay_cache=decay_cache, normalized_key_cache=normalized_key_cache,
                          store_raw_gate=False)
    rms_norm_gated(core[0], g2[:bounded_capacity], norm_weight, None,
                   activation='sigmoid', eps=norm_eps, out=output)
    return output
