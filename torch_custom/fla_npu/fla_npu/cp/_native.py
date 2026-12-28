# SPDX-License-Identifier: BSD-3-Clause
"""A3 session management and the two ACLNN phases."""
import ctypes as C
import os

P, I, L, U = C.c_void_p, C.c_int32, C.c_int64, C.c_uint64


class Topology(C.Structure):
    _fields_ = [("world", I), ("rank", I), ("pe", C.POINTER(I)), ("hosts", C.POINTER(I))]


def check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


def library():
    lib = C.CDLL(os.environ.get("FLASH_KDA_CP_LIB", "libflash_kda_cp.so"))
    lib.FlashKdaCpOpen.argtypes = [C.POINTER(Topology), C.c_char_p, P]
    lib.FlashKdaCpClose.argtypes = lib.FlashKdaCpCheck.argtypes = []
    lib.aclCreateTensor.argtypes = [P, U, I, P, L, I, P, U, P]
    lib.aclCreateTensor.restype = P
    lib.aclCreateIntArray.argtypes = [P, U]
    lib.aclCreateIntArray.restype = P
    lib.aclDestroyTensor.argtypes = lib.aclDestroyIntArray.argtypes = [P]
    lib.aclnnFlashKdaCpFwdGetWorkspaceSize.argtypes = (
        [P] * 12 + [L] * 5 + [C.c_char_p, C.c_double, C.c_double] + [C.c_bool] * 6
        + [P] * 16 + [C.POINTER(U), C.POINTER(P)]
    )
    lib.aclnnFlashKdaCpFwd.argtypes = [P, U, P, P]
    return lib


class LayoutPreparationError(RuntimeError):
    """Sequence-major executor creation failed before task submission."""


def forward(ctx, inputs, alpha, layout, scale, bound, safe, gate, norm, sigmoid, heads, bias=None, seed=None, offset=0,
            final=None, state_v_first=False):
    import torch
    session = ctx.session
    # Fetch the raw stream after materializing all input views. torch_npu
    # drains its host launch queue here, so ctypes cannot overtake a copy.
    stream = torch.npu.current_stream().npu_stream
    if stream != session.stream:
        raise RuntimeError("session stream changed during input preparation")
    lib = session._lib
    owned = []
    types = {torch.float32: 0, torch.int32: 3, torch.int64: 9, torch.bfloat16: 27}

    def tensor(x):
        if x is None:
            return None
        dims = (L * x.ndim)(*x.shape)
        strides = (L * x.ndim)(*x.stride())
        obj = lib.aclCreateTensor(dims, x.ndim, types[x.dtype], strides, 0, 2, dims, x.ndim, x.data_ptr())
        if not obj:
            raise RuntimeError("aclCreateTensor failed")
        owned.append((lib.aclDestroyTensor, obj))
        return obj

    def array(x):
        obj = lib.aclCreateIntArray((L * len(x))(*x), len(x))
        if not obj:
            raise RuntimeError("aclCreateIntArray failed")
        owned.append((lib.aclDestroyIntArray, obj))
        return obj

    shape = (ctx.metadata.num_tokens, heads, 128)
    out = inputs[0].new_empty((1, *shape) if layout in ("BSND", "BNSD") else shape)
    size, executor = U(), P()
    try:
        rc = lib.aclnnFlashKdaCpFwdGetWorkspaceSize(
            *(tensor(x) for x in inputs), tensor(alpha), tensor(bias), tensor(ctx.local_cu_seqlens),
            array(ctx.metadata.part_pre or (ctx.metadata.pre_num_ranks,)),
            array(ctx.metadata.part_post or (ctx.metadata.post_num_ranks,)), tensor(ctx._comm),
            tensor(seed), offset, ctx.partition_layout, ctx.front_num_seqs, ctx.exchange_mode, session._epoch + 1,
            layout.encode(), scale, bound, state_v_first, safe, gate, norm, sigmoid, False,
            tensor(out), tensor(final), *([None] * 14), C.byref(size), C.byref(executor))
        # ACLNN_ERR_INNER during workspace discovery may indicate a missing
        # Transpose implementation. Never retry an executor after submission.
        if rc == 561000 and not executor.value and layout in ("TND", "BSND"):
            raise LayoutPreparationError("sequence-major workspace discovery failed (561000)")
        check(rc, "aclnnFlashKdaCpFwdGetWorkspaceSize")
        workspace = torch.empty(size.value, device=session.device, dtype=torch.uint8)
        check(lib.aclnnFlashKdaCpFwd(workspace.data_ptr(), size.value, executor, stream),
              "aclnnFlashKdaCpFwd")
        # The native plan is keyed by the immutable descriptor pair. Pin it
        # until the next successful binding to prevent allocator address reuse.
        session._bound = (ctx._comm, ctx.local_cu_seqlens)
        session._epoch += 1
        return out
    finally:
        for destroy, obj in reversed(owned):
            destroy(obj)
