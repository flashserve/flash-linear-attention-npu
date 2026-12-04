"""Run directly against the installed A5 wheel from a fresh Python process."""

from time import perf_counter
from unittest.mock import patch


def verify():
    import sys
    import torch
    import torch_npu
    loaded_before_fla = "catlass.tla" in sys.modules
    from fla_npu.ops.ascendc import npu_tla_add

    if not loaded_before_fla and "catlass.tla" in sys.modules:
        raise AssertionError("ordinary FLA import eagerly loaded the CATLASS frontend")
    import catlass.tla as tla

    stream = torch.npu.Stream()
    with patch.object(tla, "compile", wraps=tla.compile) as compile_kernel:
        for dtype, expected_compiles in ((torch.float32, 1), (torch.float16, 2)):
            for iteration, size in enumerate((257, 257, 1, 131073)):
                # Independent host reference. Use bounded integer inputs so all
                # additions are exactly representable in both tested dtypes.
                x = torch.arange(size).remainder(13).to(dtype) + iteration
                y = torch.arange(size).remainder(7).to(dtype)
                expected = x + y
                # Allocate on the producer stream, then consume on a secondary
                # stream. The launch must honor its ordering and buffer lifetime.
                x_npu = x.npu()
                y_npu = y.npu()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    start = perf_counter()
                    out = npu_tla_add(x_npu, y_npu)
                    del x_npu, y_npu
                    observed = (out + 1).cpu()
                    elapsed = perf_counter() - start
                torch.testing.assert_close(observed, expected + 1, rtol=0, atol=0)
                if compile_kernel.call_count != expected_compiles:
                    raise AssertionError(f"unexpected number of tla.compile calls: {compile_kernel.call_count}")
                print(f"{dtype} size={size} elapsed_ms={elapsed * 1000:.3f} compile_calls={compile_kernel.call_count}")
        empty = torch.empty((2, 0), device="npu")
        if npu_tla_add(empty, empty).shape != empty.shape or compile_kernel.call_count != 2:
            raise AssertionError("invalid empty-input handling")
        x = torch.ones(8, device="npu", requires_grad=True)
        npu_tla_add(x, x).sum().backward()
        torch.testing.assert_close(x.grad.cpu(), torch.full((8,), 2.0))
        for a, b, error in (
            (x.detach(), x.half(), TypeError),
            (x.detach(), x[:3], ValueError),
            (x[::2], x[::2], ValueError),
        ):
            try:
                npu_tla_add(a, b)
            except error:
                continue
            raise AssertionError("invalid input unexpectedly reached the kernel")
        if compile_kernel.call_count != 2:
            raise AssertionError("invalid or empty inputs created an executor")


if __name__ == "__main__":
    verify()
