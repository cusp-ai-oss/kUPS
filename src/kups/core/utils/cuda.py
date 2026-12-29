# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Call local CUDA kernels from JAX without a native Python extension."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import jax

EXECUTOR_MODULE = (
    "jax.executor" if find_spec("jax.executor") else "jax.experimental.thunky"
)
_compile_lock = Lock()


def cuda_available() -> bool:
    """Check CUDA availability. The compilation target is resolved at lowering."""
    config = jax.config.values
    if (
        jax.__version_info__ < (0, 12, 0)
        or config["jax_disable_jit"]
        or jax.default_backend() != "gpu"
    ):
        return False
    devices = jax.devices()
    if len(devices) != 1:
        return False
    device = devices[0]
    return (
        config["jax_default_device"] in (None, device, "gpu", "cuda")
        and device.client.platform_version.startswith("cuda")
        and float(device.compute_capability) >= 7.5
        and jax.sharding.get_abstract_mesh().empty
        and find_spec("cuda") is not None
        and find_spec("cuda.core") is not None
        and find_spec("cuda.bindings") is not None
    )


@lru_cache(maxsize=128)
def _ptx(source: str, defines: tuple[str, ...]) -> str:
    core = import_module("cuda.core")
    # A virtual target lets NVRTC compile without a current GPU context.
    options = core.ProgramOptions(
        arch="compute_75", fma=False, define_macro=list(defines) or None
    )
    program = core.Program(source, "c++", options)
    code: bytes | bytearray | str = program.compile("ptx").code
    return (code if isinstance(code, str) else code.decode()).rstrip("\0")


def _dim3(size: int | tuple[int, int, int]) -> tuple[int, int, int]:
    return size if isinstance(size, tuple) else (size, 1, 1)


def cuda_call[T: jax.Array | tuple[jax.Array, ...]](
    source: str | Path,
    kernel: str,
    *inputs: jax.Array,
    grid: int | tuple[int, int, int],
    block: int | tuple[int, int, int],
    out: T,
    overwrite: bool = False,
    defines: tuple[str, ...] = (),
) -> T:
    """Run a CUDA kernel and return arrays with the structure and shapes of `out`.

    Use a trusted `.cu` file with an `extern "C"` entry point. It receives flat
    pointers to the read-only inputs, then to the initialized output buffers.
    The caller must match the kernel's types and bounds. Launch sizes and
    preprocessor definitions must be static at trace time. With ``overwrite``,
    the kernel must write every output element before any read.
    """
    executor = import_module(EXECUTOR_MODULE)
    source_text = Path(source).read_text()
    with _compile_lock:
        code = _ptx(source_text, defines)

    arrays, tree = jax.tree.flatten(out)

    @executor.jit
    def launch(*buffers: jax.ref.Ref) -> None:
        executor.ptx_kernel(
            *buffers,
            kernel_name=kernel,
            ptx=code,
            grid_dim=_dim3(grid),
            block_dim=_dim3(block),
            written=(False,) * len(inputs) + (True,) * len(arrays),
        )

    # The executor has no batching rule. Pass initial outputs explicitly so
    # vmap can slice them along with the inputs.
    @jax.custom_batching.sequential_vmap
    def run(initial: list[jax.Array], *args: jax.Array) -> T:
        refs = [
            jax.empty_ref(jax.ShapeDtypeStruct((a.size,), a.dtype))
            if overwrite
            else jax.new_ref(a.ravel())
            for a in initial
        ]
        launch(*(a.ravel() for a in args), *refs)
        return tree.unflatten(
            jax.ref.freeze(ref).reshape(a.shape)
            for ref, a in zip(refs, initial, strict=True)
        )

    return run(arrays, *inputs)
