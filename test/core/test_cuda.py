# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from typing import assert_type
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from kups.core.utils import cuda

SOURCE = Path(__file__).with_name("moments.cu")


def _squares(samples: Array) -> Array:
    result = cuda.cuda_call(
        SOURCE,
        "squares",
        samples,
        grid=samples.size,
        block=1,
        out=jnp.zeros_like(samples),
    )
    return assert_type(result, Array)


def _moments(samples: Array) -> tuple[Array, Array]:
    rows, cols = samples.shape
    result = cuda.cuda_call(
        SOURCE,
        "moments",
        samples,
        grid=rows,
        block=(cols, 1, 1),
        out=(jnp.zeros_like(samples), jnp.zeros(samples.size, samples.dtype)),
    )
    return assert_type(result, tuple[Array, Array])


@pytest.mark.parametrize(
    "platform, capability, expected",
    [
        ("cuda 12080", "7.5", True),
        ("cuda 12080", "7.0", False),
        ("rocm", "gfx90a", False),
    ],
)
def test_cuda_detection_uses_runtime_not_device_name(
    monkeypatch, platform, capability, expected
):
    if jax.__version_info__ < (0, 12, 0):
        pytest.skip("Requires CUDA executor support")
    device = SimpleNamespace(
        device_kind="Tesla T4",
        compute_capability=capability,
        client=SimpleNamespace(platform_version=platform),
    )
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "devices", lambda: [device])
    monkeypatch.setattr(cuda, "find_spec", lambda name: True)
    assert cuda.cuda_available() is expected


@pytest.mark.skipif(not cuda.cuda_available(), reason="Needs a CUDA default device")
def test_explicit_cpu_and_eager_mode_bypass_cuda() -> None:
    with jax.default_device("cpu"):
        assert not cuda.cuda_available()
    with jax.disable_jit():
        assert not cuda.cuda_available()


@pytest.mark.skipif(not cuda.cuda_available(), reason="Needs a CUDA default device")
def test_batched_kernel() -> None:
    samples = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    total, squares = jax.jit(jax.vmap(_moments))(samples)
    assert jnp.array_equal(total, samples)
    assert jnp.array_equal(squares, (samples**2).reshape(2, 12))


def test_compile_once_per_specialization() -> None:
    pytest.importorskip("cuda.core")
    source = SOURCE.read_text()
    cuda._ptx.cache_clear()
    single = cuda._ptx(source, ())
    assert cuda._ptx(source, ()) == single
    double = cuda._ptx(source, ("REAL=double",))
    assert cuda._ptx.cache_info().misses == 2
    assert cuda._ptx.cache_info().hits == 1
    for ptx, dtype in [(single, "f32"), (double, "f64")]:
        assert "\0" not in ptx
        assert ".entry squares(" in ptx and ".entry moments(" in ptx
        assert f"mul.rn.{dtype}" in ptx and f"add.rn.{dtype}" in ptx
        assert "fma." not in ptx


def test_trace_inside_jit_scan() -> None:
    executor = pytest.importorskip(cuda.EXECUTOR_MODULE)

    @jax.jit
    def accumulate(x: Array) -> Array:
        def step(carry: Array, batch: Array) -> tuple[Array, None]:
            total, squares = _moments(samples=batch)
            return carry + total + squares.reshape(batch.shape), None

        return _squares(samples=jax.lax.scan(step, jnp.zeros_like(x[0]), x)[0])

    with (
        patch.object(cuda, "_ptx", return_value="test PTX"),
        patch.object(executor, "ptx_kernel", wraps=executor.ptx_kernel) as launch,
    ):
        result = accumulate.eval_shape(jax.ShapeDtypeStruct((5, 3, 4), jnp.float32))
    assert result.shape == (3, 4) and result.dtype == jnp.float32
    moments, squares = launch.call_args_list
    assert moments.kwargs == dict(
        kernel_name="moments",
        ptx="test PTX",
        grid_dim=(3, 1, 1),
        block_dim=(4, 1, 1),
        written=(False, True, True),
    )
    assert squares.kwargs["written"] == (False, True)
    assert all(ref.shape == (12,) for ref in moments.args)
