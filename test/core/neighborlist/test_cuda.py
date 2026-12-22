# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Check the CUDA file and typed neighbor wrappers without reserving the GPU."""

from typing import assert_type
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from kups.core.capacity import FixedCapacity
from kups.core.neighborlist.cuda import CudaCandidates, NeighborCounts
from kups.core.utils import cuda


def _rows(dtype: jax.typing.DTypeLike) -> CudaCandidates:
    return CudaCandidates(
        positions=jnp.zeros((35, 3), dtype),
        metadata=jnp.zeros((35, 4), jnp.int32),
        geometry=jnp.zeros((35, 10), dtype),
        queries=jnp.arange(35, dtype=jnp.int32),
        periodic=(True, False, True),
    )


def test_invalid_arguments() -> None:
    with pytest.raises(TypeError, match="precision"):
        _rows(jnp.int32).count_neighbors()
    rows = _rows(jnp.float32)
    with pytest.raises(ValueError, match="one count"):
        rows.write_neighbors(
            NeighborCounts(jnp.zeros(3, jnp.int32)), capacity=FixedCapacity(64)
        )
    with pytest.raises(TypeError, match="int32"):
        rows.write_neighbors(
            NeighborCounts(jnp.zeros(35, jnp.float32)), capacity=FixedCapacity(64)
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cuda_entry_points(dtype: jax.typing.DTypeLike) -> None:
    pytest.importorskip("cuda.core")
    pytest.importorskip(cuda.EXECUTOR_MODULE)

    def build(rows: CudaCandidates) -> tuple[NeighborCounts, Array]:
        counts = assert_type(rows.count_neighbors(), NeighborCounts)
        pairs = assert_type(
            rows.write_neighbors(counts, capacity=FixedCapacity(64)), Array
        )
        return counts, pairs

    cuda._ptx.cache_clear()
    with patch.object(cuda, "_ptx", wraps=cuda._ptx) as compile_ptx:
        counts, pairs = jax.jit(build).eval_shape(_rows(dtype))
    assert cuda._ptx.cache_info().misses == 1
    assert cuda._ptx.cache_info().hits == 1
    code = cuda._ptx(*compile_ptx.call_args.args)
    assert ".entry count_neighbors(" in code and ".entry write_neighbors(" in code
    assert "vote.sync.ballot" in code and "popc.b32" in code
    assert "fma." not in code
    assert counts.shape == (35,) and counts.dtype == jnp.int32
    assert pairs.shape == (64, 2) and pairs.dtype == jnp.int32
