# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Dense and cell searches must preserve the radius pipeline's order and repairs."""

from dataclasses import replace
from functools import partial
from itertools import product
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kups.core import units
from kups.core.capacity import CapacityError, FixedCapacity
from kups.core.cell import (
    Cell,
    MaterializedFrame,
    OrthogonalFrame,
    PeriodicCell,
    TriclinicFrame,
)
from kups.core.neighborlist.cell_list import CellListNeighborList
from kups.core.neighborlist.dense import DenseNearestNeighborList, build_dense_graph
from kups.core.neighborlist.parameters import UniversalNeighborlistParameters
from kups.core.neighborlist.pipeline import build_radius_graph
from kups.core.result import as_result_function
from kups.core.units import catalog as u
from kups.core.utils import cuda
from test.units import A

from ._builders import (
    EvalState,
    make_lh,
    make_systems,
    run_nl,
    systems_from_lvecs,
    valid_ids,
)

requires_cuda = pytest.mark.skipif(
    not cuda.cuda_available(), reason="Needs the CUDA search kernels"
)


@pytest.fixture(params=[DenseNearestNeighborList, CellListNeighborList])
def search(request):
    return request.param


def _compare(actual, expected):
    jax.tree.map(partial(np.testing.assert_array_equal, strict=True), actual, expected)


@requires_cuda
@pytest.mark.parametrize("dtype, limit", [(jnp.float32, 2048), (jnp.float64, 4096)])
@pytest.mark.parametrize("above", [False, True])
def test_single_system_dense_dispatch(dtype, limit, above):
    if dtype == jnp.float64 and not jax.config.values["jax_enable_x64"]:
        pytest.skip("Requires float64")
    n = limit + int(above)
    x = jnp.zeros((n, 3), dtype=dtype)
    points = make_lh(x * A, jnp.zeros(n, int))
    systems, cuts = systems_from_lvecs(
        jnp.eye(3, dtype=x.dtype)[None] * 8, jnp.ones(1, x.dtype)
    )
    cap = FixedCapacity(n)
    nl = DenseNearestNeighborList(cap, FixedCapacity(32), cap, cuts)

    def build(x):
        return nl(points.map_data(lambda p: replace(p, positions=x * A)), systems)

    with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as call:
        jax.jit(build).lower(x)
    assert call.called == above


@requires_cuda
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("n, width", [(67, 17), (129, 65)])
def test_symmetric_dense_tiles_match_jax_mask(dtype, n, width):
    # An undersized dense mask must report both capacity errors in one pass.
    # The 129th particle starts a second block with one active lane.
    keys = make_lh(jnp.zeros((n, 3), dtype) * A, jnp.arange(n) % 2)
    systems, cuts = systems_from_lvecs(
        jnp.eye(3, dtype=dtype)[None] * 8, jnp.ones(2, dtype)
    )
    params = UniversalNeighborlistParameters(n, width, width, 64)
    nl = DenseNearestNeighborList.from_state(EvalState(keys, systems, params), cuts)
    with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as call:
        actual = run_nl(nl, keys, systems)
    assert [launch.args[1] for launch in call.call_args_list] == [
        "dense_masks",
        "dense_write",
    ]

    @jax.jit
    @as_result_function
    def reference(p):
        return build_dense_graph(
            nl,
            p,
            systems,
            avg_candidates=nl.avg_candidates,
            queries=None,
            queried_keys=None,
        )

    expected = reference(keys)
    assert len(actual.failed_assertions) == len(expected.failed_assertions)
    assert (
        bool(actual.all_assertions_pass)
        == bool(expected.all_assertions_pass)
        == (width == 65)
    )
    _compare(actual.value, expected.value)


@requires_cuda
@pytest.mark.parametrize("periodic", list(product((False, True), repeat=3)))
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_edges_and_gradients(search, periodic, dtype):
    n = 35
    rows = jnp.arange(n)
    positions = (
        jnp.asarray(np.random.default_rng(5).integers(-10, 72, (n, 3)), dtype) / 8
    )
    points = make_lh(positions * A, rows % 2, exclusion_ids=rows // 3)
    inclusion = points.data.inclusion.apply_mask((rows != 3) & (rows != 5))
    lattice = jnp.array([[8, 0, 0], [1, 7, 0], [-1, 1, 8]], dtype)
    matrices = jnp.stack([lattice, lattice * 1.25])
    params = UniversalNeighborlistParameters(n, n, n, 128)

    def evaluate(x, vectors, fast):
        keys = points.map_data(
            lambda p: replace(p, positions=x * A, inclusion=inclusion)
        )
        cell = Cell.from_pbc(TriclinicFrame.from_matrix(vectors * A), periodic)
        systems, cuts = make_systems(cell, jnp.array([2, 2.5], dtype))
        nl = search.from_state(EvalState(keys, systems, params), cuts)
        edges = (
            nl(keys, systems)
            if fast
            else build_radius_graph(nl, keys, systems, queries=None, queried_keys=None)
        )
        return jnp.sum(edges.difference_vectors(keys, systems).to(A) ** 2), edges

    run = jax.value_and_grad(evaluate, (0, 1), has_aux=True)

    @jax.jit
    def compare(x, vectors):
        return run(x, vectors, True), run(x, vectors, False)

    _compare(*compare(positions, matrices))


@requires_cuda
def test_batched_cutoff_and_overflow(search):
    keys = make_lh(jnp.zeros((3, 3)) * A, jnp.zeros(3, int))
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None] * 4, jnp.ones(2))
    params = UniversalNeighborlistParameters(1, 3, 3, 64)
    nl = search.from_state(EvalState(keys, systems, params), cuts)

    @as_result_function
    def run(x):
        points = keys.map_data(lambda p: replace(p, positions=x * A))
        return nl(points, systems)

    xyz = jnp.zeros((3, 3, 3))
    xyz = xyz.at[1:, 1, 0].set(1.0).at[2, 1, 0].set(jnp.nextafter(1.0, 0.0))
    with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as call:
        result = jax.jit(jax.vmap(run))(xyz)
    assert call.called
    loop = jax.lax.map(run, xyz)
    _compare(loop.value, result.value)
    _compare(loop.all_assertions_pass, result.all_assertions_pass)
    np.testing.assert_array_equal(result.all_assertions_pass, [False, True, False])
    np.testing.assert_array_equal(
        result.value.indices.indices_in(keys.keys)[1], [[0, 2], [2, 0], [3, 3]]
    )
    np.testing.assert_array_equal(
        result.value.indices.indices_in(keys.keys)[2], [[0, 1], [0, 2], [1, 0]]
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_skewed_cutoff(search, dtype):
    # Rounding a fused multiply-add can move a pair across the strict cutoff.
    n = 65
    xyz = np.random.default_rng(3).normal(size=(n, 3))
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    xyz[0] = 0
    keys = make_lh(jnp.asarray(xyz, dtype) * A, jnp.zeros(n, int))
    lattice = jnp.array([[4, 0, 0], [0.7, 4, 0], [-1.3, 0.35, 4]], dtype)
    # A second (empty) system keeps even this small dense search on CUDA.
    systems, cuts = systems_from_lvecs(lattice[None], jnp.ones(2, dtype))
    params = UniversalNeighborlistParameters(n, n, n, 64)
    nl = search.from_state(EvalState(keys, systems, params), cuts)
    actual = run_nl(nl, keys, systems)
    actual.raise_assertion()
    reference = jax.jit(partial(build_radius_graph, queries=None, queried_keys=None))
    _compare(actual.value, reference(nl, keys, systems))


@pytest.mark.parametrize("limit", [0, 1])
def test_fixed_overflow_and_padding(search, limit):
    n = 35
    keys = make_lh(jnp.zeros((n, 3)) * A, jnp.zeros(n, int))
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None] * 8, jnp.array([3.0]))
    state = EvalState(keys, systems, UniversalNeighborlistParameters(n, n, n, 8))
    nl = replace(search.from_state(state, cuts), avg_edges=FixedCapacity(limit))
    result = run_nl(nl, keys, systems)
    with pytest.raises(CapacityError):
        result.raise_assertion()
    assert result.value.indices.shape == (limit * n, 2)
    if limit:
        expected = [(0, j) for j in range(1, n)] + [(1, 0)]
        np.testing.assert_array_equal(
            result.value.indices.indices_in(keys.keys), expected
        )


@pytest.mark.parametrize("cutoff", [3.0, 4.5])
def test_repair_and_retry(search, cutoff):
    n = 5
    keys = make_lh(jnp.zeros((n, 3)) * A, jnp.zeros(n, int))
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None] * 8, jnp.array([cutoff]))
    initial = EvalState(keys, systems, UniversalNeighborlistParameters(0, 1, 1, 1))

    @jax.jit
    @as_result_function
    def reference(nl, p, s):
        return build_radius_graph(nl, p, s, queries=None, queried_keys=None)

    state = initial
    for _ in range(5):
        nl = search.from_state(state, cuts)
        result = run_nl(nl, keys, systems)
        expected = reference(nl, keys, systems)
        assert len(result.failed_assertions) == len(expected.failed_assertions)
        if result.failed_assertions:
            fixed = result.fix_or_raise(state)
            assert (
                fixed.neighborlist_params
                == expected.fix_or_raise(state).neighborlist_params
            )
            state = fixed
        else:
            assert state.neighborlist_params.avg_edges >= n - 1
            assert state.neighborlist_params.avg_candidates >= n
            assert state.neighborlist_params.avg_image_candidates >= n * (
                8 if cutoff > 4 else 1
            )
            _compare(result.value, expected.value)
            return
    pytest.fail("The repaired capacities did not converge")


@requires_cuda
@pytest.mark.parametrize("device_commit", [False, True])
def test_cpu_lowering_on_cuda_host(search, device_commit):
    keys = make_lh(jnp.zeros((4, 3)) * A, jnp.arange(4) % 2)
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None] * 8, jnp.ones(2))
    state = EvalState(keys, systems, UniversalNeighborlistParameters(1, 4, 4, 512))
    nl = search.from_state(state, cuts)

    @as_result_function
    def build(nl, points, cells):
        return nl(points, cells)

    args = (nl, keys, systems)
    if device_commit:
        cpu = jax.devices("cpu")[0]
        result = jax.jit(build)(*jax.device_put(args, cpu))
    else:
        result = jax.jit(build, backend="cpu")(*args)
    result.raise_assertion()
    np.testing.assert_array_equal(
        valid_ids(result.value.indices), [[0, 2], [1, 3], [2, 0], [3, 1]]
    )


@pytest.mark.parametrize("n", [2, 5])
def test_eager_dense_replicates_periodic_images(n):
    keys = make_lh(jnp.zeros((n, 3)) * A, jnp.arange(n))
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None], jnp.full(n, 1.1))
    params = UniversalNeighborlistParameters(6, 1, 1, 1)
    nl = DenseNearestNeighborList.from_state(EvalState(keys, systems, params), cuts)
    actual = nl(keys, systems)
    assert len(valid_ids(actual.indices)) == 6 * n
    expected = build_radius_graph(nl, keys, systems, queries=None, queried_keys=None)
    _compare(actual, expected)


@requires_cuda
@pytest.mark.parametrize("dtype, cutoff", [(jnp.float32, 9), (jnp.float64, 7)])
def test_mixed_length_units_preserve_strict_cutoff(search, dtype, cutoff):
    if dtype == jnp.float64 and not jax.config.values["jax_enable_x64"]:
        pytest.skip("Requires float64")
    with units.base(length=u.nm, mass=u.amu, energy=u.eV, charge=u.e):
        keys = make_lh(
            jnp.array([[0, 0, 0], [cutoff / 10, 0, 0]], dtype) * u.nm, jnp.zeros(2, int)
        )
        vectors = jnp.tile(2 * jnp.eye(3, dtype=dtype), (2, 1, 1))
        cell = PeriodicCell(TriclinicFrame.from_matrix(vectors * u.nm))
    systems, cuts = make_systems(cell, jnp.full(2, cutoff, dtype) * A)
    params = UniversalNeighborlistParameters(2, 2, 2, 8)
    nl = search.from_state(EvalState(keys, systems, params), cuts)
    actual = run_nl(nl, keys, systems)
    actual.raise_assertion()
    assert len(valid_ids(actual.value.indices)) == 0


@requires_cuda
@pytest.mark.parametrize("tiled", [False, True])
def test_float32_frame_with_x64_enabled(tiled):
    keys = make_lh(jnp.zeros((4, 3), jnp.float32) * A, jnp.arange(4) % 2)
    lengths = jnp.full((2, 3), 8, jnp.float32)
    frame = OrthogonalFrame(lengths * A)
    if tiled:
        frame = MaterializedFrame.from_matrix(
            lengths[..., None] * jnp.eye(3, dtype=jnp.float32) * A
        ).tile((2, 1, 1))
    systems, cuts = make_systems(PeriodicCell(frame), jnp.ones(2, jnp.float32))
    params = UniversalNeighborlistParameters(1, 4, 4, 1024)
    nl = DenseNearestNeighborList.from_state(EvalState(keys, systems, params), cuts)
    with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as call:
        actual = run_nl(nl, keys, systems)
    actual.raise_assertion()
    # A tiled inverse can have higher precision than the original frame.
    assert call.called == (not tiled or not jax.config.values["jax_enable_x64"])
    assert len(valid_ids(actual.value.indices)) == 4


@requires_cuda
def test_streamed_dense_matches_jax_edges_and_gradients():
    n = 16
    xyz = jnp.zeros((n, 3)).at[8:, 0].set(0.5)
    points = make_lh(xyz * A, jnp.arange(n) % 8)
    systems, cuts = systems_from_lvecs(jnp.eye(3)[None] * 8, jnp.ones(8))
    params = UniversalNeighborlistParameters(1, 2, 2, 512)
    nl = DenseNearestNeighborList.from_state(EvalState(points, systems, params), cuts)

    def loss(x, fast):
        keys = points.map_data(lambda p: replace(p, positions=x * A))
        edges = (
            nl(keys, systems)
            if fast
            else build_radius_graph(nl, keys, systems, queries=None, queried_keys=None)
        )
        return jnp.sum(edges.difference_vectors(keys, systems).to(A) ** 2), edges

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True), static_argnums=1)
    with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as call:
        actual = evaluate(xyz, True)
    assert [launch.args[1] for launch in call.call_args_list] == [
        "count_neighbors",
        "write_neighbors",
    ]
    _compare(actual, evaluate(xyz, False))
