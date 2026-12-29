# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""End-to-end checks for the adaptive cutoff neighbor list.

The adaptive object dispatches to a concrete implementation on each call; these
tests run it to confirm the dispatched implementation produces correct edges and
that the choices agree with each other on the same fixture.
"""

from dataclasses import replace
from functools import partial
from typing import Literal
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kups.core.capacity import FixedCapacity
from kups.core.cell import OrthogonalFrame, PeriodicCell
from kups.core.data import Table
from kups.core.neighborlist import (
    DenseNearestNeighborList,
    NeighborList,
    NeighborListPoints,
    NeighborListSystems,
)
from kups.core.neighborlist.adaptive import AdaptiveNeighborList
from kups.core.neighborlist.parameters import UniversalNeighborlistParameters
from kups.core.result import as_result_function
from kups.core.typing import ParticleId, SystemId
from kups.core.utils import cuda
from test.units import A

from .._builders import EvalState, make_lh, make_systems, run_nl, valid_edge_set


def _fixture(n: int = 30, cutoff: float = 3.5):
    rng = np.random.default_rng(0)
    L = 12.0
    positions = jnp.asarray(rng.uniform(1.0, L - 1.0, size=(n, 3)))
    cell = PeriodicCell(OrthogonalFrame(jnp.array([L, L, L])[None] * A))
    lh = make_lh(positions * A, jnp.zeros(n, dtype=int))
    systems, cutoffs = make_systems(cell, jnp.array([cutoff]) * A)
    params = UniversalNeighborlistParameters(
        avg_edges=64, avg_candidates=64, avg_image_candidates=64, cells=64
    )
    state = EvalState(particles=lh, systems=systems, neighborlist_params=params)
    return state, lh, systems, cutoffs


def _run(
    nl: NeighborList[Literal[2]],
    lh: Table[ParticleId, NeighborListPoints],
    systems: Table[SystemId, NeighborListSystems],
) -> set[tuple[int, int]]:
    result = run_nl(nl, lh, systems)
    result.raise_assertion()
    return valid_edge_set(result.value)


class TestAdaptiveNeighborListEndToEnd:
    def test_auto_matches_forced_dense(self):
        """The factory returns an adaptive object whose AUTO dispatch (dense for
        the small fixture) matches a forced ``DenseNearestNeighborList``."""
        state, lh, systems, cutoffs = _fixture()
        nl = AdaptiveNeighborList.from_state(state, cutoffs)
        assert isinstance(nl, AdaptiveNeighborList)

        ref = DenseNearestNeighborList(
            avg_candidates=FixedCapacity(900),
            avg_edges=FixedCapacity(900),
            avg_image_candidates=FixedCapacity(900),
            cutoffs=cutoffs,
        )
        assert _run(nl, lh, systems) == _run(ref, lh, systems)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_batched_search_fits_initial_capacity(self, dtype):
        if dtype == jnp.float64 and not jax.config.x64_enabled:
            pytest.skip("Requires float64")
        xyz = jnp.asarray(np.indices((8, 8, 16)).reshape(3, -1).T, dtype) * 3.125
        points = make_lh(jnp.repeat(xyz, 4, axis=0) * A, jnp.arange(4096) % 4)
        lengths = jnp.tile(jnp.array([25, 25, 50], dtype), (4, 1))
        cell = PeriodicCell(OrthogonalFrame(lengths * A))
        systems, cuts = make_systems(cell, jnp.full(4, 4, dtype))
        counts = systems.set_data(jnp.full(4, 1024))
        params = UniversalNeighborlistParameters.estimate(
            counts, systems, cuts, multiplier=1.2
        )
        nl = AdaptiveNeighborList.from_state(EvalState(points, systems, params), cuts)
        with patch.object(cuda, "cuda_call", wraps=cuda.cuda_call) as launch:
            result = run_nl(nl, points, systems)
        if cuda.cuda_available():
            assert [c.args[1] for c in launch.call_args_list] == [
                "dense_masks",
                "dense_write",
            ]
        else:
            assert not launch.called
        result.raise_assertion()
        assert len(valid_edge_set(result.value)) == 6 * points.size
        update = run_nl(nl, points, systems, points.index[:1])
        update.raise_assertion()
        assert len(valid_edge_set(update.value)) == 12

        @jax.jit
        @as_result_function
        def pairs(keys):
            return nl.pair_candidates(keys, systems, inclusion=True, exclusion=True)

        batch = pairs(points)
        batch.raise_assertion()
        assert valid_edge_set(batch.value.edges) == valid_edge_set(result.value)

    def test_large_grid_preserves_close_pair(self):
        n = 2048
        xyz = np.indices((16, 16, 8)).reshape(3, -1).T * 3.0 + 10
        xyz[:2] = [[1, 900, 3000], [1.5, 900, 3000]]
        points = make_lh(jnp.asarray(xyz, jnp.float32) * A, jnp.zeros(n, int))
        lengths = jnp.array([[1024.25, 1024.25, 4097.25]], jnp.float32)
        systems, cuts = make_systems(
            PeriodicCell(OrthogonalFrame(lengths * A)), jnp.ones(1, jnp.float32)
        )
        params = UniversalNeighborlistParameters.estimate(
            systems.set_data(jnp.array([n])), systems, cuts
        )
        nl = AdaptiveNeighborList.from_state(EvalState(points, systems, params), cuts)
        assert _run(nl, points, systems) == {(0, 1), (1, 0)}

    def test_sparse_grid_fits_the_estimated_capacity(self):
        side = 13
        grid = np.arange(side**3).reshape((side,) * 3)
        positions = jnp.asarray(np.indices(grid.shape).reshape(3, -1).T, dtype=float)
        points = make_lh(positions * A, jnp.zeros(grid.size, dtype=int))
        cell = PeriodicCell(OrthogonalFrame(jnp.full((1, 3), float(side)) * A))
        systems, cutoffs = make_systems(cell, jnp.array([1.1]))
        counts = systems.set_data(jnp.array([grid.size]))
        params = UniversalNeighborlistParameters.estimate(counts, systems, cutoffs)
        state = EvalState(points, systems, params)
        nl = AdaptiveNeighborList.from_state(state, cutoffs)

        assert params.avg_candidates < grid.size
        expected = {
            (i, j)
            for axis in range(3)
            for step in (-1, 1)
            for i, j in enumerate(np.roll(grid, step, axis).flat)
        }
        assert _run(nl, points, systems) == expected

        # Query a corner so three neighbors require periodic shifts.
        def loss(x, search):
            moved = points.map_data(lambda p: replace(p, positions=x * A))
            edges = search(moved, systems, queried_keys=points.index[:1])
            vectors = edges.difference_vectors(moved, systems).to(A)
            return jnp.sum(vectors**2), edges

        dense = DenseNearestNeighborList(
            FixedCapacity(grid.size),
            FixedCapacity(params.avg_edges),
            FixedCapacity(grid.size),
            cutoffs,
        )
        evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
        actual = evaluate(positions, nl)
        reference = evaluate(positions, dense)
        jax.tree.map(
            partial(np.testing.assert_array_equal, strict=True), actual, reference
        )

    def test_seeded_implementations_agree(self):
        """Every seeded implementation yields the same edge set on one fixture."""
        state, lh, systems, cutoffs = _fixture()
        nl = AdaptiveNeighborList.from_state(state, cutoffs)
        edge_sets = [_run(c.neighborlist, lh, systems) for c in nl.implementations]
        assert all(edges == edge_sets[0] for edges in edge_sets)
        assert edge_sets[0]  # non-empty
