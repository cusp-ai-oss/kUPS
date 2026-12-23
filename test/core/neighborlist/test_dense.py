# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``kups.core.neighborlist.dense`` selector and constructors."""

from dataclasses import replace
from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from kups.core.capacity import FixedCapacity, LensCapacity
from kups.core.cell import Cell, PeriodicCell, TriclinicFrame
from kups.core.data import Index, Table
from kups.core.neighborlist.all_dense import AllDenseNearestNeighborList
from kups.core.neighborlist.dense import DenseNearestNeighborList, _dense_subselect
from kups.core.neighborlist.parameters import UniversalNeighborlistParameters
from kups.core.neighborlist.pipeline import build_radius_graph
from kups.core.typing import ParticleId, SystemId
from test.units import A

from ._builders import (
    EvalState,
    SamplePoints,
    cutoff_table,
    make_lh,
    make_systems,
    systems_from_lvecs,
    valid_edge_set,
    valid_ids,
    valid_pairs,
)


class TestDenseSubselect:
    def test_pairs_never_cross_systems(self):
        lh = make_lh(jnp.zeros((4, 3)), jnp.array([0, 0, 1, 1]))
        systems, _ = make_systems(
            PeriodicCell(
                TriclinicFrame.from_matrix((jnp.eye(3)[None].repeat(2, 0) * 10.0) * A)
            ),
            jnp.array([1.0, 1.0]),
        )
        candidates = _dense_subselect(lh, lh, systems, FixedCapacity(16))
        key_sys, query_sys = Index.match(
            lh[candidates.key_idx].system, lh[candidates.query_idx].system
        )
        valid = candidates.key_idx.valid_mask & candidates.query_idx.valid_mask
        assert bool(((key_sys == query_sys) | ~valid).all())

    def test_self_pairs_present(self):
        lh = make_lh(jnp.zeros((2, 3)), jnp.zeros(2, dtype=int))
        systems, _ = make_systems(
            PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 10.0) * A)),
            jnp.array([1.0]),
        )
        candidates = _dense_subselect(lh, lh, systems, FixedCapacity(8))
        pairs = set(valid_pairs(candidates.key_idx, candidates.query_idx))
        # Single system of 2 particles -> all 4 ordered pairs including self.
        assert {(0, 0), (0, 1), (1, 0), (1, 1)} <= pairs


@pytest.mark.parametrize("periodic", list(product((False, True), repeat=3)))
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dense_preserves_edge_order_and_gradients(periodic, dtype):
    # The last tile is partial. Systems alternate and share inclusion labels.
    n = 183
    rows = jnp.arange(n)
    # Multiples of 1/64 keep gradient sums exact in any GPU scatter order.
    positions = (
        jnp.asarray(np.random.default_rng(5).integers(-128, 704, (n, 3)), dtype) / 64
    )
    points = make_lh(positions * A, rows % 2, exclusion_ids=rows // 3)
    inclusion = Index((0, 1), (rows // 5 % 2).at[3].set(2))
    lattice = jnp.array([[9, 0, 0], [2, 8, 0], [1, -1, 10]], dtype)
    matrices = jnp.stack([lattice, lattice * 1.25])
    cap = FixedCapacity(n)

    def evaluate(x, vectors, *, reference):
        particles = points.map_data(
            lambda p: replace(p, positions=x * A, inclusion=inclusion)
        )
        cell = Cell.from_pbc(TriclinicFrame.from_matrix(vectors * A), periodic)
        systems, cutoffs = make_systems(cell, jnp.array([2.0, 2.5], dtype))
        nl = DenseNearestNeighborList(cap, FixedCapacity(16), cap, cutoffs)
        if reference:
            edges = build_radius_graph(
                nl, particles, systems, queries=None, queried_keys=None
            )
        else:
            edges = nl(particles, systems)
        vectors = edges.difference_vectors(particles, systems).to(A)
        return jnp.sum(vectors**2), edges

    run = jax.value_and_grad(evaluate, (0, 1), has_aux=True)

    @jax.jit
    def compare(x, vectors):
        return run(x, vectors, reference=False), run(x, vectors, reference=True)

    jax.tree.map(
        partial(npt.assert_array_equal, strict=True), *compare(positions, matrices)
    )


@pytest.mark.parametrize("n", [2, 3, 6, 8, 9, 18])
def test_dense_full_rows_keep_both_directions_once(n: int) -> None:
    points = make_lh(jnp.zeros((n, 3)) * A, jnp.zeros(n, int))
    systems, cutoffs = systems_from_lvecs(jnp.eye(3)[None] * 10, jnp.ones(1))
    cap = FixedCapacity(n)
    edges = DenseNearestNeighborList(cap, cap, cap, cutoffs)(points, systems)
    expected = [(i, j) for i in range(n) for j in range(n) if i != j]
    expected.extend([(n, n)] * n)
    npt.assert_array_equal(edges.indices.indices_in(points.keys), expected)
    npt.assert_array_equal(edges.shifts, 0)


def test_all_dense_keeps_cross_system_pairs_in_shared_inclusion():
    positions = jnp.array([[0.0, 0, 0], [1.5, 0, 0], [0.5, 0, 0]])
    points = make_lh(positions * A, jnp.array([0, 1, 0]))
    points = points.map_data(
        lambda p: replace(p, inclusion=Index((0,), jnp.zeros(3, int)))
    )
    systems, cutoffs = systems_from_lvecs(jnp.eye(3)[None] * 10, jnp.array([0.75, 2.0]))
    cap = FixedCapacity(3)
    edges = AllDenseNearestNeighborList(cap, cap, cutoffs)(points, systems)
    npt.assert_array_equal(valid_ids(edges.indices), [[0, 2], [1, 0], [1, 2], [2, 0]])


class TestFromState:
    def test_from_state_builds_lens_capacities_and_carries_cutoffs(self):
        lh = make_lh(jnp.zeros((4, 3)), jnp.zeros(4, dtype=int))
        systems, _ = make_systems(
            PeriodicCell(TriclinicFrame.from_matrix((jnp.eye(3)[None] * 10.0) * A)),
            jnp.array([2.0]),
        )
        params = UniversalNeighborlistParameters(
            avg_edges=16, avg_candidates=32, avg_image_candidates=32, cells=64
        )
        state = EvalState(particles=lh, systems=systems, neighborlist_params=params)
        cutoffs = cutoff_table(jnp.array([2.5]) * A)

        nl = DenseNearestNeighborList.from_state(state, cutoffs)

        assert isinstance(nl.avg_candidates, LensCapacity)
        assert isinstance(nl.avg_edges, LensCapacity)
        assert int(nl.avg_candidates.size) == 32
        assert int(nl.avg_edges.size) == 16
        assert float(nl.cutoffs.data[0]) == 2.5


class TestBipartiteQueryKeys:
    @pytest.mark.parametrize("query_system", [0, 1])
    def test_query_meets_its_own_system(self, query_system: int) -> None:
        """A query ``Index`` spanning only some systems is paired by key, not by position.

        ``Index.new`` compacts keys to the systems that occur, so a lone query in system 1
        carries ``keys == (1,)`` and ``indices == [0]``; by position it would meet system 0.
        """
        lh = make_lh(
            jnp.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]) * A, jnp.array([0, 1])
        )
        systems, cutoffs = systems_from_lvecs(
            jnp.eye(3)[None] * 20.0, jnp.array([2.0, 2.0])
        )
        system = Index.new([SystemId(query_system)])
        queries = Table(
            (ParticleId(2),),
            SamplePoints(
                positions=jnp.array([[5.0, 5.0, 5.0]]) * A,
                system=system,
                inclusion=system,
                exclusion=Index.integer(jnp.array([2])),
            ),
        )
        nl = DenseNearestNeighborList(
            FixedCapacity(8), FixedCapacity(8), FixedCapacity(8), cutoffs
        )
        assert valid_edge_set(nl(lh, systems, queries=queries)) == {(query_system, 2)}
