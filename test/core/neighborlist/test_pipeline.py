# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ``Pipeline`` runner and ``prepare_context``."""

from typing import Callable, Literal

import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from jax import Array

from kups.core.capacity import FixedCapacity
from kups.core.cell import PeriodicCell, TriclinicFrame
from kups.core.data.index import Index
from kups.core.data.table import Table
from kups.core.neighborlist import (
    AllDenseNearestNeighborList,
    CellListNeighborList,
    DenseNearestNeighborList,
    NeighborList,
)
from kups.core.neighborlist.compact import MaskOnlyCompactor, ReduceCompactor
from kups.core.neighborlist.masks import DistanceCutoffMask
from kups.core.neighborlist.pipeline import Pipeline, prepare_context
from kups.core.neighborlist.postprocess import MirrorPairEdges
from kups.core.neighborlist.refine import PrecomputedEdgesSelector
from kups.core.typing import SystemId
from test.units import A

from ._builders import (
    make_edges,
    make_lh,
    make_systems,
    systems_from_lvecs,
    valid_ids,
)


class TestPrepare:
    def test_converts_positions_to_fractional(self):
        # In a 10 Å cell, real position 5.0 maps to fractional 0.5.
        lh = make_lh(jnp.array([[5.0, 0.0, 0.0]]) * A, jnp.zeros(1, dtype=int))
        systems, _ = systems_from_lvecs(jnp.eye(3)[None] * 10.0, jnp.array([1.0]))
        ctx = prepare_context(lh, None, systems, None)
        npt.assert_allclose(
            np.asarray(ctx.keys.data.positions), np.array([[0.5, 0.0, 0.0]]), atol=1e-6
        )

    def test_resolves_queried_keys_to_raw_array(self):
        lh = make_lh(jnp.zeros((4, 3)), jnp.zeros(4, dtype=int))
        systems, _ = make_systems(
            PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3)[None] * A)),
            jnp.array([1.0]),
        )
        ctx = prepare_context(lh, None, systems, Index(lh.keys, jnp.array([1, 3])))
        npt.assert_array_equal(np.asarray(ctx.queried_keys), np.array([1, 3]))

    def test_rejects_rh_and_queried_keys_together(self):
        lh = make_lh(jnp.zeros((3, 3)), jnp.zeros(3, dtype=int))
        rh = make_lh(jnp.zeros((2, 3)), jnp.zeros(2, dtype=int))
        systems, _ = make_systems(
            PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3)[None] * A)),
            jnp.array([1.0]),
        )
        with pytest.raises(
            AssertionError, match="cannot combine queries with queried_keys"
        ):
            prepare_context(lh, rh, systems, Index(lh.keys, jnp.array([0, 1])))


class TestPipelineComposition:
    @pytest.mark.parametrize(
        "factory",
        [
            lambda cutoffs: DenseNearestNeighborList(
                FixedCapacity(16), FixedCapacity(16), FixedCapacity(16), cutoffs
            ),
            lambda cutoffs: CellListNeighborList(
                FixedCapacity(16),
                FixedCapacity(16),
                FixedCapacity(256),
                FixedCapacity(16),
                cutoffs,
            ),
            lambda cutoffs: AllDenseNearestNeighborList(
                FixedCapacity(16), FixedCapacity(16), cutoffs
            ),
        ],
        ids=["dense", "cells", "all_dense"],
    )
    def test_radius_neighbors_reject_conflicting_queries(
        self, factory: Callable[[Table[SystemId, Array]], NeighborList[Literal[2]]]
    ):
        points = make_lh(jnp.zeros((2, 3)), jnp.zeros(2, dtype=int))
        systems, cutoffs = systems_from_lvecs(jnp.eye(3)[None] * 10, jnp.array([1.5]))
        with pytest.raises(
            AssertionError, match="cannot combine queries with queried_keys"
        ):
            factory(cutoffs)(points, systems, queries=points, queried_keys=points.index)

    def test_distance_only_pipeline(self):
        # Candidates (0,1) and (0,2); only the close pair survives cutoff 1.5.
        positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        lh = make_lh(positions * A, jnp.zeros(3, dtype=int))
        candidates = make_edges(jnp.array([0, 0]), jnp.array([1, 2]), n_particles=3)
        systems, cutoffs = systems_from_lvecs(jnp.eye(3)[None] * 10.0, jnp.array([1.5]))
        pipeline = Pipeline[Literal[2]](
            selector=PrecomputedEdgesSelector(candidates),
            masks=(DistanceCutoffMask(cutoffs=cutoffs),),
            compactor=MaskOnlyCompactor(),
        )
        edges = pipeline(lh, systems)
        npt.assert_array_equal(valid_ids(edges.indices), [[0, 1]])
        npt.assert_array_equal(edges.indices.valid_mask.any(-1), [True, False])

    def test_runs_postprocessors_in_order(self):
        lh = make_lh(jnp.zeros((2, 3)), jnp.zeros(2, dtype=int))
        systems, _ = make_systems(
            PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3)[None] * A)),
            jnp.array([1.0]),
        )
        candidates = make_edges(
            jnp.array([0]),
            jnp.array([1]),
            n_particles=2,
            shifts=jnp.array([[0.25, 0.0, 0.0]]),
        )
        pipeline = Pipeline[Literal[2]](
            selector=PrecomputedEdgesSelector(candidates),
            masks=(),
            compactor=ReduceCompactor(avg_edges=FixedCapacity(1)),
            postprocessors=(
                MirrorPairEdges(only_when_queried_keys=False),
                MirrorPairEdges(only_when_queried_keys=False),
            ),
        )
        edges = pipeline(lh, systems)
        npt.assert_array_equal(
            valid_ids(edges.indices), [[0, 1], [1, 0], [1, 0], [0, 1]]
        )
        npt.assert_allclose(
            np.asarray(edges.shifts),
            np.array(
                [
                    [[0.25, 0.0, 0.0]],
                    [[-0.25, -0.0, -0.0]],
                    [[-0.25, -0.0, -0.0]],
                    [[0.25, 0.0, 0.0]],
                ]
            ),
        )
