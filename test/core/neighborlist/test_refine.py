# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the selectors of stored edges.

``PrecomputedEdgesSelector`` returns the shifts as stored
(``RefineMaskNeighborList``); ``FollowWrapsSelector`` moves them with the wraps
of their particles (``RefineCutoffNeighborList``, ``SkinNeighborList``).
"""

import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from kups.core.cell import PeriodicCell, TriclinicFrame
from kups.core.neighborlist.refine import PrecomputedEdgesSelector
from kups.core.neighborlist.verlet import FollowWrapsSelector, SkinReference
from test.units import A

from ._builders import make_edges, make_lh, make_pipeline_ctx


class TestPrecomputedEdgesSelector:
    def test_reuses_precomputed_shifts(self):
        lh = make_lh(
            jnp.array([[0.1, 0.0, 0.0], [0.9, 0.0, 0.0]]), jnp.zeros(2, dtype=int)
        )
        # A non-MIC precomputed shift, to confirm it is preserved verbatim.
        custom_shift = jnp.array([[[7.0, 7.0, 7.0]]])
        candidates = make_edges(
            jnp.array([0]), jnp.array([1]), n_particles=2, shifts=custom_shift
        )
        ctx = make_pipeline_ctx(lh)
        selector = PrecomputedEdgesSelector(candidates)
        batch = selector(ctx)
        npt.assert_allclose(np.asarray(batch.edges.shifts), np.asarray(custom_shift))
        assert bool(batch.is_minimum_image.all())


class TestFollowWrapsSelector:
    def _batch(self, positions, keys=2):
        """Particle 1 crossed the cell boundary and was wrapped since the reference."""
        cell = PeriodicCell(TriclinicFrame.from_matrix(jnp.eye(3)[None] * A))
        built = jnp.array([[0.1, 0.0, 0.0], [0.95, 0.0, 0.0]])
        # Both images of the pair: 0.15 apart through the boundary, 0.85 inside.
        candidates = make_edges(
            jnp.array([0, 0]),
            jnp.array([1, 1]),
            n_particles=keys,
            shifts=jnp.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )
        lh = make_lh(positions, jnp.zeros(len(positions), dtype=int))
        selector = FollowWrapsSelector(candidates, SkinReference(built * A, cell))
        return selector(make_pipeline_ctx(lh, cell=cell))

    def test_shifts_follow_a_wrapped_particle(self):
        batch = self._batch(jnp.array([[0.1, 0.0, 0.0], [0.05, 0.0, 0.0]]))
        npt.assert_array_equal(batch.edges.shifts[:, 0, 0], [0.0, 1.0])
        npt.assert_array_equal(batch.is_minimum_image, [True, False])

    def test_shifts_stay_without_a_wrap(self):
        batch = self._batch(jnp.array([[0.1, 0.0, 0.0], [1.05, 0.0, 0.0]]))
        npt.assert_array_equal(batch.edges.shifts[:, 0, 0], [-1.0, 0.0])
        npt.assert_array_equal(batch.is_minimum_image, [True, False])

    def test_refuses_edges_of_other_particles(self):
        with pytest.raises(AssertionError, match="other particles"):
            self._batch(jnp.zeros((2, 3)), keys=3)
