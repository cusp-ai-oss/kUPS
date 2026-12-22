# Copyright 2024-2026 Cusp AI
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the refinement neighbor lists.

``RefineCutoffNeighborList`` re-checks distances against new cutoffs;
``RefineMaskNeighborList`` re-applies inclusion/exclusion masks without
recomputing distances. Both run full pipelines over precomputed edges in
lh-space, supporting self-graph ``queried_keys`` updates and bipartite ``rh``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from kups.core import units
from kups.core.capacity import FixedCapacity
from kups.core.cell import PeriodicCell, TriclinicFrame
from kups.core.lens import identity_lens
from kups.core.neighborlist import (
    AdaptiveNeighborList,
    RefineCutoffNeighborList,
    RefineMaskNeighborList,
    SkinReference,
    UniversalNeighborlistParameters,
)
from kups.core.units import testing
from test.units import A

from .._builders import (
    after,
    cutoff_table,
    make_edges,
    make_lh,
    make_rh,
    make_systems,
    systems_from_lvecs,
    valid_ids,
)


class TestRefineCutoffNeighborList:
    """Test cases for ``RefineCutoffNeighborList``."""

    def _create_test_pointset(self, positions, batch_mask=None, exclusion_offset=0):
        if batch_mask is None:
            batch_mask = jnp.zeros(len(positions), dtype=int)
        # The public API takes real-space lengths, read here in Angstrom.
        return make_lh(
            positions * A, batch_mask, jnp.arange(len(positions)) + exclusion_offset
        )

    def _create_candidate_edges(
        self, lh_indices, rh_indices, n_particles=None, shifts=None
    ):
        return make_edges(lh_indices, rh_indices, n_particles, shifts)

    def _reference(self, positions, lattice=1000.0, n_systems=1):
        """Geometry the candidates come from: positions in Angstrom, cubic cells."""
        vectors = jnp.eye(3)[None].repeat(n_systems, axis=0) * lattice * A
        cell = PeriodicCell(TriclinicFrame.from_matrix(vectors))
        return SkinReference(positions * A, cell)

    def test_basic_refinement(self):
        """Test basic edge refinement with simple candidate edges."""
        lh_positions = jnp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
        )
        lh = self._create_test_pointset(lh_positions)

        lh_indices = jnp.array([0, 0, 0, 1, 1, 2])
        rh_indices = jnp.array([1, 2, 3, 2, 3, 3])
        candidates = self._create_candidate_edges(lh_indices, rh_indices)

        cutoffs = jnp.array([1.5]) * A  # Should only include distance 1.0 edges

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(10),
            cutoffs=cutoff_table(cutoffs),
        )

        _sys, _cut = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys)

        assert len(edges) > 0
        assert edges.degree == 2

        edge_positions = lh[edges.indices].positions
        distances = units.norm(edge_positions[:, 1] - edge_positions[:, 0], axis=-1)
        valid_distances = distances[edges.indices.valid_mask.all(axis=-1)]

        if len(valid_distances) > 0:
            assert jnp.all(valid_distances <= cutoffs[0] + 1e-6 * A), (
                "All distances should be within cutoff"
            )

    def test_with_cells(self):
        """Test refinement with periodic boundary conditions."""
        positions = jnp.array(
            [[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [0.5, 2.5, 0.5], [2.5, 2.5, 0.5]]
        )
        lh = self._create_test_pointset(positions)

        lattice_vectors = jnp.eye(3)[None] * 3.0
        cell = PeriodicCell(TriclinicFrame.from_matrix(lattice_vectors * A))

        lh_indices = jnp.array([0, 1, 2, 3])
        rh_indices = jnp.array([1, 0, 3, 2])
        shifts = jnp.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        candidates = self._create_candidate_edges(lh_indices, rh_indices, shifts=shifts)

        cutoffs = jnp.array([2.1]) * A

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(positions, 3.0),
            avg_edges=FixedCapacity(10),
            cutoffs=cutoff_table(cutoffs),
        )

        _sys, _cut = make_systems(cell, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys)
        assert len(edges) >= 0
        assert edges.degree == 2

    def test_with_queried_keys(self):
        """Test refinement with affected lh indices."""
        lh_positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        update_positions = jnp.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
        lh = self._create_test_pointset(lh_positions)

        queried_keys = jnp.array([1, 2])

        lh_indices = jnp.array([0, 1])
        rh_indices = jnp.array([0, 1])
        candidates = self._create_candidate_edges(lh_indices, rh_indices, n_particles=3)

        cutoffs = jnp.array([1.1]) * A

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(10),
            cutoffs=cutoff_table(cutoffs),
        )

        rh_update, queried_keys = make_rh(
            lh,
            update_positions * A,
            jnp.zeros(len(update_positions), dtype=int),
            queried_keys,
        )
        lh = lh.update(queried_keys, rh_update.data)
        _sys, _cut = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys, queried_keys=queried_keys)

        assert edges.degree == 2

    def test_queried_keys_uses_updated_lh_positions_for_cutoff(self):
        """Precomputed edges are in public lh-space, so queried_keys updates must
        evaluate distances after the updated data has been written to lh."""
        lh_positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [105.0, 0.0, 0.0],
            ]
        )
        lh = self._create_test_pointset(lh_positions)
        rh_update, queried_keys = make_rh(
            lh,
            jnp.array([[100.4, 0.0, 0.0]]) * A,
            jnp.zeros(1, dtype=int),
            jnp.array([2]),
            exclusion_ids=jnp.array([20]),
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = self._create_candidate_edges(
            jnp.array([1]), jnp.array([2]), n_particles=3
        )
        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(4),
            cutoffs=cutoff_table(jnp.array([1.0]) * A),
        )

        systems, _ = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, jnp.array([1.0]))
        edges = refinement_nl(keys=lh, systems=systems, queried_keys=queried_keys)

        npt.assert_array_equal(
            np.asarray(edges.indices[edges.indices.valid_mask[:, 0]]),
            np.array([[1, 2]]),
        )

    def test_disjoint_rh_uses_rh_positions_for_cutoff(self):
        """Without queried_keys, the precomputed candidate right column is in
        rh-space and distance checks must use the separate rh table."""
        lh_positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
            ]
        )
        lh = self._create_test_pointset(lh_positions)
        rh, _ = make_rh(
            lh,
            jnp.array([[100.4, 0.0, 0.0]]) * A,
            jnp.zeros(1, dtype=int),
            jnp.array([0]),
            exclusion_ids=jnp.array([20]),
        )
        rh = after(lh, rh)
        candidates = self._create_candidate_edges(
            jnp.array([1]), jnp.array([2]), n_particles=3
        )
        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(
                jnp.concatenate((lh_positions, rh.data.positions.to(A)))
            ),
            avg_edges=FixedCapacity(4),
            cutoffs=cutoff_table(jnp.array([1.0]) * A),
        )
        systems, _ = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, jnp.array([1.0]))

        edges = refinement_nl(keys=lh, systems=systems, queries=rh)

        npt.assert_array_equal(
            np.asarray(edges.indices[edges.indices.valid_mask[:, 0]]),
            np.array([[1, 2]]),
        )

    def test_queried_keys_uses_updated_lh_exclusion_for_cutoff_refinement(self):
        """The cutoff refiner applies exclusion masks after distance filtering,
        so updated lh metadata must be used there too."""
        lh_positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )
        lh = self._create_test_pointset(lh_positions, exclusion_offset=0)
        rh_update, queried_keys = make_rh(
            lh,
            jnp.array([[1.0, 0.0, 0.0]]) * A,
            jnp.zeros(1, dtype=int),
            jnp.array([1]),
            exclusion_ids=jnp.array([0]),
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = self._create_candidate_edges(
            jnp.array([0]), jnp.array([1]), n_particles=2
        )
        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(4),
            cutoffs=cutoff_table(jnp.array([2.0]) * A),
        )
        systems, _ = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, jnp.array([2.0]))

        edges = refinement_nl(keys=lh, systems=systems, queried_keys=queried_keys)

        assert not edges.indices.valid_mask[:, 0].any()

    def test_empty_candidates(self):
        """Test refinement with candidates that fail the distance filter."""
        lh_positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        lh = self._create_test_pointset(lh_positions)

        lh_indices = jnp.array([0])
        rh_indices = jnp.array([1])
        candidates = self._create_candidate_edges(lh_indices, rh_indices)

        cutoffs = (
            jnp.array([0.1]) * A
        )  # Much smaller than distance between points (1.0)

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(5),
            cutoffs=cutoff_table(cutoffs),
        )

        _sys, _cut = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys)

        assert edges.degree == 2

        valid_edges = edges.indices[edges.indices.valid_mask.all(axis=-1)]
        assert len(valid_edges) == 0, "Should have no valid edges due to cutoff filter"

    def test_multiple_segments(self):
        """Test refinement with multiple segments/batches."""
        positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],  # System 0
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],  # System 1
            ]
        )
        batch_mask = jnp.array([0, 0, 1, 1])
        lh = self._create_test_pointset(positions, batch_mask)

        lh_indices = jnp.array([0, 1, 2, 3, 0, 2])  # Mix of within/across systems
        rh_indices = jnp.array([1, 0, 3, 2, 2, 0])
        candidates = self._create_candidate_edges(lh_indices, rh_indices)

        cutoffs = jnp.array([1.5, 1.5]) * A

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(positions, n_systems=2),
            avg_edges=FixedCapacity(10),
            cutoffs=cutoff_table(cutoffs),
        )

        _sys, _cut = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys)

        assert edges.degree == 2

    def test_exclusion_segments(self):
        """Test that exclusion segments prevent self-interactions."""
        lh_positions = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])

        lh = make_lh(lh_positions * A, jnp.array([0, 0, 0]), jnp.array([0, 1, 2]))

        lh_indices = jnp.array([0, 1, 2])
        rh_indices = jnp.array([0, 1, 2])  # Self-interactions
        candidates = self._create_candidate_edges(lh_indices, rh_indices)

        cutoffs = jnp.array([2.0]) * A

        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(lh_positions),
            avg_edges=FixedCapacity(10),
            cutoffs=cutoff_table(cutoffs),
        )

        _sys, _cut = systems_from_lvecs(jnp.eye(3)[None] * 1000.0, cutoffs)
        edges = refinement_nl(keys=lh, systems=_sys)

        for i, edge in enumerate(valid_ids(edges.indices)):
            if len(edge) >= 2:
                assert edge[0] != edge[1], f"Found self-interaction in edge {i}: {edge}"

    def test_gradient_computation(self):
        """Test that gradients can be computed through the refined neighbor list."""

        def loss_fn(positions):
            lh = self._create_test_pointset(positions)
            candidates = self._create_candidate_edges(jnp.array([0]), jnp.array([1]))
            refinement_nl = RefineCutoffNeighborList(
                candidates=candidates,
                reference=self._reference(positions),
                avg_edges=FixedCapacity(5),
                cutoffs=cutoff_table(jnp.array([2.0]) * A),
            )
            _sys, _cut = systems_from_lvecs(
                jnp.eye(3)[None] * 1000.0 * A, jnp.array([2.0]) * A
            )
            edges = refinement_nl(keys=lh, systems=_sys)

            if len(edges) > 0:
                diff_vectors = edges.difference_vectors(lh, _sys)
                distances = units.norm(diff_vectors, axis=-1).to(A)
                return jnp.sum(distances**2)
            else:
                return 0.0

        positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        grad_fn = jax.grad(loss_fn)
        gradients = grad_fn(positions)

        assert gradients.shape == positions.shape
        assert jnp.sum(jnp.abs(gradients)) > 0

    def test_difference_vectors_computation(self):
        """Test that difference vectors are computed correctly."""
        positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        lh = self._create_test_pointset(positions)

        candidates = self._create_candidate_edges(jnp.array([0, 1]), jnp.array([1, 2]))
        refinement_nl = RefineCutoffNeighborList(
            candidates=candidates,
            reference=self._reference(positions),
            avg_edges=FixedCapacity(5),
            cutoffs=cutoff_table(jnp.array([10.0]) * A),
        )

        _sys, _cut = systems_from_lvecs(
            jnp.eye(3)[None] * 1000.0 * A, jnp.array([10.0]) * A
        )
        edges = refinement_nl(keys=lh, systems=_sys)

        if len(edges) > 0:
            diff_vectors = edges.difference_vectors(lh, _sys)

            expected_neighbors = edges.degree - 1
            if expected_neighbors > 0:
                assert diff_vectors.shape[-1] == 3
                assert diff_vectors.shape[1] == expected_neighbors

                valid = np.asarray(edges.indices.valid_mask.all(axis=-1))
                for edge, diff in zip(valid_ids(edges.indices), diff_vectors[valid]):
                    expected_diff = positions[edge[1]] - positions[edge[0]]
                    testing.assert_allclose(diff[0], expected_diff * A, A, rtol=1e-10)

    @pytest.mark.parametrize("wrapped", [False, True])
    def test_base_list_with_several_images_per_pair(self, wrapped: bool):
        """In a cell narrower than twice the cutoff each image is returned once."""
        n, box = 20, 4.5
        rng = np.random.default_rng(0)
        built = jnp.asarray(rng.uniform(0, box, (n, 3)))
        cell = PeriodicCell(TriclinicFrame.from_matrix(box * jnp.eye(3)[None] * A))

        def search(lh, cutoff):
            systems, cutoffs = make_systems(cell, jnp.array([cutoff]))
            capacities = UniversalNeighborlistParameters(40, 60, 60, 1)
            lens = identity_lens(UniversalNeighborlistParameters)
            search = AdaptiveNeighborList.new(capacities, lens, cutoffs)
            return search(lh, systems), systems, cutoffs

        def pairs(lh, systems, edges):
            raw = np.asarray(edges.indices.raw_indices)
            vectors = edges.difference_vectors(lh, systems).to(A)
            rows = np.concatenate((raw, np.round(np.asarray(vectors)[:, 0], 3)), 1)
            return sorted(map(tuple, rows[raw[:, 0] < n].tolist()))

        base, systems, _ = search(self._create_test_pointset(built), 3.0)
        images = rng.integers(-1, 2, (n, 3)) * wrapped
        lh = self._create_test_pointset(built + box * jnp.asarray(images))
        expected, _, cutoffs = search(lh, 2.5)
        refined = RefineCutoffNeighborList(
            base, self._reference(built, box), FixedCapacity(20), cutoffs
        )(lh, systems)
        assert pairs(lh, systems, refined) == pairs(lh, systems, expected)


class TestRefineMaskNeighborList:
    """Test cases for ``RefineMaskNeighborList``.

    RefineMask is the post-filter used by MCMC. Its precomputed edges carry
    indices in lh-space. For self-graph updates the changed particle data has
    already been written into lh and queried_keys selects affected rows. True
    bipartite calls pass rh with no queried_keys.
    """

    def test_mcmc_patch_pattern_with_partial_overlap(self):
        """Precomputed edges can touch affected and unaffected particles."""
        lh = make_lh(
            jnp.zeros((5, 3)),
            jnp.zeros(5, dtype=int),
            exclusion_ids=jnp.array([0, 1, 2, 3, 4]),
        )
        rh_update, queried_keys = make_rh(
            lh, jnp.zeros((2, 3)), jnp.zeros(2, dtype=int), jnp.array([1, 3])
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = make_edges(
            jnp.array([0, 2, 1]), jnp.array([1, 3, 4]), n_particles=5
        )

        refine_nl = RefineMaskNeighborList(candidates=candidates)
        sys, _ = systems_from_lvecs(jnp.eye(3)[None] * 100.0, jnp.array([10.0]))
        edges = refine_nl(keys=lh, systems=sys, queried_keys=queried_keys)

        valid = valid_ids(edges.indices)
        valid = valid[np.lexsort((valid[:, 1], valid[:, 0]))]

        npt.assert_array_equal(valid, np.array([[0, 1], [1, 4], [2, 3]]))

    def test_full_overlap_with_rh_subset(self):
        """All precomputed edges touch the affected subset."""
        lh_positions = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        )
        lh = make_lh(lh_positions, jnp.zeros(4, dtype=int), jnp.arange(4))
        rh_update, queried_keys = make_rh(
            lh,
            lh_positions[jnp.array([1, 3])],
            jnp.zeros(2, dtype=int),
            jnp.array([1, 3]),
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = make_edges(jnp.array([0, 2]), jnp.array([1, 3]), n_particles=4)

        refine_nl = RefineMaskNeighborList(candidates=candidates)
        sys, _ = systems_from_lvecs(jnp.eye(3)[None] * 100.0, jnp.array([10.0]))
        edges = refine_nl(keys=lh, systems=sys, queried_keys=queried_keys)

        valid = valid_ids(edges.indices)
        valid = valid[np.lexsort((valid[:, 1], valid[:, 0]))]

        npt.assert_array_equal(valid, np.array([[0, 1], [2, 3]]))

    def test_disjoint_rh_uses_rh_inclusion(self):
        """True bipartite refinement reads rhs metadata from rh."""
        lh = make_lh(
            jnp.zeros((2, 3)),
            jnp.zeros(2, dtype=int),
            exclusion_ids=jnp.array([0, 1]),
        )
        rh, _ = make_rh(
            lh,
            jnp.zeros((2, 3)),
            jnp.array([0, 1]),
            jnp.array([0, 1]),
            exclusion_ids=jnp.array([2, 3]),
        )
        rh = after(lh, rh)
        candidates = make_edges(jnp.array([0]), jnp.array([3]), n_particles=4)
        refine_nl = RefineMaskNeighborList(candidates=candidates)
        systems, _ = systems_from_lvecs(
            jnp.eye(3)[None].repeat(2, axis=0) * 100.0,
            jnp.array([10.0, 10.0]),
        )

        edges = refine_nl(keys=lh, systems=systems, queries=rh)

        assert edges.indices.shape == (1, 2)
        assert not edges.indices.valid_mask.any()

    def test_queried_keys_uses_updated_lh_inclusion(self):
        """Updated lh rows can move inclusion segments before refinement."""
        lh = make_lh(
            jnp.zeros((2, 3)),
            jnp.zeros(2, dtype=int),
            exclusion_ids=jnp.array([0, 1]),
        )
        rh_update, queried_keys = make_rh(
            lh,
            jnp.zeros((1, 3)),
            jnp.ones(1, dtype=int),
            jnp.array([1]),
            exclusion_ids=jnp.array([1]),
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = make_edges(jnp.array([0]), jnp.array([1]), n_particles=2)
        refine_nl = RefineMaskNeighborList(candidates=candidates)
        systems, _ = systems_from_lvecs(
            jnp.eye(3)[None] * 100.0, jnp.array([10.0, 10.0])
        )

        edges = refine_nl(keys=lh, systems=systems, queried_keys=queried_keys)

        assert edges.indices.shape == (1, 2)
        assert not edges.indices.valid_mask.any()

    def test_queried_keys_uses_updated_lh_exclusion(self):
        """Updated lh rows can introduce an exclusion before refinement."""
        lh = make_lh(
            jnp.zeros((2, 3)),
            jnp.zeros(2, dtype=int),
            exclusion_ids=jnp.array([0, 1]),
        )
        rh_update, queried_keys = make_rh(
            lh,
            jnp.zeros((1, 3)),
            jnp.zeros(1, dtype=int),
            jnp.array([1]),
            exclusion_ids=jnp.array([0]),
        )
        lh = lh.update(queried_keys, rh_update.data)
        candidates = make_edges(jnp.array([0]), jnp.array([1]), n_particles=2)
        refine_nl = RefineMaskNeighborList(candidates=candidates)
        systems, _ = systems_from_lvecs(jnp.eye(3)[None] * 100.0, jnp.array([10.0]))

        edges = refine_nl(keys=lh, systems=systems, queried_keys=queried_keys)

        assert edges.indices.shape == (1, 2)
        assert not edges.indices.valid_mask.any()
